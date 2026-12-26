#!/usr/bin/env python3
"""Recompute matched D/B endpoints and reciprocal same-target posterior checks."""

import argparse
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from time import perf_counter

from matplotlib.style import core  # Load styles before ArviZ 0.21.
import arviz as az
import numpy as np
from scipy.special import expit, softmax

from tdcii_budget_data import read, require, sha
from tdcii_item05_confirm_stats import compare, _estimates
from tdcii_risk_physical import atomic_json, atomic_npz
from tdcii_v193_comparison_density import ComparisonDensity
from tdcii_v193_step0601 import CONFIG, OUT, STREAMS


MODEL_COLUMNS = {"D": 0, "B1": 1, "B2": 2}
BATCHES = ("confirmation_1", "confirmation_2")
DENSITY_BATCH_SIZE = 128


def load_direct(run, phase, law, method, cfg, *, optional=False):
    """Check the independently signed chain identity and return the retained rows."""
    folder = run / method / phase / law
    audit = folder / "independent-verification.json"
    if not audit.is_file():
        return None
    receipt = read(audit)
    require(receipt["independent_replay_passed"] and receipt["protocol_sha256"] == sha(CONFIG)
            and receipt["streams_sha256"] == sha(STREAMS)
            and receipt["registration_sha256"] == sha(folder / "registration.json")
            and receipt["method"] == method and receipt["phase"] == phase and receipt["law"] == law,
            f"Independent replay and frozen protocol differ for {method}/{phase}/{law}")
    require(all(sha(folder / name) == digest for name, digest in receipt["checkpoint_sha256"].items()),
            "An independently verified archive or checkpoint receipt has changed")
    if optional and not receipt["passed"]:
        return None
    require(receipt["passed"], f"{method}/{phase}/{law} did not pass the formal gates")
    alternatives = sorted(folder.glob("checkpoint-*.npz"))
    require(alternatives, f"No complete checkpoints at {folder}")
    terminal = alternatives[-1]
    status = read(terminal.with_suffix(".json"))
    require(status["sha256"] == receipt["final_checkpoint_sha256"] == sha(terminal),
            f"Terminal digest differs for {terminal}")
    registration = read(folder / "registration.json")
    require(registration["method"] == method and registration["law"] == law
            and registration["phase"] == phase and registration["observation_sha256"] == cfg["observation_sha256"][law]
            and registration["protocol_sha256"] == sha(CONFIG), f"Observation and run identity differ for {terminal}")
    retained = load_retained(terminal, registration, cfg)
    retained["name"] = str(OUT / method / phase / law / terminal.name)
    retained["receipt_sha256"] = sha(audit)
    return retained


def load_legacy(cfg, batch, law):
    path = Path(cfg["B1"]["confirmation_paths"][batch][law])
    decision_path = Path(cfg["B1"]["same_observation_reference_receipt"])
    decision = read(decision_path)
    independent = decision_path.with_name("independent-verification.json")
    require(decision["independent_receipt_sha256"] == sha(independent)
            == cfg["pinned_sha256"][str(independent)], "Historical independent receipt changed")
    expected = read(independent)["batches"][batch]["laws"][law]["final_checkpoint_sha256"]
    require(decision["eligible_for_item_06"] and decision["acc_precision_pass_by_batch"][batch][law]
            and decision["gate_pass_by_batch_and_law"][batch][law]
            and expected == sha(path) == cfg["pinned_sha256"][str(path)],
            f"B1 confirmation digest or receipt differs for {batch}/{law}")
    row = read(independent)["batches"][batch]["laws"][law]
    stamp = path.parent / "confirmation-registration.json"
    require(sha(stamp) == row["confirmation_registration_sha256"], f"Historical B1 registration differs for {batch}/{law}")
    registration = read(stamp)
    parent = read(Path("configs/research/route-b/tdcii-v191-step05-acc-formal.json"))
    require(registration["observation_sha256"] == cfg["observation_sha256"][law]
            and parent["seed"] == cfg["B1"]["seed"] and parent["prior_bounds"] == cfg["prior_bounds"],
            f"B1 observation, prior or weight differs for {batch}/{law}")
    retained = load_retained(path, registration, cfg)
    retained["receipt_sha256"] = sha(independent)
    return retained


def load_retained(path, registration, cfg):
    discard = cfg["formal_gates"]["discard"]
    lower, upper = np.array(cfg["prior_bounds"]).T
    with np.load(path, allow_pickle=False) as source:
        steps = int(source["next_step"])
        require(steps in (cfg["formal_gates"]["first_steps"], cfg["formal_gates"]["limit_steps"]),
                f"Unexpected chain length in {path}")
        theta = source["theta"][:, discard:].copy()
        logits = source["eta"][:, discard:]
        target = source["target"][:, discard:]
    require(theta.shape == (4, steps - discard, 10) and logits.shape == theta.shape
            and target.shape == theta.shape[:2], f"Invalid shape in {path}")
    require(np.isfinite(theta).all() and np.isfinite(logits).all() and np.isfinite(target).all()
            and ((theta > lower) & (theta < upper)).all(),
            f"Retained sample outside frozen bounds in {path}")
    np.testing.assert_allclose(theta, lower + (upper - lower) * expit(logits), atol=5e-14, rtol=0)
    chart_log_prior = -(np.logaddexp(0., -logits) + np.logaddexp(0., logits)).sum(axis=-1)
    return dict(theta=theta, ell=target - chart_log_prior, sha256=sha(path),
                name=str(path), keys=registration.get("keys", registration.get("transition_keys")))


def compute_all(density, observation, retained, source, tolerance):
    started = perf_counter()
    draws = retained["theta"]
    unique, expand = np.unique(draws.reshape(-1, 10), axis=0, return_inverse=True)
    batches = (
        density.at(unique[i:i + DENSITY_BATCH_SIZE], observation)
        for i in range(0, len(unique), DENSITY_BATCH_SIZE)
    )
    likelihood = np.concatenate(list(batches))[expand].reshape(*draws.shape[:2], len(MODEL_COLUMNS))
    require(np.isfinite(likelihood).all(), "Nonfinite reciprocal likelihood")
    observed = likelihood[..., MODEL_COLUMNS[source]]
    archived_error = float(np.max(np.abs(observed - retained["ell"])))
    require(archived_error <= tolerance, f"All-row {source} archived likelihood error {archived_error} nat")
    flat = draws.reshape(-1, 10)
    scores = likelihood.reshape(-1, len(MODEL_COLUMNS))
    probes = np.unique(np.r_[
        np.linspace(0, len(flat) - 1, 32).astype(int),
        np.argmin(flat, axis=0), np.argmax(flat, axis=0),
        np.argmin(scores, axis=0), np.argmax(scores, axis=0),
        np.argmin(scores[:, 1:] - scores[:, :1], axis=0), np.argmax(scores[:, 1:] - scores[:, :1], axis=0),
    ])
    scalar = np.concatenate([density.oracle.at(flat[i], observation[None]) for i in probes])
    scalar_error = float(np.max(np.abs(scalar - scores[probes])))
    require(scalar_error <= tolerance, f"Independent scalar witness differs by {scalar_error} nat")
    return likelihood, dict(archive_sha256=retained["sha256"], archive_path=retained["name"],
                            receipt_sha256=retained["receipt_sha256"], retained_per_chain=draws.shape[1], unique_evaluated=len(unique),
                            archived_source_max_error_nat=archived_error, scalar_witness_count=len(probes),
                            scalar_witness_max_error_nat=scalar_error, time_seconds=perf_counter()-started)


def indicators(draws, plan):
    """Use the frozen peak and joint event definitions."""
    axis = {p: j for j, p in enumerate(plan["parameter_order"])}
    for cut in plan["fp_cuts"]:
        yield f"peak_probability/log_fp_lt/{cut}", draws[..., axis["log_fp"]] < cut
    for event in plan["joint_events"]:
        mask = np.ones(draws.shape[:2], dtype=bool)
        for term in event["terms"]:
            coord = draws[..., axis[term["parameter"]]]
            mask &= coord < term["cut"] if term["op"] == "lt" else coord >= term["cut"]
        yield f"joint_probability/{event['name']}", mask


def ratio_mcse(mask, weights, center, *, mean_weights):
    """Influence process for the self-normalized ratio, retaining chain time order."""
    if mask.all() or not mask.any():
        return None
    influence = weights * (mask - center) / mean_weights
    if np.ptp(influence) == 0:
        return None
    value = float(az.mcse(influence, method="mean"))
    return value if np.isfinite(value) and value > 0. else None


def weighted_endpoints(draws, log_weights, plan):
    # Normalize once in the original chain/time order. Duplicate states retain their mass.
    weights = softmax(log_weights.ravel()).reshape(log_weights.shape)
    avg_weight = float(weights.mean())
    normalized_per_chain = weights.sum(axis=1).tolist()
    ess = float(1 / (weights**2).sum())
    stats = dict(raw_kish_ess=ess, raw_kish_fraction=ess/weights.size,
                 maximum_normalized_weight=float(weights.max()), chain_weight_fractions=normalized_per_chain,
                 log_ratio_range=[float(log_weights.min()), float(log_weights.max())],
                 chain_autocorrelation_included_in_kish=False)
    estimates = {}
    for i, p in enumerate(plan["parameter_order"]):
        coord = draws[..., i]
        order = coord.ravel().argsort(kind="stable")
        x, cumulative = coord.ravel()[order], weights.ravel()[order].cumsum()
        for q in plan["quantiles"]:
            label = f"parameter/{p}/quantile/{q}"
            k = min(int(np.searchsorted(cumulative, q)), len(x)-1)
            estimate = float(x[k])
            mask = coord <= estimate
            cdf_value = float((weights * mask).sum())
            se = ratio_mcse(mask, weights, cdf_value, mean_weights=avg_weight)
            mcse = None
            if se is not None:
                quantiles = np.clip((q - se, q + se), 0., 1.)
                span = x[np.minimum(np.searchsorted(cumulative, quantiles), len(x)-1)]
                half_width = float((span[1] - span[0]) / 2)
                if half_width > 0:
                    mcse = half_width
            estimates[label] = dict(estimate=estimate, mcse=mcse,
                                    mcse_method="weighted quantile via inverse weighted CDF of q +/- chain MCSE")
    for label, mask in indicators(draws, plan):
        estimate = float((weights*mask).sum())
        estimates[label] = dict(estimate=estimate, hits_by_chain=mask.sum(axis=1).tolist(),
                                mcse=ratio_mcse(mask, weights, estimate, mean_weights=avg_weight),
                                mcse_method="ArviZ mean MCSE of time-ordered self-normalized weights times centered indicator")
    return stats, estimates


def reciprocal(source, source_lik, start, target, target_name, plan):
    draws = source["theta"]
    log_ratio = source_lik[..., MODEL_COLUMNS[target_name]] - source_lik[..., MODEL_COLUMNS[start]]
    stats, weighted = weighted_endpoints(draws, log_ratio, plan)
    direct = _estimates(target["theta"], plan, az)
    differences = {}
    for key, estimate in weighted.items():
        reference, caps = direct[key]
        x, y = estimate["mcse"], reference["mcse"]
        combined = float(np.hypot(x, y)) if x is not None and y is not None else None
        precision_passed = combined is not None and max(x, y) <= caps["max_mcse_each"]
        delta = abs(estimate["estimate"] - reference["estimate"])
        consistent = bool(precision_passed and delta <= caps["max_difference"]
                          and delta <= plan["max_combined_mcse_multiple"] * combined)
        differences[key] = dict(reweighted=estimate, direct=reference, absolute_difference=delta,
                                combined_mcse=combined, accuracy_limit=caps, consistent=consistent)
    misses = [label for label, row in differences.items() if not row["consistent"]]
    return dict(source=start, destination=target_name, source_sha256=source["sha256"],
                target_direct_sha256=target["sha256"], weights=stats, endpoints=differences,
                consistent_count=len(differences)-len(misses), endpoint_count=len(differences),
                diagnostic_outside_gate=misses,
                scope="Same target, direct versus reweighted from the other model. Diagnostic of overlap and MC error.")


def random_streams(*chains):
    """Check independence of proposals and acceptance streams used in new and old chains."""
    values = []
    for chain in chains:
        keys = chain["keys"]
        if isinstance(keys, dict):
            values.extend(keys["proposal"])
            values.extend(keys["accept"])
        else:
            values.extend(keys)
    require(len(values) == len(set(values)), "Shared random streams across compared chains")
    return len(values)


def audit_confirmations(root, cfg, method):
    report = {}
    verified_batches = []
    for law in ("G", "P"):
        batches = [load_direct(root, phase, law, method, cfg, optional=True) for phase in BATCHES]
        verified_batches.extend(entry for entry in batches if entry is not None)
        if any(entry is None for entry in batches):
            report[law] = dict(passed=False, expected_metrics=38,
                               status=f"{method} confirmation archive missing or unaccepted")
            continue
        args = [entry["theta"] for entry in batches]
        report[law] = compare(*args, cfg["comparison"])
        report[law]["chain_sha256"] = [entry["sha256"] for entry in batches]
        report[law]["chain_receipt_sha256"] = [entry["receipt_sha256"] for entry in batches]
    return dict(expected_metrics=76, laws=report, passed=all(row["passed"] for row in report.values()),
                disjoint_transition_stream_count=random_streams(*verified_batches))


def matched_comparisons(root, cfg, out, law):
    obs_path = Path(cfg["observation_path"])
    with np.load(obs_path, allow_pickle=False) as source:
        y = source["obs"][cfg["observation_center"], cfg["observation_pair"], "GP".index(law)]
    require(sha256(y.astype("<f8").tobytes()).hexdigest() == cfg["observation_sha256"][law],
            f"{law} frozen observation digest differs")
    d = load_direct(root, "formal", law, "D", cfg)
    require(d is not None, f"No accepted independent D receipt for {law}")
    b1 = {f"B1_{batch}": load_legacy(cfg, batch, law) for batch in BATCHES}
    b2 = load_direct(root, "formal", law, "B2", cfg, optional=True)
    groups = {"D": d, **b1}
    if b2 is not None:
        groups["B2"] = b2
    streams_matched = random_streams(*groups.values())
    tolerance = cfg["numerical"]["local_density_witness_max_nat"]
    plan = cfg["comparison"]
    factory = ComparisonDensity()
    sources = {batch: batch.split("_", maxsplit=1)[0] for batch in groups}
    likelihood, checks, direct = {}, {}, {}
    for key, retained in groups.items():
        likelihood[key], checks[key] = compute_all(factory, y, retained, sources[key], tolerance)
        direct[key] = {k: a[0] for k, a in _estimates(retained["theta"], plan, az).items()}
        print(f"{law}/{key}: {checks[key]['unique_evaluated']} unique points", flush=True)
    pairs = {}
    for batch, b in groups.items():
        if batch == "D":
            continue
        name = sources[batch]
        pairs[batch] = dict(B_to_D=reciprocal(b, likelihood[batch], name, d, "D", plan),
                            D_to_B=reciprocal(d, likelihood["D"], "D", b, name, plan),
                            direct_B_minus_D={k: row["estimate"]-direct["D"][k]["estimate"]
                                              for k, row in direct[batch].items()})
    pending_b2 = None
    if b2 is None:
        values = likelihood["D"]
        stats, diagnostic = weighted_endpoints(d["theta"], values[..., 2] - values[..., 0], plan)
        pending_b2 = dict(weights=stats, reweighted_endpoints=diagnostic,
                          status="Only D-to-B2 reweighting available. No accepted independent B2 chain.")
    output = out / f"matched-{law}-likelihoods.npz"
    atomic_npz(output, **likelihood, observation_sha256=np.asarray(cfg["observation_sha256"][law]))
    return dict(observation_sha256=cfg["observation_sha256"][law], output_sha256=sha(output),
                likelihood_columns=MODEL_COLUMNS, numeric_checks=checks, direct=direct, comparisons=pairs,
                direct_B2_present=b2 is not None, B2_without_direct=pending_b2,
                disjoint_transition_stream_count=streams_matched,
                historical_B1_primary="confirmation_1", historical_B1_replication="confirmation_2")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--mode", choices=("matched", "d-confirmations", "b2-confirmations"), required=True)
    parser.add_argument("--law", choices=("G", "P"))
    args = parser.parse_args()
    require(az.__version__ == "0.21.0", "Use the registered ArviZ version")
    import_module("validate-v193-step0601").validate(CONFIG.parent)
    cfg = read(CONFIG)
    require(cfg["sampling"]["LC5.9_formal_paused"] and cfg["sampling"]["P6.6.6_original_paused"],
            "Legacy suspension flags differ")
    out = args.out / "comparisons"
    out.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    if args.mode != "matched":
        require(args.law is None, "Confirmations include both laws")
        method = "D" if args.mode == "d-confirmations" else "B2"
        path = out / f"{method}-confirmations.json"
        require(not path.exists(), f"Refusing to overwrite {path}")
        report = audit_confirmations(args.out, cfg, method)
    else:
        require(args.law is not None, "Register a law for the matched comparisons")
        path = out / f"matched-{args.law}.json"
        require(not path.exists() and not path.with_name(f"matched-{args.law}-likelihoods.npz").exists(),
                "Refusing to overwrite matched comparisons")
        report = matched_comparisons(args.out, cfg, out, args.law)
    report.update(protocol_sha256=sha(CONFIG), streams_sha256=sha(STREAMS),
                  comparison_script_sha256=sha(__file__),
                  batched_likelihood_script_sha256=sha(Path(__file__).with_name("tdcii_v193_comparison_density.py")),
                  sampler_scope="Frozen 2-day equal-arm 5-bin observations", runtime_seconds=perf_counter()-started)
    atomic_json(path, report)


if __name__ == "__main__":
    main()
