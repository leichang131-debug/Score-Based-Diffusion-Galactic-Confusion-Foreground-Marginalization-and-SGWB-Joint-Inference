#!/usr/bin/env python3
"""Exercise the fixed delayed-acceptance kernel on exact continuous targets."""

import argparse
from dataclasses import dataclass
from hashlib import file_digest
import json
from pathlib import Path
import platform
from time import perf_counter

from matplotlib.style import core  # Load styles before ArviZ 0.21.
import arviz as az
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ndtr

from sgwb_diffusion.inference.fixed_delayed_acceptance import sample_fixed
from sgwb_diffusion.inference.p6_diagnostics import GaussianMixtureOracle, diagnose
from tdcii_item05_confirm_stats import _uncertainty


BASE = Path("configs/research/route-b/v193-step0607")
SPEC = BASE / "continuous-oracles.json"
PROTOCOL = BASE / "protocol.json"


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def load(path):
    with path.open() as source:
        return json.load(source)


def require(condition, step):
    if not condition:
        raise ValueError(step)


@dataclass
class BatchDensity:
    """A positively weighted Gaussian mixture, with optional finite protection."""

    spec: dict
    protection: float | None = None

    def __post_init__(self):
        self.oracle = GaussianMixtureOracle(self.spec)
        self.precision = np.linalg.inv(self.oracle.covariances)

    def __call__(self, rows):
        delta = np.asarray(rows, dtype=float)[:, None, :] - self.oracle.means
        with np.errstate(over="ignore", invalid="ignore"):
            quadratic = np.einsum("nki,kij,nkj->nk", delta, self.precision, delta)
            values = np.logaddexp.reduce(self.oracle.log_normalization - .5 * quadratic, axis=1)
        if self.protection is not None:
            values[~np.isfinite(values)] = self.protection
        return values

    def draw(self, previous, rng):
        index = int(rng.choice(len(self.oracle.weights), p=self.oracle.weights))
        proposed = self.oracle.means[index] + self.oracle.factor[index] @ rng.standard_normal(2)
        left, right = self(np.stack((previous, proposed)))
        return index, proposed, float(left - right)


def modifier(spec, *, tilt, covariance_multiplier):
    """Perturb a mixture deterministically while keeping positive support."""
    weights = np.asarray(spec["weights"]) * (1 + tilt * np.linspace(-1, 1, len(spec["weights"])))
    return {
        "weights": (weights / weights.sum()).tolist(),
        "means": spec["means"],
        "covariances": (np.asarray(spec["covariances"]) * covariance_multiplier).tolist(),
    }


def inside(rows):
    return np.isfinite(rows).all(axis=1)


def marginal_cdf(oracle, axis, limit):
    return oracle.region_mass({"axis": axis, "upper_exclusive": limit})


def exact_rectangle(oracle, spec):
    """Integrate conditional normal CDFs over the registered x half-lines."""
    x_lo, x_hi = (-np.inf, spec["x_cut"]) if spec["x_op"] == "lt" else (spec["x_cut"], np.inf)

    def integrate(mean, covariance):
        sd_x, sd_y = np.sqrt(np.diag(covariance))
        corr = covariance[0, 1] / (sd_x * sd_y)
        fresh_sd = sd_y * np.sqrt(1 - corr**2)
        lower = (x_lo - mean[0]) / sd_x
        upper = (x_hi - mean[0]) / sd_x
        sign = 1 if spec["y_op"] == "lt" else -1

        def fn(z):
            conditional_mean = mean[1] + corr * sd_y * z
            y = sign * (spec["y_cut"] - conditional_mean) / fresh_sd
            return np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi) * ndtr(y)

        return quad(fn, lower, upper, epsabs=1e-13, epsrel=1e-13)

    pieces = np.array([integrate(mean, cov) for mean, cov in zip(
        oracle.means, oracle.covariances, strict=True,
    )])
    mass, integration_error = oracle.weights @ pieces
    return float(mass), float(integration_error)


def exact_endpoints(oracle, spec):
    result = {}
    for axis in range(2):
        for q in spec["quantiles"]:
            estimate = brentq(lambda x: marginal_cdf(oracle, axis, x) - q, -16., 16., xtol=1e-13)
            residual = marginal_cdf(oracle, axis, estimate) - q
            result[f"axis{axis}/quantile/{q}"] = ("quantile", float(estimate), abs(residual))
    for cut in spec["vertical_cuts"]:
        result[f"axis0_lt/{cut}"] = ("event", marginal_cdf(oracle, 0, cut), 0.)
    for event in spec["joint_rectangles"]:
        result[f"joint/{event['name']}"] = ("event", *exact_rectangle(oracle, event))
    return result


def relation(values, operation, cut):
    return values < cut if operation == "lt" else values >= cut


def posterior_endpoints(retained, spec):
    summary = {}
    for axis in range(2):
        values = retained[..., axis]
        for q in spec["quantiles"]:
            summary[f"axis{axis}/quantile/{q}"] = {
                "estimate": float(np.quantile(values, q)),
                "mcse": _uncertainty(values, az, prob=q),
            }
    x, y = retained[..., 0], retained[..., 1]
    events = {f"axis0_lt/{cut}": x < cut for cut in spec["vertical_cuts"]}
    for event in spec["joint_rectangles"]:
        events[f"joint/{event['name']}"] = (
            relation(x, event["x_op"], event["x_cut"]) & relation(y, event["y_op"], event["y_cut"])
        )
    for name, indicator in events.items():
        counts = indicator.sum(axis=1)
        summary[name] = {"estimate": float(indicator.mean()), "mcse": _uncertainty(indicator.astype(float), az),
                         "hits_by_chain": counts.tolist()}
    return summary


def matches_endpoints(first, second, exact, gates):
    outcomes = {}
    for name, (kind, reference, integration_error) in exact.items():
        x, y = first[name], second[name]
        caps = (gates[f"{kind}_mcse_max"], gates[f"{kind}_absolute_difference"])
        errors = (x["mcse"], y["mcse"])
        c = gates["joint_mcse_multiplier"]
        difference = abs(x["estimate"] - y["estimate"])
        point_errors = [abs(row["estimate"] - reference) for row in (x, y)]
        resolved = all(error is not None and 0 < error <= caps[0] for error in errors)
        joint_mcse = float(np.hypot(*errors)) if resolved else None
        rules = {
            "positive_and_precise_mcse": resolved,
            "two_arm_agreement": resolved and difference <= min(c * joint_mcse, caps[1]),
            "each_arm_analytic_agreement": resolved and all(
                diff <= min(c * error, caps[1]) for diff, error in zip(point_errors, errors, strict=True)),
            "deterministic_reference_precision": integration_error <= gates["deterministic_reference_abs_tolerance"],
        }
        outcomes[name] = {
            "exact": reference, "integration_error_estimate": integration_error,
            "direct": x, "delayed": y, "difference": difference, "joint_mcse": joint_mcse,
            "absolute_errors_to_exact": point_errors, "gates": rules, "passed": all(rules.values()),
        }
    return outcomes


def seeds(spec, target, method):
    rng = spec["random_streams"]
    return {role: [int(np.random.SeedSequence(
        [rng["root"], rng["domain"], target["id"], rng["arms"][method], chain, ident],
    ).generate_state(1, dtype=np.uint64)[0]) for chain in range(spec["chains"])]
            for role, ident in rng["streams"].items()}


def verify_saved_decisions(data, target, proxy, proposal):
    """Use recorded uniforms and fully re-evaluated proposals to check every move."""
    path = data["eta"]
    proposal_rows = data["proposal_eta"]
    prior_position = np.concatenate((data["starts"][:, None, :], path[:, :-1, :]), axis=1)
    shape = path.shape[:2]

    def grid(function, position):
        return function(position.reshape(-1, position.shape[-1])).reshape(shape)

    previous = grid(target, prior_position)
    proposed = grid(target, proposal_rows)
    log_q = grid(proposal, prior_position) - grid(proposal, proposal_rows)
    np.testing.assert_allclose(data["log_q_ratio"], log_q, atol=5e-12, rtol=0)
    np.testing.assert_allclose(data["target"], grid(target, path), atol=5e-12, rtol=0)
    if proxy is None:
        pass_one = np.ones(shape, dtype=bool)
        pass_two = data["log_u2"] <= np.minimum(0., (proposed - previous) + log_q)
    else:
        delta = grid(proxy, proposal_rows) - grid(proxy, prior_position)
        pass_one = data["log_u1"] <= np.minimum(0., delta + log_q)
        pass_two = data["log_u2"] <= np.minimum(0., (proposed - previous) - delta)
    accepted = pass_one & pass_two
    np.testing.assert_array_equal(data["stage_one"], pass_one)
    np.testing.assert_array_equal(data["accepted"], accepted)
    np.testing.assert_array_equal(path, np.where(accepted[..., None], proposal_rows, prior_position))
    np.testing.assert_array_equal(pass_one, np.isfinite(data["proposal_target"]))
    np.testing.assert_allclose(data["proposal_target"][pass_one], proposed[pass_one], atol=5e-12, rtol=0)
    if proxy is not None:
        np.testing.assert_allclose(data["proxy"], grid(proxy, path), atol=5e-12, rtol=0)
        np.testing.assert_allclose(data["proposal_proxy"], grid(proxy, proposal_rows), atol=5e-12, rtol=0)
    counts = json.loads(data["counts_json"].item())
    require(counts["stage_one_passes"] == int(pass_one.sum())
            and counts["full_proposal_calls"] == counts["stage_one_passes"]
            and counts["accepted"] == int(accepted.sum())
            and counts["stage_two_rejections"] == int((pass_one & ~accepted).sum())
            and counts["prior_rejections"] == 0,
            "Independent continuous proposal accounting differs")
    return int(pass_one.sum()), int(accepted.sum())


def statistical_diagnostics(chain, spec):
    warmup = spec["discard"]
    summary = diagnose(chain, warmup)
    retained = chain[:, warmup:, :]
    summary["vertical_cut_crossings"] = {}
    for cut in spec["vertical_cuts"]:
        event = retained[..., 0] < cut
        crossings = np.count_nonzero(event[:, 1:] != event[:, :-1], axis=1)
        summary["vertical_cut_crossings"][str(cut)] = crossings.tolist()
    gates = spec["gates"]
    summary["passed"] = (
        all(x is not None and x <= gates["rhat_rank_max"] for x in summary["rhat_rank"])
        and all(x is not None and x >= gates["bulk_ess_min"] for x in summary["ess_bulk"])
        and all(x is not None and x >= gates["tail_ess_min"] for x in summary["ess_tail"])
        and min(min(row) for row in summary["vertical_cut_crossings"].values()) >=
        gates["individual_vertical_cut_crossings_min"]
    )
    return summary


def get_proposal(target, spec):
    cfg = spec["proposal"]
    overridden = modifier(target, tilt=cfg["component_weights_tilt"],
                          covariance_multiplier=cfg["covariance_multiplier"])
    guard = cfg["guard_mass"]
    overridden["weights"] = [(1 - guard) * value for value in overridden["weights"]] + [guard]
    overridden["means"] = overridden["means"] + [cfg["guard_mean"]]
    overridden["covariances"] = overridden["covariances"] + [cfg["guard_covariance"]]
    return BatchDensity(overridden)


def run_method(name, method, target_spec, spec, protocol_id, spec_id, out):
    target = BatchDensity(target_spec)
    proxy_spec = spec["proxy"]
    surrogate = modifier(target_spec, tilt=proxy_spec["component_weights_tilt"],
                         covariance_multiplier=proxy_spec["covariance_multiplier"])
    proxy = None
    if method == "identity_proxy":
        proxy = target
    elif method == "delayed":
        proxy = BatchDensity(surrogate, proxy_spec["finite_protection_log_density"])
    proposal = get_proposal(target_spec, spec)

    keys = seeds(spec, target_spec, method)
    start_keys = keys.pop("start")
    starts = np.stack([target.oracle.independent_draws(np.random.default_rng(seed), 1)[0]
                       for seed in start_keys])
    count = spec["identity_steps"] if method == "identity_proxy" else spec["steps"]
    identity = {"continuous_target": name, "arm": method, "protocol_sha256": protocol_id,
                "continuous_protocol_sha256": spec_id, "theta": "unbounded 2D with Lebesgue measure"}
    start_time = perf_counter()
    raw = sample_fixed(target, proxy, inside, proposal.draw, starts, keys, count, identity,
                       out / f"{name}-{method}.npz")
    elapsed = perf_counter() - start_time
    first, accepted = verify_saved_decisions(raw, target, proxy, proposal)
    total = spec["chains"] * count
    counters = {"proposals": total, "stage_one_passes": first, "retained_moves": accepted,
                "full_density_calls_including_initialization": first + spec["chains"],
                "proxy_calls_including_initialization": total + spec["chains"] if proxy else 0}
    rates = {"first_stage_pass": first / total, "second_stage_given_first": accepted / first,
             "overall": accepted / total}
    reported = {"timing_seconds_with_terminal_io": elapsed, "stream_keys": {**keys, "start": start_keys},
                "counters": counters, "kernel_counters": json.loads(raw["counts_json"].item()),
                "kernel_timing_seconds": json.loads(raw["timing_json"].item()),
                "rates": rates, "all_proposal_decisions_reconstructed": True}
    return raw, reported


def run(config, spec, protocol_id, spec_id, out):
    report = {
        "stage": config["stage"], "protocol_sha256": protocol_id,
        "continuous_protocol_sha256": spec_id, "synthetic_exact_controls": {},
        "arviz_version": az.__version__, "hardware": {"machine": platform.machine(),
                                                    "system": platform.system()},
    }
    compact = {}
    all_streams = []
    for name, target in spec["targets"].items():
        arms, estimates = {}, {}
        exact = exact_endpoints(GaussianMixtureOracle(target), spec)
        for method in ("direct", "delayed"):
            raw, metrics = run_method(name, method, target, spec, protocol_id, spec_id, out)
            chain = raw["eta"]
            stats = statistical_diagnostics(chain, spec)
            metrics["diagnostics"] = stats
            metrics["worst_tail_ess_per_hour"] = min(stats["ess_tail"]) * 3600 / metrics["timing_seconds_with_terminal_io"]
            arms[method] = metrics
            estimates[method] = posterior_endpoints(chain[:, spec["discard"]:, :], spec)
            for field in ("eta", "starts", "proposal_eta", "target", "proxy", "proposal_target",
                          "proposal_proxy", "log_q_ratio", "log_u1", "log_u2", "stage_one",
                          "accepted", "counts_json"):
                compact[f"{name}__{method}__{field}"] = raw[field]
            all_streams.extend(seed for role in metrics["stream_keys"].values() for seed in role)
        compares = matches_endpoints(estimates["direct"], estimates["delayed"], exact, spec["gates"])
        report["synthetic_exact_controls"][name] = {
            "arms": arms, "endpoints": compares,
            "endpoint_count": len(compares),
            "passed": len(compares) == 14 and all(x["passed"] for x in compares.values())
            and all(x["diagnostics"]["passed"] for x in arms.values()),
        }

    name = "degenerate_multimodal"
    identity, metrics = run_method(name, "identity_proxy", spec["targets"][name], spec, protocol_id, spec_id, out)
    passes = identity["stage_one"]
    identical = bool(np.any(passes) and np.array_equal(passes, identity["accepted"]))
    metrics["checked_two_stage_identity"] = identical
    metrics["identity_retained_steps_per_chain"] = spec["identity_steps"] - spec["identity_discard"]
    for field in ("eta", "starts", "proposal_eta", "target", "proxy", "proposal_target",
                  "proposal_proxy", "log_q_ratio", "log_u1", "log_u2", "stage_one",
                  "accepted", "counts_json"):
        compact[f"identity_proxy__{field}"] = identity[field]
    all_streams.extend(seed for role in metrics["stream_keys"].values() for seed in role)
    report["identity_proxy"] = metrics
    report["no_duplicate_chain_transition_streams"] = len(set(all_streams)) == len(all_streams)
    report["comparison_count"] = sum(value["endpoint_count"] for value in report["synthetic_exact_controls"].values())
    report["passed"] = identical and report["no_duplicate_chain_transition_streams"] and all(
        control["passed"] for control in report["synthetic_exact_controls"].values())
    return report, compact



def reconstruct_arrays(archive, prefix):
    return {name[len(prefix):]: archive[name] for name in archive.files if name.startswith(prefix)}


def verify_archive(archive_path, protocol_id, spec_id, finite, spec):
    receipt = load(archive_path.with_suffix(".json"))
    require(receipt["protocol_sha256"] == protocol_id
            and receipt["continuous_protocol_sha256"] == spec_id
            and receipt["finite_oracle_sha256"] == digest(finite)
            and receipt["arrays_sha256"] == digest(archive_path), "Continuous evidence binding changed")

    def recheck_arm(archive, target_spec, name, method, recorded):
        target = BatchDensity(target_spec)
        surrogate = spec["proxy"]
        proxy = None
        if method == "delayed":
            proxy = BatchDensity(modifier(target_spec, tilt=surrogate["component_weights_tilt"],
                                          covariance_multiplier=surrogate["covariance_multiplier"]),
                                 surrogate["finite_protection_log_density"])
        elif method == "identity_proxy":
            proxy = target
        proposal = get_proposal(target_spec, spec)
        prefix = "identity_proxy__" if method == "identity_proxy" else f"{name}__{method}__"
        saved = reconstruct_arrays(archive, prefix)
        ensure_steps = spec["identity_steps"] if method == "identity_proxy" else spec["steps"]
        require(saved["eta"].shape == (spec["chains"], ensure_steps, 2), "Continuous evidence length changed")
        first, accepted = verify_saved_decisions(saved, target, proxy, proposal)
        require(first == recorded["counters"]["stage_one_passes"]
                and accepted == recorded["counters"]["retained_moves"]
                and recorded["stream_keys"] == seeds(spec, target_spec, method),
                "Continuous arm stage counts or streams changed")
        return saved

    outcome = {}
    with np.load(archive_path, allow_pickle=False) as archive:
        for name, target in spec["targets"].items():
            exact = exact_endpoints(GaussianMixtureOracle(target), spec)
            original = receipt["synthetic_exact_controls"][name]
            endpoints = []
            for method in ("direct", "delayed"):
                recorded = original["arms"][method]
                saved = recheck_arm(archive, target, name, method, recorded)
                diagnostics = statistical_diagnostics(saved["eta"], spec)
                require(diagnostics["passed"] == recorded["diagnostics"]["passed"],
                        "Continuous diagnostics verdict changed")
                np.testing.assert_allclose(diagnostics["rhat_rank"], recorded["diagnostics"]["rhat_rank"],
                                           atol=2e-8, rtol=2e-8)
                np.testing.assert_allclose(diagnostics["ess_tail"], recorded["diagnostics"]["ess_tail"],
                                           atol=2e-8, rtol=2e-8)
                require(diagnostics["vertical_cut_crossings"] == recorded["diagnostics"]["vertical_cut_crossings"],
                        "Continuous crossing counts changed")
                endpoints.append(posterior_endpoints(saved["eta"][:, spec["discard"]:, :], spec))
            recomputed = matches_endpoints(*endpoints, exact, spec["gates"])
            require(recomputed.keys() == original["endpoints"].keys(), "Continuous endpoint denominator changed")
            for term, value in recomputed.items():
                other = original["endpoints"][term]
                np.testing.assert_allclose([value["exact"], value["difference"]],
                                           [other["exact"], other["difference"]],
                                           atol=2e-8, rtol=2e-8)
                require(value["gates"] == other["gates"], "Continuous endpoint verdict changed")
            outcome[name] = all(value["passed"] for value in recomputed.values())
        name = "degenerate_multimodal"
        exact = recheck_arm(archive, spec["targets"][name], name, "identity_proxy", receipt["identity_proxy"])
        identity_ok = np.array_equal(exact["stage_one"], exact["accepted"])
        require(identity_ok == receipt["identity_proxy"]["checked_two_stage_identity"],
                "Identity proxy stage-two verdict changed")
    passed = bool(all(outcome.values()) and identity_ok)
    require(passed == receipt["passed"], "Continuous final verdict changed")
    return {"passed": passed, "continuous_targets": outcome, "replayed_comparison_count": 14 * len(outcome),
            "identity_proxy_passed": identity_ok}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--spec", type=Path, default=SPEC)
    parser.add_argument("--finite", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path)
    action.add_argument("--verify-archive", type=Path)
    args = parser.parse_args()
    config, spec = load(args.protocol), load(args.spec)
    spec_id = digest(args.spec)
    protocol_id = digest(args.protocol)
    finite = load(args.finite)
    require(finite["passed"] and finite["protocol_sha256"] == protocol_id,
            "The finite detailed-balance control must pass first")
    require(config["pinned_sha256"][str(SPEC)] == spec_id, "Continuous test specification changed")
    require(az.__version__ == "0.21.0", "Frozen retained-chain MCSE uses ArviZ 0.21.0")
    if args.verify_archive is not None:
        result = verify_archive(args.verify_archive, protocol_id, spec_id, args.finite, spec)
        print(json.dumps(result))
        require(result["passed"], "One or more saved continuous controls failed")
        return
    args.out.mkdir(parents=True, exist_ok=False)
    summary, compact = run(config, spec, protocol_id, spec_id, args.out)
    summary["finite_oracle_sha256"] = digest(args.finite)
    archive = args.out / "continuous-oracles.npz"
    np.savez_compressed(archive, **compact)
    summary["arrays_sha256"] = digest(archive)
    receipt = args.out / "continuous-oracles.json"
    with receipt.open("x") as out:
        json.dump(summary, out, indent=2, allow_nan=False)
        out.write("\n")
    print(json.dumps({"passed": summary["passed"], "comparison_count": summary["comparison_count"],
                      "receipt": str(receipt)}))
    require(summary["passed"], "A continuous target failed the frozen gates")


if __name__ == "__main__":
    main()
