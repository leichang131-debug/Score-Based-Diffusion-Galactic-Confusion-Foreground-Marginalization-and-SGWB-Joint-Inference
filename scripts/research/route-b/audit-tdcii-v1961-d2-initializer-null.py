#!/usr/bin/env python3
"""Independently audit the D2 shared fit-only null initializer on recorded keys."""

import argparse
from collections import Counter
import gzip
from hashlib import file_digest
import json
import math
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch


SCRIPTS = Path("scripts/research/route-b")
ROOT = Path("results/research/route-b")
NEW = ROOT / "v1961-d2-initializer-recheck"
OLD = ROOT / "v1961-jan04-07/d2/development.json.gz"
CONFIG = Path("configs/research/route-b")
PLAN = CONFIG / "v1961-d2-initializer-recheck/protocol.json"
RUNNER = SCRIPTS / "run-tdcii-v1961-d2-initializer-recheck.py"
ARMS = ("baseline", "uniform", "reinit")
METRICS = ("zero_tensor", "zero_trace", "zero_probe")
NULL_FLOOR = 0.015
REINIT_WEAK_MASS = 1e-10


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    return json.loads(path.read_bytes())


def original_acceptance(plan):
    limits = read(Path(plan["original_parent_protocol"]))["acceptance"]
    caps = limits["zero_absolute_caps"]
    absolute = limits["zero_absolute_margins"]
    rel = limits["zero_relative_margin"]
    require(caps == dict(zip(("tensor", "trace", "probe"), (2e-6, 3e-5, 2e-6), strict=True)) and
            absolute == dict(zip(("tensor", "trace", "probe"), (1e-9, 1e-8, 1e-9), strict=True)) and
            rel == 0.01, "Original null gate changed")
    return caps, absolute, rel


def strictly_null(panel, n_fit):
    return not bool((panel.truth[:n_fit] != 0).any() or (panel.trace[:n_fit] != 0).any()
                    or (panel.mass[:n_fit] != 0).any())


def null_metrics(endpoint_rows):
    metrics = {}
    for metric in METRICS:
        points = endpoint_rows[metric]
        require(len(points) == 4 and all(math.isfinite(x) and x >= 0 for x in points),
                "Malformed held null endpoint")
        metrics[metric] = max(points)
    return metrics


def protections(rows, limits):
    """Check each absolute limit and paired limit separately, without averaging."""
    cap, abs_margin, relative = limits
    verdict = {metric: {"baseline_absolute_fails": [], "candidate_absolute_fails": [],
                        "uniform_absolute_diagnostics": [], "paired_fails": [],
                        "maxima": dict.fromkeys(ARMS, 0.0), "worst_paired_excess": -math.inf}
               for metric in METRICS}
    require(rows and len({r["episode_id"] for r in rows}) == len(rows), "Missing or duplicate all-null unit")
    failures = set()
    for row in rows:
        ident = row["episode_id"]
        arms = row["arms"]
        values = {arm: null_metrics(arms[arm]["endpoint_rows"]) for arm in ARMS}
        require(tuple(arms) == ARMS and all(arms[a][k] == values[a][k] for a in ARMS for k in METRICS),
                "Stored null metric does not match readout")
        for metric in METRICS:
            key = metric.removeprefix("zero_")
            report = verdict[metric]
            base, uniform, candidate = (values[arm][metric] for arm in ARMS)
            for arm, value in zip(ARMS, (base, uniform, candidate), strict=True):
                report["maxima"][arm] = max(report["maxima"][arm], value)
            for field, value in (("baseline_absolute_fails", base), ("candidate_absolute_fails", candidate),
                                 ("uniform_absolute_diagnostics", uniform)):
                if value > cap[key]:
                    report[field].append(ident)
                    if field != "uniform_absolute_diagnostics":
                        failures.add(ident)
            excess = candidate - base - max(relative * base, abs_margin[key])
            report["worst_paired_excess"] = max(report["worst_paired_excess"], excess)
            if excess > 0:
                report["paired_fails"].append(ident)
                failures.add(ident)
    return dict(count=len(rows), passed=not failures, failing_episodes=sorted(failures), endpoints=verdict)


def verify_protection_fixture(limits):
    """An unchanged baseline cap failure cannot be erased by improving the candidate."""
    arms = {arm: {"endpoint_rows": dict.fromkeys(METRICS, [0.0]*4),
                  **dict.fromkeys(METRICS, 0.0)} for arm in ARMS}
    above = 2.1e-6
    arms["baseline"]["zero_tensor"] = above
    arms["baseline"]["endpoint_rows"]["zero_tensor"] = [0.0, above, 0.0, 0.0]
    items = [dict(episode_id="baseline-absolute-only-fixture", arms=arms)]
    report = protections(items, limits)
    tensor = report["endpoints"]["zero_tensor"]
    require(report["failing_episodes"] == ["baseline-absolute-only-fixture"] and
            tensor["baseline_absolute_fails"] == ["baseline-absolute-only-fixture"] and
            not tensor["candidate_absolute_fails"] and not tensor["paired_fails"],
            "Prior baseline cap was lost from the pass predicate")
    arms["baseline"]["zero_tensor"] = 0.0
    try:
        protections(items, limits)
    except ValueError as error:
        require(str(error) == "Stored null metric does not match readout", "Wrong altered endpoint refusal")
    else:
        raise ValueError("Altered null maximum was accepted")
    return ["absolute_baseline_failure_retained", "altered_stored_maximum_rejected"]


def panel_for(r8, ops, row, family):
    cells = ops.src["r3"]["cells"](family, ops.cfg["training"])
    cell, = (c for c in cells if "|".join(f"{x:.12g}" for x in c) == row["cell"])
    panel, calibration = ops.prepare(r8["R5"]["make_panel"](ops.src, ops.cfg, cell, row["episode_seed"]))
    require(panel.fingerprint == row["paired_input_sha256"], "Replay used different input")
    return panel, calibration


def inspect_null(r8, ops, original, initialize, panel, calibration, arm, basis=None):
    n = ops.cfg["training"]["fit_centers_per_episode"]
    require(n == 6 and strictly_null(panel, n), "Null action without complete zero fit labels and trace")
    co = ops.coefficients(arm, calibration)
    state, info = initialize(ops.src, ops.cfg, panel, co, arm, ops.spec["initialization"])
    require(info["recheck_policy"] == "shared_exact_zero" and info["common_null_delta_floor"] == NULL_FLOOR,
            "All-arm full-null action or delta floor differs")
    prior, _ = original(ops.src, ops.cfg, panel, co, arm, ops.spec["initialization"])
    original_state = r8["FIXTURE"]["checkpoint"](prior)
    init_state = r8["FIXTURE"]["checkpoint"](state)
    weak = panel.masks["weak"]
    require(len(weak) == 256 and np.count_nonzero(weak) == 16 and not panel.masks["strong"].any(),
            "Null axis partition changed")
    output = tuple(name for name, _ in state.model.named_parameters()).index("output_bias")
    fixed = np.r_[True, True, np.zeros(256, dtype=bool)]
    require(r8["same_nonweak_bias"](init_state, original_state, fixed, output),
            "Null initializer modified group logits, hidden parameters or Adam state")
    delta_cap = np.nextafter(ops.cfg["d2"]["delta_cap"], 0.0)
    p0 = (NULL_FLOOR / delta_cap) ** 4
    base_mass_cap = r8["bounds"](ops.cfg)
    require(ops.spec["initialization"]["mass_floor"] == REINIT_WEAK_MASS and 0 < p0 < 1 and
            0 < REINIT_WEAK_MASS < base_mass_cap, "Original strict mass bounds changed")
    pw = REINIT_WEAK_MASS / base_mass_cap
    encoded = np.full(256, np.log(p0) - np.log1p(-p0))
    if arm == "reinit":
        encoded[weak] = np.log(pw) - np.log1p(-pw)
    # Use a rounding allowance to compare np/math scalar implementations, not a statistical threshold.
    atol = 32 * np.finfo(np.float64).eps * np.max(np.abs(encoded))
    for copy in ("model", "ema"):
        np.testing.assert_allclose(init_state[copy]["output_bias"][2:].numpy(), encoded, atol=atol, rtol=0)
    sha_state = r8["state_digest"](ops.src, state)
    if basis is not None:
        require(sha_state == basis, "Held readout influenced null initializer")
    head = ops.src["engine"]["Head"]({name: value.detach().numpy() for name, value in state.ema.items()})
    with torch.no_grad():
        mass, delta, log_pi = ops.src["r3"]["model_masses"](ops.src["engine"], head, panel, slice(0, n), ops.cfg["d2"])
    require(bool(torch.isfinite(mass).all() and (delta > 0).all() and (delta < delta_cap).all()) and
            float((log_pi.exp().sum(1) - 1).abs().max()) <= 1e-10,
            "Auxiliary strict density support or mixing normalization failed")
    return dict(state_sha256=sha_state, displacement_min=float(delta.min()), displacement_max=float(delta.max()))


def substitute(panel, **changes):
    return SimpleNamespace(**(vars(panel) | changes))


def controlled_inputs(r8, ops, original, initialize, families):
    """Use existing inputs and deterministic perturbations, without a fresh random draw."""
    n = ops.cfg["training"]["fit_centers_per_episode"]
    output = {}
    for family, rows in families.items():
        seen = set()
        for row in rows:
            cell = row["cell"]
            if cell in seen:
                continue
            seen.add(cell)
            panel, cal = panel_for(r8, ops, row, family)
            is_null = strictly_null(panel, n)
            require(is_null == (family == "exact_zero"), "Label predicate identifies wrong stratum")
            if is_null:
                panel_change = substitute(panel, features=panel.features.clone(), truth=panel.truth.clone(),
                                       trace=panel.trace.clone(), mass=panel.mass.copy())
                panel_change.features[panel.readout] = -7.5
                panel_change.truth[panel.readout] = 1e4
                panel_change.trace[panel.readout] = 1e4
                panel_change.mass[panel.readout] = 1e4
                for arm in ARMS:
                    base = inspect_null(r8, ops, original, initialize, panel, cal, arm)
                    inspect_null(r8, ops, original, initialize, panel_change, cal, arm, base["state_sha256"])
                    co = ops.coefficients(arm, cal)
                    for field in ("truth", "trace", "mass"):
                        old_array = getattr(panel, field)
                        changed = old_array.copy() if field == "mass" else old_array.clone()
                        bad = substitute(panel, **{field: changed})
                        # Last fit row ensures an off-by-one implementation cannot pass.
                        for poison in (1e-14, float("nan"), -1e-14):
                            changed[n-1].reshape(-1)[0] = poison
                            require(not strictly_null(bad, n), "Poison fixture did not modify fit inputs")
                            try:
                                state, details = initialize(ops.src, ops.cfg, bad, co, arm,
                                                            ops.spec["initialization"])
                            except ValueError:
                                continue
                            require(math.isfinite(poison) and poison >= 0 and
                                    (not details or details.get("recheck_policy") != "shared_exact_zero"),
                                    f"Malformed or partially null {field} accepted")
                            prior, _ = original(ops.src, ops.cfg, bad, co, arm, ops.spec["initialization"])
                            require(r8["state_digest"](ops.src, state) == r8["state_digest"](ops.src, prior),
                                    "Partial/near-null poisoning changed the old initialization path")
                    synthetic_mass = panel.mass.copy()
                    synthetic_truth, synthetic_trace = panel.truth.clone(), panel.trace.clone()
                    synthetic_mass[:, 0] = 1e-14
                    synthetic_truth[:] = torch.as_tensor((synthetic_mass @ panel.gram.numpy()).reshape(
                        synthetic_truth.shape), dtype=synthetic_truth.dtype)
                    synthetic_trace[:] = torch.as_tensor(synthetic_mass.sum(axis=1), dtype=synthetic_trace.dtype)
                    tiny = substitute(panel, mass=synthetic_mass, truth=synthetic_truth, trace=synthetic_trace)
                    require(not strictly_null(tiny, n), "Consistent tiny nonzero fixture became null")
                    state, details = initialize(ops.src, ops.cfg, tiny, co, arm, ops.spec["initialization"])
                    prior, _ = original(ops.src, ops.cfg, tiny, co, arm, ops.spec["initialization"])
                    require((not details or details.get("recheck_policy") != "shared_exact_zero") and
                            r8["state_digest"](ops.src, state) == r8["state_digest"](ops.src, prior),
                            "Consistent tiny nonzero input changed the original initializer")
                output[f"{family}:{cell}"] = dict(key=row["episode_seed"], initialization_unchanged_by_held_rows=True,
                                                 all_arms_refuse_shared_branch_or_fail_closed=27,
                                                 consistent_tiny_nonzero_original_exact=3)
                continue
            policies = {}
            for arm in ARMS:
                co = ops.coefficients(arm, cal)
                state, details = initialize(ops.src, ops.cfg, panel, co, arm, ops.spec["initialization"])
                prior, _ = original(ops.src, ops.cfg, panel, co, arm, ops.spec["initialization"])
                policy = "inherited" if details is None else details["recheck_policy"]
                require(policy != "shared_exact_zero", "Nonzero fit entered full-null branch")
                if arm != "reinit" or family != "sparse_weak":
                    require(r8["state_digest"](ops.src, state) == r8["state_digest"](ops.src, prior),
                            "Full-null work modified an original nonzero arm")
                policies[arm] = policy
            output[f"{family}:{cell}"] = dict(key=row["episode_seed"], policies=policies)
    return output


def replay_nulls(r8, ops, original, initialize, rows):
    all_out, activation, minimum = [], Counter(), math.inf
    for row in rows:
        panel, cal = panel_for(r8, ops, row, "exact_zero")
        ident, results = row["episode_id"], {}
        for arm in ARMS:
            start = inspect_null(r8, ops, original, initialize, panel, cal, arm)
            ret = r8["train"](ops, panel, arm, cal, {})
            require(ret["guards_passed"] and ret["updates"] == 24 and
                    max(x["added_gradient_fraction"] for x in ret["guard_and_axis_block_trace"]) <= .25,
                    "Replayed optimizer failed original guard")
            require(ret == row["arms"][arm], f"Null ledger differs at {ident}/{arm}")
            minimum = min(minimum, start["displacement_min"])
            results[arm] = dict(terminal_sha256=ret["terminal_sha256"], endpoint_rows=ret["endpoint_rows"],
                                initial=start, **null_metrics(ret["endpoint_rows"]))
            activation[arm] += 1
        all_out.append(dict(episode_id=ident, arms=results))
    return all_out, dict(activation), minimum


def audit(args):
    runner = runpy.run_path(str(RUNNER))
    plan = runner["lock_plan"](args.protocol)
    r8, ops, original, initialize = runner["load_operations"](plan)
    previous = read(OLD)
    previous_nulls = previous["families"]["exact_zero"]
    limits = original_acceptance(plan)
    old_verdict = protections(previous_nulls, limits)
    require(len(old_verdict["failing_episodes"]) == 5, "Original failed units changed")
    fixtures = controlled_inputs(r8, ops, original, initialize, previous["families"])
    engineering_file = args.evidence / "engineering.json"
    archive_file = args.evidence / "opened-null-replay.json"
    engineering = read(engineering_file)
    require(engineering["opened_null_sha256"] == sha(archive_file) and engineering["passed"] and
            engineering["runner_sha256"] == sha(RUNNER) and engineering["protocol_sha256"] == sha(args.protocol),
            "Archived diagnostic replay lacks a matching engineering receipt")
    reopened_nulls = read(archive_file)["families"]["exact_zero"]
    identities = lambda rows: [(r["episode_id"], r["episode_seed"], r["paired_input_sha256"]) for r in rows]
    require(identities(previous_nulls) == identities(reopened_nulls) and len(reopened_nulls) == 48,
            "Prior null keys changed order or identity")
    replayed, old_activation, old_minimum = replay_nulls(r8, ops, original, initialize, reopened_nulls)
    original_key_diagnostic = protections(replayed, limits)
    archived_replays = {r["episode_id"]: {arm: a["terminal_sha256"] for arm, a in r["arms"].items()}
                        for r in replayed}
    base = dict(schema="tdcii-v1961-d2-shared-null-audit-v1", protocol_sha256=sha(args.protocol),
                runner_sha256=sha(RUNNER), auditor_sha256=sha(Path(__file__)),
                historical_sha256=sha(OLD), engineering_sha256=sha(engineering_file),
                engineering_opened_null_sha256=sha(archive_file), frozen_delta_floor=NULL_FLOOR,
                original_reinit_weak_mass_floor=REINIT_WEAK_MASS, checked_training_and_ema=fixtures,
                protection_fixture_refusals=verify_protection_fixture(limits),
                public_archive_original_gates=old_verdict, public_archive_same_key_diagnostic=original_key_diagnostic,
                archive_activations=old_activation, archive_minimum_displacement=old_minimum,
                archived_same_key_replays=archived_replays, confirmation_opened=False, new_inputs_generated=False)
    if args.archived_only:
        return base
    current_file = args.evidence / "development.json.gz"
    data = read(current_file)
    lock_file = args.evidence / "execution-lock.json"
    lock = read(lock_file)
    require(data["protocol_sha256"] == sha(args.protocol) == lock["protocol"] and
            data["runner_sha256"] == sha(RUNNER) == lock["runner"] and data["lock_sha256"] == sha(lock_file)
            and data["restrictions"] == plan["restrictions"] == lock["restrictions"], "Wrong development receipt scope")
    require(not lock["restrictions"]["synthetic_confirmation_opened"] and
            lock["restrictions"]["historical_archive_use"] == "read-only", "Sealed flow altered")
    require(plan["shared_null"]["null_delta_floor"] == NULL_FLOOR and
            plan["shared_null"]["old_delta_floor"] == ops.src["old"]["models"]["initial_delta_clip"][0],
            "Registered common null initializer changed")
    for family, rows in data["families"].items():
        for row in rows:
            for arm in ARMS:
                initialization = row["arms"][arm]["initialization"]
                active = initialization is not None and initialization.get("recheck_policy") == "shared_exact_zero"
                require(active == (family == "exact_zero"), f"Null policy claimed in wrong stratum: {row['episode_id']}/{arm}")
    current_nulls = data["families"]["exact_zero"]
    require(len(current_nulls) == 48 and
            not {r["episode_seed"] for r in previous_nulls} & {r["episode_seed"] for r in current_nulls} and
            not {r["paired_input_sha256"] for r in previous_nulls} & {r["paired_input_sha256"] for r in current_nulls},
            "Missing or overlapping archived and new null denominators")
    result, activation, minimum = replay_nulls(r8, ops, original, initialize, current_nulls)
    latest_verdict = protections(result, limits)
    return dict(base, development_sha256=sha(current_file), execution_lock_sha256=sha(lock_file),
                registered_development_null_gates=latest_verdict, current_activations=activation,
                current_minimum_displacement=minimum,
                new_bitwise_replays={r["episode_id"]: {arm: a["terminal_sha256"] for arm, a in r["arms"].items()}
                                     for r in result})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PLAN)
    parser.add_argument("--evidence", type=Path, default=NEW)
    parser.add_argument("--archived-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(audit(args), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
