#!/usr/bin/env python3
"""Recalculate formal LC1 acceptance from registered observations and raw PF terms."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import runpy

import numpy as np


def check(condition, description):
    if not condition:
        raise ValueError(description)


def verify(archive, receipt_only=False):
    runner = Path("scripts/research/route-b/run-tdcii-p66-lc58-confirm.py")
    api = runpy.run_path(str(runner))
    read, digest, arrays = (api[name] for name in ("read", "digest", "load_npz"))
    frozen = api["PREP"]
    for path, sha in api["PINNED"].items():
        check(digest(path) == sha, f"Frozen input: {path}")
    plan = read(frozen / "confirmation-plan.json")
    prep = read(api["CONFIG"])
    layout = read(frozen / "confirmation-probes.json")
    nodes = arrays(frozen / "confirmation-probes.npz")
    run = read(archive / "run.json")
    check(run["mode"] == "formal" and run["formal_confirmation_opened"]
          and run["p66_long_chains_paused"], "Formal scope")
    check(run["plan_sha256"] == api["PLAN_SHA"] and run["namespaces"] == plan["namespace"]
          and run["weights"] == plan["weights"] and run["lambda_value"] == plan["lambda_value"],
          "Frozen target and namespaces")
    check(run == api["expected_run"]("formal", plan), "Exact formal executor and source-tree identity")
    prep_api = runpy.run_path(str(api["SCRIPTS"] / "run-tdcii-p66-lc58-prep.py"))
    setup = prep_api["setup"]()
    check(setup["weights"] == run["weights"], "Weight identity")
    weight_hashes = {seed: digest(Path(path)) for seed, path in run["weights"]["physical"].items()}
    later_phases = ("lc2", "chunks", "chunks-committed", "scores", "scores-committed", "lc3", "lc4")
    check(not any((archive / name).exists() for name in later_phases), "LC1-only capture")

    run_hash = digest(archive / "run.json")
    probes, inventory = [], {}
    if receipt_only:
        probe_specs = list(api["specs"](run, probes=True))
        observed = set()
        check({path.name for path in (archive / "probes").iterdir()} ==
              {api["chunk_path"](Path("."), spec).name for spec in probe_specs}, "Published probe directory")
        for spec in probe_specs:
            name = api["chunk_path"](Path("."), spec).name
            path = archive / "probes" / name / "receipt.json"
            receipt = read(path)
            marker = read(archive / "probes-committed" / name / "receipt.json")
            sha = digest(path)
            check(receipt["spec"] == spec and receipt["run_sha256"] == run_hash
                  and marker == {"chunk_receipt_sha256": sha}
                  and spec["start"] == 0 and spec["stop"] == 1, "Published probe lineage")
            inventory[name] = sha
            observed.add((spec["center"], spec["law"], spec["start"]))
    else:
        probes, inventory = api["inventory"](archive / "probes", run, run_hash, probes=True)
        observed = {(spec["center"], spec["law"], int(data["replicate"][0])) for spec, data in probes}
    registered = {(row["center"], row["law"], row["replicate"]) for row in layout["observation_keys"]}
    check(observed == registered and len(inventory) == 8, "Exactly eight registered observation IDs")
    keys = ("pair_error_range_nat", "strict_refinement_max_nat", "terminal_sensitivity_max_nat")
    thresholds = plan["thresholds"]
    sensitivity = thresholds["lc1_refinement_and_terminal_sensitivity_nat"]
    limits = [thresholds["lc1_pair_range_nat"], sensitivity, sensitivity]
    receipt_path = archive / "lc1" / "receipt.json"
    receipt = read(receipt_path)
    receipt_hash = digest(receipt_path)
    check(read(archive / "stage-committed" / "lc1" / "receipt.json") ==
          {"stage_receipt_sha256": receipt_hash}, "Stage marker")
    check(receipt["bindings"] == dict(run_sha256=run_hash, probe_receipts=inventory), "LC1 data lineage")
    result = receipt["result"]
    payload_path = archive / "lc1" / "lc1-values.npz"
    payload_hash = digest(payload_path)
    check(receipt["artifacts"] == {"lc1-values.npz": payload_hash}
          and result["archive"]["sha256"] == payload_hash, "Raw LC1 archive custody")
    fields = ["analytic_nat", "strict_pf_nat", "tighter_pf_nat",
              "gaussian_minus_analytic_terminal_nat", "strict_nfe", "tighter_nfe"]
    check(result["columns"] == fields and not receipt["error"], "LC1 numerical schema")
    archive_columns = arrays(payload_path)
    received = {(row["center"], row["law"], row["replicate"], row["seed"]): row for row in result["rows"]}
    seeds = prep["seeds"]
    check(set(received) == {(*obs, seed) for obs in registered for seed in seeds}
          and len(result["rows"]) == len(received) == 16, "All 16 seed–observation groups")
    reports, expected_keys = [], set()
    for (center, domain, replica, seed), row in sorted(received.items()):
        prefix = f"center-{center}/{domain}/seed-{seed}"
        expected_keys.update(f"{prefix}/{name}" for name in ("index", "theta", "values"))
        expected = nodes[f"center-{center}/lc1"]
        count = len(expected)
        check(count == row["probes"] == row["frozen_probes"], "Registered parameter node count")
        np.testing.assert_array_equal(archive_columns[f"{prefix}/index"], np.arange(count))
        np.testing.assert_array_equal(archive_columns[f"{prefix}/theta"], expected)
        values = archive_columns[f"{prefix}/values"]
        check(values.shape == (count, len(fields)), "ODE and likelihood columns")
        if row["numerical_failures"] or not np.isfinite(values).all():
            reports.append(dict(center=center, law=domain, replicate=replica, seed=seed,
                                evaluations=count, passed=False, failure="nonfinite or failed evaluations"))
            continue
        ana, strict, tight, terminal, nfe, tighter_nfe = values.T
        recomputed = [float(np.ptp(ana - strict)), float(np.max(np.abs(strict - tight))),
                      float(np.max(np.abs(terminal)))]
        np.testing.assert_array_equal(recomputed, [row[k] for k in keys])
        check(np.all(nfe > 0) and np.all(tighter_nfe > 0)
              and np.all(nfe == nfe.astype(int)) and np.all(tighter_nfe == tighter_nfe.astype(int)),
              "ODE function evaluations")
        passed = recomputed[0] <= limits[0] and all(x < cut for x, cut in zip(recomputed[1:], limits[1:], strict=True))
        check(passed == row["passed"], "Independent per-group gate")
        errors = ana - strict
        h = float(thresholds["h"])
        anchor = setup["centers"][center]
        directional = {}
        for name, direction in zip(plan["direction_names"], setup["dirs"], strict=True):
            ids = [np.flatnonzero(np.all(expected == anchor + sign * h * direction, axis=1))
                   for sign in (-1, 1)]
            check(all(len(x) == 1 for x in ids), "Registered directional endpoints")
            directional[name] = float(abs(errors[ids[1][0]] - errors[ids[0][0]]))
        reports.append(dict(center=center, law=domain, replicate=replica, seed=seed,
                            evaluations=count, numerical_failure_count=0,
                            directional_pair_error_nat=directional,
                            passed=passed, strict_total_nfe=int(nfe.sum()),
                            tighter_total_nfe=int(tighter_nfe.sum()), **dict(zip(keys, recomputed, strict=True))))
    check(set(archive_columns) == expected_keys, "No unexpected or missing evaluations")
    passed = all(row["passed"] for row in reports)
    check(result["passed"] == passed, "Independent LC1 gate")
    if passed and not receipt_only:
        bindings, *_ = api["stage_bindings"](archive, "lc2", run, run_hash)
        check(bindings["lc1"] == receipt_hash, "LC2 input handoff")
    maxima = {str(seed): {key: max((row[key] for row in reports if row["seed"] == seed and key in row),
                                  default=None) for key in keys} for seed in seeds}
    return dict(
        independent_replay_passed=True, lc1_passed=passed, lc2_eligible=passed,
        lc2_started=False, p66_long_chains_paused=True,
        probe_payloads_verified=not receipt_only, live_lc2_handoff_verified=passed and not receipt_only,
        numerical_failure_count=sum(len(row["numerical_failures"]) for row in received.values()),
        numerical_failure_rate=sum(len(row["numerical_failures"]) for row in received.values())
                               / sum(row["probes"] for row in received.values()),
        observation_count=len(inventory), seed_observation_groups=len(reports),
        seed_node_evaluations=sum(row["evaluations"] for row in reports),
        thresholds={key: {"operator": relation, "nat": limit}
                    for key, relation, limit in zip(keys, ("<=", "<", "<"), limits, strict=True)},
        per_seed_maxima_nat=maxima, groups=reports, probe_receipt_sha256=inventory,
        max_band_covariance_relative_error=max((float(a["band_cov_relative_error"]) for _, a in probes), default=None),
        max_projected_covariance_whitened_error=max((float(a["projection_online_whitened_error"]) for _, a in probes), default=None),
        plan_sha256=run["plan_sha256"], run_sha256=run_hash, physical_ema_sha256=weight_hashes,
        lc1_receipt_sha256=receipt_hash, lc1_values_sha256=payload_hash,
        probe_generation_seconds=sum(read(p / "receipt.json")["wall_seconds"]
                                     for p in (archive / "probes").iterdir() if p.name in inventory),
        lc1_wall_seconds=receipt["wall_seconds"], lc1_peak_rss_bytes=receipt["peak_rss_bytes"],
        ode_settings=setup["model_cfg"]["numerical"],
        verifier_environment=dict(platform=platform.platform(), python=platform.python_version(),
                                  packages={name: importlib.metadata.version(name)
                                            for name in ("numpy", "scipy", "jax", "jaxlib")}),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--receipt-only", action="store_true",
                        help="Audit GitHub evidence with probe receipts instead of local observation arrays")
    args = parser.parse_args()
    print(json.dumps(verify(args.archive.resolve(), args.receipt_only), indent=2, sort_keys=True, allow_nan=False))
