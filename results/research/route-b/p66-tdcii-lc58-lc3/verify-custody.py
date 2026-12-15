#!/usr/bin/env python3
"""Check the saved LC3 inputs, score chunks, witness IDs and formal stage lineage."""

import argparse
import json
from pathlib import Path
import runpy

import numpy as np


def check(condition, description):
    if not condition:
        raise ValueError(description)


def verify(live):
    script = Path("scripts/research/route-b/run-tdcii-p66-lc58-confirm.py")
    api = runpy.run_path(str(script))
    read, digest = api["read"], api["digest"]
    for path, sha256 in api["PINNED"].items():
        check(digest(path) == sha256, f"Changed frozen input: {path}")
    plan = read(api["PREP"] / "confirmation-plan.json")
    run = read(live / "run.json")
    check(run == api["expected_run"]("formal", plan) and run["p66_long_chains_paused"],
          "Frozen formal identity")
    run_hash = digest(live / "run.json")
    check(not (live / "lc4").exists(), "LC4 has started")

    bindings, probes, observations, input_receipts = api["stage_bindings"](live, "lc3", run, run_hash)
    scores, score_receipts = api["inventory"](live / "scores", run, run_hash, source=input_receipts)
    api["check_source_scores"](observations, scores)
    bindings["score_receipts"] = score_receipts
    check(len(probes) == 8 and len(observations) == len(scores) == 40, "Fixed observation and block counts")
    input_count = sum(len(data["y"]) for _, data in observations)
    check(input_count == plan["formal_count_total"] == 19200, "Fixed 19,200-row cohort")
    dev = api["PREP"].parent / "p66-tdcii-lc58-executor"
    dev_archive = dev / "development-observations.npz"
    check(digest(dev_archive) == read(dev / "readiness.json")["development_observation_archive_sha256"],
          "Archived rehearsal observation identity")
    dev_data = api["load_npz"](dev_archive)
    overlap = {}
    for name in ("observation_hash", "noise_hash", "foreground_hash"):
        historical = {v for field, values in dev_data.items() if field.endswith(f"/{name}") for v in values}
        current = {v for _, data in observations for v in data[name]}
        overlap[name] = len(current & historical)
    check(not any(overlap.values()), "Physical fingerprints overlap executor rehearsal")

    for stage in ("lc1", "lc2"):
        archived = api["PREP"].parent / f"p66-tdcii-lc58-{stage}"
        check(read(archived / "acceptance.json")["run_sha256"] == run_hash,
              f"{stage} published run lineage")
        check(digest(archived / stage / "receipt.json") == bindings[stage], f"{stage} published receipt")
    path = live / "lc3" / "receipt.json"
    receipt = read(path)
    result = receipt["result"]
    receipt_hash = digest(path)
    check(read(live / "stage-committed/lc3/receipt.json") == {"stage_receipt_sha256": receipt_hash},
          "LC3 stage marker")
    check(receipt["bindings"] == bindings, "LC3 upstream and score receipt bindings")
    payload = live / "lc3/lc3-scores.npz"
    payload_hash = digest(payload)
    check(receipt["artifacts"] == {payload.name: payload_hash} and not receipt["error"]
          and result["archive"] == {"path": payload.name, "sha256": payload_hash}, "LC3 payload identity")
    consolidated = api["load_npz"](payload)
    used_keys = set()
    for spec, data in scores:
        prefix = f"center-{spec['center']}/{spec['law']}"
        indices = slice(spec["start"], spec["stop"])
        for name, value in data.items():
            used_keys.add(f"{prefix}/{name}")
            archived = consolidated[f"{prefix}/{name}"]
            np.testing.assert_array_equal(value, archived[:, indices] if name == "finite" else archived[indices])
    check(used_keys == set(consolidated), "Consolidated array completeness")

    P = runpy.run_path(str(api["SCRIPTS"] / "run-tdcii-p66-lc58-prep.py"))
    s = P["setup"]()
    witness_ids = {}
    for spec, data in observations:
        cell = (spec["center"], spec["law"])
        z, _, _ = P["state"](data["C"], data["y"], s["centers"][cell[0]], s)
        norm_sq = np.einsum("ni,ni->n", z, z)
        j = int(np.argmax(norm_sq))
        largest = (float(norm_sq[j]), int(data["replicate"][j]), str(data["observation_hash"][j]))
        if cell not in witness_ids:
            check(spec["start"] == 0, "Missing first witness")
            witness_ids[cell] = {"first": (float(norm_sq[0]), 0, str(data["observation_hash"][0])),
                                 "max_white_norm": largest}
        if largest[0] > witness_ids[cell]["max_white_norm"][0]:
            witness_ids[cell]["max_white_norm"] = largest
    declared = set()
    for row in result["ode_audits"]:
        cell = (row["center"], row["law"])
        role = row["role"]
        _, replica, fingerprint = witness_ids[cell][role]
        check(row["replicate"] == replica and row["observation_hash"] == fingerprint, "ODE witness identity")
        key = (*cell, role, row["seed"])
        check(key not in declared, "Duplicate ODE witness check")
        declared.add(key)
    expected = {(*cell, role, seed) for cell, witnesses in witness_ids.items()
                for role, (_, replica, _) in witnesses.items() if role == "first" or replica != 0
                for seed in s["cfg"]["seeds"]}
    check(declared == expected, "All registered ODE witnesses and both seeds")

    inventory = {}
    for folder, hashes in (("chunks", input_receipts), ("scores", score_receipts)):
        inventory[folder] = {}
        for name, sha in hashes.items():
            receipt_path = live / folder / name / "receipt.json"
            item = read(receipt_path)
            check(digest(receipt_path) == sha, "Block receipt consistency")
            inventory[folder][name] = dict(
                receipt_sha256=sha, receipt=item, marker=read(live / f"{folder}-committed" / name / "receipt.json"))
    times = {folder: sum(row["receipt"]["wall_seconds"] for row in records.values())
             for folder, records in inventory.items()}
    times["finalization"] = receipt["wall_seconds"]
    counted_seconds = sum(times.values())
    check(counted_seconds <= plan["resources"]["stage_seconds"], "Frozen compute time budget")
    admitted = False
    try:
        next_bindings, *_ = api["stage_bindings"](live, "lc4", run, run_hash)
        check(next_bindings["lc3"] == receipt_hash and result["passed"], "LC4 handoff")
        admitted = True
    except ValueError as exc:
        check(str(exc) == "lc3 scientific gate failed" and not result["passed"],
              f"Unexpected LC4 entry outcome: {exc}")

    return dict(
        verified=True, eligible_for_lc4=admitted, lc4_started=False, p66_long_chains_paused=True,
        LC3_passed=result["passed"], observed_rows=input_count, observation_blocks=len(observations),
        score_blocks=len(scores), run_sha256=run_hash, lc3_receipt_sha256=receipt_hash,
        score_array_sha256=payload_hash, bindings=bindings, block_inventory=inventory,
        accounted_seconds=times, accounted_total_seconds=counted_seconds,
        stage_budget_seconds=plan["resources"]["stage_seconds"],
        finalize_peak_rss_bytes=receipt["peak_rss_bytes"],
        max_band_covariance_relative_error=max(float(a["band_cov_relative_error"]) for _, a in observations),
        max_whitened_covariance_overlap_error=max(float(a["projection_online_whitened_error"]) for _, a in observations),
        fingerprint_overlap_with_development_rehearsal=overlap, ode_witness_count=len(declared),
        ode_witnesses={f"{cell[0]}/{cell[1]}": witnesses for cell, witnesses in witness_ids.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("live_run", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.live_run), indent=2, sort_keys=True, allow_nan=False))
