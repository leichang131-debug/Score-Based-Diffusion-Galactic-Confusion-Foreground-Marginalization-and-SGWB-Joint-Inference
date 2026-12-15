#!/usr/bin/env python3
"""Check the supplemental stream, exact committed block bytes and LC4 review scope."""
import argparse
import json
from pathlib import Path
import runpy

import numpy as np


DRIVER = Path("scripts/research/route-b/run-tdcii-p66-lc58-confirm.py")
ROOT = Path("results/research/route-b/p66-tdcii-lc58-lc3-precision")
ORIGINAL = Path("runs/research/route-b/tdcii-lc58-confirmation")


def verify(live, replay):
    api = runpy.run_path(str(DRIVER))
    retest = runpy.run_path(str(ROOT / "run-retest.py"))
    read, digest, check = (api[k] for k in ("read", "digest", "check"))
    plan, P, s, manifest, original = retest["setup"]()
    run_hash = digest(live / "run.json")
    original_hash = digest(ORIGINAL / "run.json")
    check(read(live / "run.json") == manifest, "New run has exact frozen manifest")
    observations, inputs = api["inventory"](live / "chunks", manifest, run_hash)
    check(len(observations) == plan["resources"]["projected_chunk_count"], "Seven observation blocks")
    overlap = retest["disjoint"](observations, original)
    receipt_file = live / "retest/receipt.json"
    receipt = read(receipt_file)
    result = receipt["result"]
    artifact = live / "retest/retest-scores.npz"
    receipt_hash, artifact_hash = digest(receipt_file), digest(artifact)
    check(read(live / "stage-committed/retest/receipt.json") == {"stage_receipt_sha256": receipt_hash},
          "Final stage checksum")
    check(receipt["error"] is None and receipt["artifacts"] == {artifact.name: artifact_hash},
          "Raw target-score array checksum")
    check(replay["independent_replay_passed"] and replay["receipt_sha256"] == receipt_hash
          and replay["score_array_sha256"] == artifact_hash and replay["retest_passed"] == result["passed"],
          "Independent numerical and statistical review binds exact arrays and verdict")
    score_artifact = api["load_npz"](artifact)
    scores, blocks = {}, []
    whitened = []
    for spec, observed in observations:
        name = api["chunk_path"](Path("."), spec).name
        location = live / "scores" / name
        path = location / "receipt.json"
        chunk = read(path)
        marker = read(live / "scores-committed" / name / "receipt.json")
        score_hash = digest(path)
        check(chunk["spec"] == spec and chunk["run_sha256"] == run_hash and
              chunk["source_sha256"] == inputs[name] and chunk["data_sha256"] == digest(location / "data.npz")
              and marker == {"chunk_receipt_sha256": score_hash}, "Committed score bytes and lineage")
        scored = api["load_npz"](location / "data.npz")
        check(set(scored) == set(score_artifact), "Targeted score arrays")
        for key in scored:
            rng = slice(spec["start"], spec["stop"])
            merged = score_artifact[key][:,rng] if key == "finite" else score_artifact[key][rng]
            np.testing.assert_array_equal(scored[key],merged)
        for key in ("replicate", "observation_hash"):
            np.testing.assert_array_equal(scored[key],observed[key])
        scores[name] = score_hash
        original_input = live / "chunks" / name / "receipt.json"
        blocks.append(dict(block=name,input_receipt=read(original_input),input_receipt_sha256=inputs[name],
                           score_receipt=chunk,score_receipt_sha256=score_hash))
        z,_,_ = P["state"](observed["C"],observed["y"],s["centers"][plan["center"]],s)
        norms = np.sum(z*z,axis=1)
        j = int(np.argmax(norms))
        whitened.append((float(norms[j]),int(observed["replicate"][j]),str(observed["observation_hash"][j])))
    n = sum(len(a["replicate"]) for _,a in observations)
    check(n == plan["n"] and overlap == result["fingerprint_overlap"], "Observation count and independence")
    check(receipt["bindings"] == dict(plan_sha256=digest(ROOT/"plan.json"),run_sha256=run_hash,
          chunk_receipts=inputs,score_receipts=scores,original_lc3=manifest["original_lc3_receipt_sha256"]),
          "Preserved LC3 decision and both streams")
    norm,j,fingerprint=max(whitened,key=lambda row:row[0])
    check(norm == result["max_whitened_norm_sq"], "Maximum whitened-norm witness")
    for seed in plan["seeds"]:
        rows = [o for o in result["ode_audits"] if o["seed"] == seed]
        actual = {(row["replicate"],row["observation_hash"]) for row in rows}
        expected = {(0,str(score_artifact["observation_hash"][0])),(j,fingerprint)}
        check(actual == expected and len(actual) == len(rows), "Witness IDs of both frozen seeds")

    canonical_lc4_blocked = False
    try:
        api["stage_bindings"](ORIGINAL,"lc4",original,original_hash)
    except ValueError as exc:
        check(str(exc)=="lc3 scientific gate failed",f"Unexpected original gate outcome: {exc}")
        canonical_lc4_blocked = True
    check(canonical_lc4_blocked and not (ORIGINAL/"lc4").exists(), "Original formal gate remains intact")
    original_lc3 = read(ORIGINAL/"lc3/receipt.json")["result"]
    check(original_lc3["status_counts"]["passed_equivalent"] == 46
          and original_lc3["status_counts"]["insufficient_evidence"] == 2
          and original_lc3["complete_family"] and original_lc3["execution_passed"],
          "Complete preserved original stage")
    totals={kind:sum(row[kind]["wall_seconds"] for row in blocks)
            for kind in ("input_receipt","score_receipt")}
    totals["finalization"]=receipt["wall_seconds"]
    check(sum(totals.values())<=plan["resources"]["stage_seconds"],"Frozen resource ceiling")
    return dict(verified=True,plan_sha256=digest(ROOT/"plan.json"),run_sha256=run_hash,
                new_observations=n,input_and_score_blocks=len(scores), original_lc3_passed=False,
                original_observations_added=0, original_lc3_receipt_sha256=manifest["original_lc3_receipt_sha256"],
                original_lc1_sha256=manifest["lc1"], original_lc2_sha256=manifest["lc2"],
                retest_receipt_sha256=receipt_hash, retest_array_sha256=artifact_hash,
                overlap=overlap,block_inventory=blocks,accounted_seconds=totals,
                canonical_lc4_entry_blocked=canonical_lc4_blocked,
                eligible_for_lc4_grid_under_supplement=result["passed"],lc4_executed=False,
                p66_long_chains_paused=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.live,json.loads(args.replay.read_text())),indent=2,sort_keys=True,allow_nan=False))
