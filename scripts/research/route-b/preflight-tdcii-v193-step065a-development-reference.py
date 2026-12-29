#!/usr/bin/env python3
"""Authenticate the registered development-A workload without evaluating any center."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

BASE = Path("results/research/route-b/v193-step065a")
ARCHIVE = BASE / "development-a"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def checkpoint(path, plan_sha, bank_sha, ref):
    """Check receipt and linked artifact before treating a replay unit as complete."""
    record = read(path)
    artifact = path.parent / f"{ref['id']}.npz"
    check(record["schema"] == "tdcii-v193-step065a-development-a-reference-checkpoint-v1"
          and record["protocol_sha256"] == plan_sha and record["bank_manifest_sha256"] == bank_sha
          and record["center"] == ref["id"] and record["theta_sha256"] == ref["theta_sha256"]
          and record["stream"] == "development_a" and record["raw_pair_sha256"] == ref["raw_pair_sha256"]
          and record["archived_receipt_sha256"] == ref["archived_receipt_sha256"]
          and artifact.is_file() and not artifact.is_symlink()
          and digest(artifact) == record["artifact_sha256"],
          "Checkpoint scope or artifact custody differs from the enrolled center")
    return record


def checkpoint_fixture(plan_sha, bank_sha, job):
    with TemporaryDirectory(prefix="065a-reference-preflight-") as scratch:
        root = Path(scratch)
        receipt = root / "test.json"
        output = root / f"{job['id']}.npz"
        output.write_bytes(b"synthetic preflight fixture")
        reference = {
            "schema": "tdcii-v193-step065a-development-a-reference-checkpoint-v1",
            "center": job["id"], "protocol_sha256": plan_sha, "bank_manifest_sha256": bank_sha,
            "theta_sha256": job["theta_sha256"], "stream": "development_a",
            "raw_pair_sha256": job["raw_pair_sha256"], "archived_receipt_sha256": job["archived_receipt_sha256"],
            "artifact_sha256": digest(output)
        }
        receipt.write_text(json.dumps(reference))
        check(checkpoint(receipt, plan_sha, bank_sha, job) == reference, "Valid checkpoint rejected")
        rejected = []
        for key, value in (("bank_manifest_sha256", "f"*64), ("protocol_sha256", "e"*64),
                           ("center", "a-052"), ("stream", "sealed"), ("raw_pair_sha256", "d"*64)):
            receipt.write_text(json.dumps({**reference, key: value}))
            try:
                checkpoint(receipt, plan_sha, bank_sha, job)
            except ValueError:
                rejected.append(key)
        receipt.write_text(json.dumps(reference))
        output.write_bytes(b"changed fixture")
        try:
            checkpoint(receipt, plan_sha, bank_sha, job)
        except ValueError:
            rejected.append("modified_file")
        output.unlink()
        try:
            checkpoint(receipt, plan_sha, bank_sha, job)
        except ValueError:
            rejected.append("missing_file")
        check(len(rejected) == 7, "Bad checkpointer accepted its fixture")
    return {"passed": True, "valid_fixture_restored_exactly": True, "rejected": rejected,
            "fixture_only": True, "production_replay_resume_verified": False}


def preflight(protocol):
    plan = read(protocol)
    registry_path = BASE / "development-a-registry.json"
    registry_sha = digest(registry_path)
    plan_sha = digest(protocol)
    r = read(registry_path)
    check(plan["schema"] == "tdcii-v193-step065a-development-reference-v1"
          and plan["pinned_predecessors"][str(registry_path)] == registry_sha
          and not plan["formal_52_started"] and not plan["registry_52"]["launch_this_round"]
          and r["stream"] == "development_a" and r["registered_centers"] == 52
          and r["draws_per_center"] == 16 and len(r["centers"]) == 52
          and r["legacy_sampling"] == plan["legacy_sampling"]
          and plan["sealed_streams"] == ["development_b", "confirmation_a", "confirmation_b"],
          "Only the frozen development-A inventory is allowed")
    jobs = []
    for i, row in enumerate(r["centers"]):
        center = f"a-{i:03d}"
        receipt = ARCHIVE / f"center-{i:03d}.json"
        old = read(receipt)
        witness = ARCHIVE / f"center-{i:03d}.npz"
        proof = old["custody"]
        check(row["ordinal"] == i and row["id"] == center and old["center"] == row
              and old["witness_file"] == witness.name and digest(witness) == old["witness_sha256"]
              and proof["registry_sha256"] == registry_sha and proof["stream"] == "development_a"
              and proof["stream_root"] == r["stream_root"] and not proof["held_out_physical_confirmation_opened"]
              and proof["legacy_sampling"] == plan["legacy_sampling"], "Wrong development-A witness")
        draws = old["draw_blocks"]
        check([(x["draw_index_first"], x["draw_index_stop"]) for x in draws] == [(0, 8), (8, 16)]
              and all(x["ordinal"] == i and x["source_count"] == 218547 for x in draws),
              "Development-A draw registration differs")
        jobs.append({"id": center, "ordinal": i, "layer": row["layer"], "theta_sha256": row["theta_sha256"],
                     "raw_pair_sha256": old["raw_GP_sha256"], "archived_receipt_sha256": digest(receipt),
                     "archived_witness_sha256": old["witness_sha256"], "draw_blocks": len(draws)})
    layers = Counter(row["layer"] for row in jobs)
    check(len(layers) == 13 and set(layers.values()) == {4}, "Wrong development-A denominator per stratum")
    return {"schema": "tdcii-v193-step065a-development-a-reference-inventory-v1", "protocol_sha256": plan_sha,
            "implementation_sha256": digest(Path(__file__)), "bank_manifest_sha256": plan["bank_manifest_sha256"],
            "registry_sha256": registry_sha, "stage_scope": "development_a_fixed_y",
            "registered_support": {"centers": 52, "pairs": 832, "layers": dict(sorted(layers.items()))},
            "eligible_unit_inventory_verified": True,
            "fixture": checkpoint_fixture(plan_sha, plan["bank_manifest_sha256"], jobs[0]),
            "started_centers": 0, "new_random_draws": 0, "jobs": jobs,
            **{key: plan[key] for key in ("formal_52_started", "held_out_physical_confirmation_opened",
                                         "sealed_streams", "legacy_sampling", "original_sha256_gate_passed")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = preflight(args.protocol)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
