#!/usr/bin/env python3
"""Rehearse LC5.8 resume and rejection with a completed development run."""

import argparse
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
from time import monotonic

import numpy as np


def audit(root, out):
    driver = Path(__file__).with_name("run-tdcii-p66-lc58-confirm.py").resolve()
    api = runpy.run_path(str(driver))
    read, digest = api["read"], api["digest"]
    check, load = api["check"], api["load_npz"]
    run = read(root / "run.json")
    check(run["mode"] == "rehearsal" and not run["formal_confirmation_opened"], "development receipts only")
    check(run["namespaces"] == api["DEVELOPMENT"], "development lanes only")
    start = monotonic()
    tests = {}

    def invoke(command, target, cwd=Path.cwd(), mode="rehearsal", additional=()):
        return subprocess.run([sys.executable, "-B", str(driver), command, "--mode", mode,
                               "--out", str(target), *additional], cwd=cwd, text=True,
                              capture_output=True, timeout=300, check=False)

    def refusal(test, expected, result, target=None):
        check(result.returncode != 0 and expected in result.stderr, f"{test}: {result.stderr}")
        if target:
            check(not target.exists(), f"{test}: refused command created output")
        tests[test] = dict(returncode=result.returncode,
                           diagnostic=result.stderr.strip().rsplit("\n", 1)[-1])

    done = invoke("verify", root)
    check(done.returncode == 0, done.stderr)
    verified = json.loads(done.stdout)

    with tempfile.TemporaryDirectory(prefix="lc58-audit-") as temp:
        scratch = Path(temp)
        missing = scratch / "missing"
        refusal("unregistered_run", "missing run registration", invoke("probe", missing), missing)
        refusal("wrong_plan", "plan SHA-256 mismatch",
                invoke("init", missing, additional=("--plan-sha256", "invalid")), missing)
        refusal("formal_path_required", "formal run requires registered output path",
                invoke("init", missing, mode="formal"), missing)
        refusal("formal_plan_required", "formal plan SHA-256 required",
                invoke("init", api["FORMAL_ROOT"], mode="formal"))
        refusal("sealed_path_unavailable_to_rehearsal", "formal output unavailable",
                invoke("verify", api["FORMAL_ROOT"] / "missing"))
        frozen_fixture = scratch / "frozen"
        frozen_fixture.mkdir()
        plan_path = next(p for p in api["PINNED"] if p.name == "confirmation-plan.json")
        refusal("missing_frozen_plan", "missing or redirected file",
                invoke("init", missing, cwd=frozen_fixture), missing)
        local_plan = frozen_fixture / plan_path.relative_to(Path.cwd())
        local_plan.parent.mkdir(parents=True)
        local_plan.write_text("{}\n")
        refusal("altered_frozen_plan", "frozen input checksum mismatch",
                invoke("init", missing, cwd=frozen_fixture), missing)

        case = scratch / "input"
        check(invoke("init", case).returncode == 0, "scratch initialization")
        refusal("missing_required_probe", "missing chunk", invoke("lc1", case), case / "lc1")
        shutil.copytree(root / "probes", case / "probes")
        shutil.copytree(root / "probes-committed", case / "probes-committed")
        refusal("out_of_order_lc2", "missing prerequisite lc1", invoke("lc2", case), case / "lc2")
        refusal("out_of_order_lc3_generation", "missing prerequisite lc1",
                invoke("generate", case), case / "chunks")
        p = case / "probes"
        last = sorted(x for x in p.iterdir() if x.is_dir())[-1]
        mark = case / "probes-committed" / last.name
        expected = digest(mark / "receipt.json")
        shutil.rmtree(mark)
        recovered = invoke("probe", case, additional=("--max-chunks", "1"))
        check(recovered.returncode == 0 and digest(mark / "receipt.json") == expected,
              f"resume after payload publish {recovered.stderr}")
        tests["resume_between_payload_and_marker"] = {"passed": True, "marker_sha256": expected}

        data = last / "data.npz"
        saved = data.read_bytes()
        data.write_bytes(saved[:-1] + bytes([saved[-1] ^ 1]))
        refusal("payload_bit_flip", "chunk checksum mismatch", invoke("probe", case))
        data.write_bytes(saved)
        destination = last.with_name("99-G-00000-00001")
        shutil.copytree(last, destination)
        refusal("extra_unregistered_block", "unexpected chunk", invoke("probe", case))
        shutil.rmtree(destination)
        metadata = last / "receipt.json"
        saved_receipt = metadata.read_bytes()
        altered = read(metadata)
        altered["spec"]["stop"] += 1
        metadata.write_text(json.dumps(altered))
        refusal("altered_replica_range", "chunk identity mismatch", invoke("probe", case))
        metadata.write_bytes(saved_receipt)
        trash = scratch / "removed"
        last.rename(trash)
        refusal("lost_committed_block", "missing committed chunk", invoke("probe", case))
        trash.rename(last)

        shutil.copytree(root / "stage-committed", case / "stage-committed",
                        ignore=shutil.ignore_patterns("lc3", "lc4"))
        for stage in ("lc1", "lc2"):
            shutil.copytree(root / stage, case / stage)
        refusal("missing_lc3_input_chunks", "missing chunk", invoke("lc3", case), case / "scores")
        for subdir in ("chunks", "chunks-committed"):
            shutil.copytree(root / subdir, case / subdir)
        refusal("out_of_order_lc4", "missing chunk", invoke("lc4", case), case / "lc4")
        artifact = next((case / "lc2").glob("*.npz"))
        saved_artifact = artifact.read_bytes()
        artifact.write_bytes(saved_artifact[:-7])
        refusal("altered_upstream_stage_artifact", "lc2 artifact checksum mismatch",
                invoke("lc3", case), case / "scores")
        artifact.write_bytes(saved_artifact)
        decision = case / "lc2/receipt.json"
        saved_decision = decision.read_bytes()
        tampered = read(decision)
        tampered["result"]["passed"] = not tampered["result"]["passed"]
        decision.write_text(json.dumps(tampered))
        refusal("altered_stage_decision", "lc2 receipt checksum mismatch", invoke("lc3", case), case / "scores")
        decision.write_bytes(saved_decision)
        manifest = case / "run.json"
        old = manifest.read_bytes()
        changed = read(manifest)
        changed["lambda_value"] = .75
        manifest.write_text(json.dumps(changed))
        refusal("altered_target_manifest", "run manifest or executor identity mismatch",
                invoke("lc3", case), case / "scores")
        manifest.write_bytes(old)

        replay = invoke("lc3", case)
        check(replay.returncode == 0, replay.stderr)
        replay_result = read(case / "lc3" / "receipt.json")["result"]
        original_result = read(root / "lc3" / "receipt.json")["result"]
        check(replay_result["execution_passed"] and original_result["execution_passed"],
              "LC3 required numerical rehearsal")
        check(replay_result["status_counts"] == original_result["status_counts"],
              "LC3 replay classifications")
        compared = {}
        for spec in api["specs"](run):
            rel = api["chunk_path"](Path("scores"), spec) / "data.npz"
            a, b = load(root / rel), load(case / rel)
            for key in ("replicate", "observation_hash"):
                np.testing.assert_array_equal(a[key], b[key])
            compared[str(rel)] = dict(
                resumed_sha256=digest(root / rel), uninterrupted_sha256=digest(case / rel),
                max_analytic_difference=float(np.max(np.abs(a["analytic"] - b["analytic"]))),
                max_fd_difference=float(np.max(np.abs(a["finite"] - b["finite"]))))
            np.testing.assert_allclose(a["analytic"], b["analytic"], rtol=0, atol=1e-10)
            np.testing.assert_allclose(a["finite"], b["finite"], rtol=0, atol=1e-10)
        tests["resume_vs_uninterrupted_scores"] = {"passed": True, "blocks": compared,
                                                   "same_input_bytes": True, "tolerance_nat_per_u": 1e-10}

    result = dict(verified=True, failed_closed=all(record.get("returncode", 1) != 0 for record in tests.values()),
                  mode="rehearsal", formal_confirmation_opened=False, p66_long_chains_paused=True,
                  tests=tests, rehearsal_stage_checksums=verified, wall_seconds=monotonic()-start)
    api["write"](out, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    audit(args.run.resolve(), args.out.resolve())
