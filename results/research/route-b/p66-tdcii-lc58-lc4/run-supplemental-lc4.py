#!/usr/bin/env python3
"""Admit and execute the registered LC4 grids using verified supplemental LC3 evidence."""
import argparse
import fcntl
import json
from pathlib import Path
import runpy



SOURCE = Path("scripts/research/route-b")
BASE = Path("results/research/route-b")
OLD = BASE / "p66-tdcii-lc58-lc3"
RETEST = BASE / "p66-tdcii-lc58-lc3-precision"
RUNS = Path("runs/research/route-b")
ORIGINAL_LIVE = RUNS / "tdcii-lc58-confirmation"
RETEST_LIVE = RUNS / "tdcii-lc58-lc3-precision"
OUT = RUNS / "tdcii-lc58-lc4-supplemental"
PINNED = {
    OLD / "lc3/receipt.json": "1292f8cc79fb17ec6259a6447c51825d3c6558a9da5b6d33bdd8902bee0535c7",
    RETEST / "plan.json": "9782ca2aac2a6b74c7dde0b467b66c842ce00ab3cc259630557c7531bb146e45",
    RETEST / "retest/receipt.json": "8e445cae77cb0e979dcf9b37dcf34d1b5f2401ec1857943b05112100c7e14224",
    RETEST / "acceptance.json": "3c09faefa2b466020d5bc352d11759c309a9a117b77bbb254a82019b5f6f7385",
    RETEST / "custody.json": "bcd5954750ae59dc43b8080df905747e2ab5a45aa4ffeef10881a9b8454839c9",
}
API = runpy.run_path(str(SOURCE / "run-tdcii-p66-lc58-confirm.py"))
check, read, digest, write = (API[k] for k in ("check", "read", "digest", "write"))


def validate():
    for path, sha256 in PINNED.items():
        check(digest(path) == sha256, f"Changed supplemental prerequisite {path}")
    plan = read(API["PREP"] / "confirmation-plan.json")
    original = read(ORIGINAL_LIVE / "run.json")
    original_hash = digest(ORIGINAL_LIVE / "run.json")
    check(original == API["expected_run"]("formal", plan), "Changed original formal target")
    bindings, probes, _, _ = API["stage_bindings"](ORIGINAL_LIVE, "generate", original, original_hash)

    receipt = OLD / "lc3/receipt.json"
    original_result = read(receipt)["result"]
    check(digest(ORIGINAL_LIVE / "lc3/receipt.json") == digest(receipt), "Original LC3 receipt differs")
    audit = runpy.run_path(str(OLD / "verify-statistics.py"))["verify"](
        API["PREP"] / "confirmation-plan.json", ORIGINAL_LIVE / "lc3/lc3-scores.npz", receipt)
    check(not audit["lc3_passed"] and audit["status_counts"]["passed_equivalent"] == 46
          and audit["status_counts"]["insufficient_evidence"] == 2
          and all(row["center"] == 3 and row["law"] == "G" and row["direction"] == "acc_ast"
                  and row["nonpassing_reasons"] == ["buffered_halfwidth"] for row in audit["nonpassing_tests"]),
          "Original 46 passes and exactly two precision-only misses required")
    retest_receipt = RETEST_LIVE / "retest/receipt.json"
    replay = runpy.run_path(str(RETEST / "verify-statistics.py"))["verify"](
        RETEST / "plan.json", RETEST_LIVE / "retest/retest-scores.npz", retest_receipt,
        OLD / "lc3/lc3-scores.npz")
    check(json.loads(json.dumps(replay)) == read(RETEST / "acceptance.json") and replay["retest_passed"]
          and replay["status_counts"]["passed_equivalent"] == 2, "Both independent confirmations are required")
    custody = runpy.run_path(str(RETEST / "verify-custody.py"))["verify"](RETEST_LIVE, replay)
    # Match the published identities and gate. Detailed runtimes do not enter the decision.
    previous = read(RETEST / "custody.json")
    for key in ("original_lc3_receipt_sha256", "original_lc1_sha256", "original_lc2_sha256",
                "retest_receipt_sha256", "retest_array_sha256", "overlap", "new_observations",
                "canonical_lc4_entry_blocked", "eligible_for_lc4_grid_under_supplement"):
        check(custody[key] == previous[key], f"Changed supplemental custody outcome {key}")
    check(custody["verified"] and custody["canonical_lc4_entry_blocked"]
          and custody["eligible_for_lc4_grid_under_supplement"]
          and not custody["original_lc3_passed"] and not custody["original_observations_added"]
          and custody["p66_long_chains_paused"], "Supplemental grid-only authorization")
    check(digest(retest_receipt) == digest(RETEST / "retest/receipt.json"), "Retest stage identity")
    check(digest(ORIGINAL_LIVE / "lc3/receipt.json") == custody["original_lc3_receipt_sha256"],
          "Retest must refer to this original LC3 receipt")
    registered = read(API["PREP"] / "confirmation-probes.json")["observation_keys"]
    probe_ids = []
    observations = {}
    for spec, values in probes:
        center, law, replicate = spec["center"], spec["law"], int(values["replicate"][0])
        observation_hash = str(values["observation_hash"][0])
        name = API["chunk_path"](Path("."), spec).name
        observations[center, law] = values["y"]
        probe_ids.append(dict(center=center, law=law, replicate=replicate,
                              observation_hash=observation_hash,
                              probe_receipt_sha256=bindings["probe_receipts"][name]))
    key = lambda row: (row["center"], row["law"], row["replicate"])
    check(len(probe_ids) == len(observations) == 8
          and {key(row) for row in probe_ids} == {key(row) for row in registered}, "Exact eight frozen probes")
    physical_weights = original["weights"]["physical"]
    admission = dict(
        admitted=True, scope="registered fixed-observation one- and two-dimensional LC4 grids only",
        original_lc3_passed=False, original_lc3_status_counts=original_result["status_counts"],
        independent_retest_passed=True, independent_retest_tests=2, independent_retest_rows=replay["n"],
        original_observations_added=0, canonical_lc4_entry_blocked=True,
        p66_long_chains_paused=True, lc59_sampling_authorized=False,
        run_sha256=original_hash, original_plan_sha256=original["plan_sha256"],
        original_lc3=digest(receipt), lc3_retest=digest(retest_receipt),
        lc1=bindings["lc1"], lc2=bindings["lc2"], probe_receipts=bindings["probe_receipts"],
        probe_observations=probe_ids, frozen_probe_registry_sha256=digest(API["PREP"] / "confirmation-probes.json"),
        physical_ema_sha256={seed:digest(Path(path)) for seed,path in physical_weights.items()},
        executor_sha256=digest(Path(__file__)),
        immutable_inputs={str(path):sha for path,sha in PINNED.items()})
    return plan, original, observations, admission


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("admit", "lc4"))
    command = parser.parse_args().command
    plan, original, observations, admission = validate()
    API["resource_preflight"](OUT.resolve(), plan)
    if not OUT.exists():
        check(command == "admit", "Missing supplemental admission receipt")
        with API["transaction"](OUT) as temp:
            write(temp / "admission.json", admission)
    with (OUT / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        admission_path = OUT / "admission.json"
        check(read(admission_path) == admission, "Supplemental admission identity mismatch")
        if command == "admit":
            print("LC4 supplemental admission passed for eight registered observations")
            return
        bindings = {key:admission[key] for key in
                    ("run_sha256", "lc1", "lc2", "original_lc3", "lc3_retest", "probe_receipts")}
        bindings["admission_sha256"] = digest(admission_path)
        if not (OUT / "lc4").exists():
            P = runpy.run_path(str(SOURCE / "run-tdcii-p66-lc58-prep.py"))
            s = P["setup"]()
            stage = runpy.run_path(str(SOURCE / "lc58_confirmation_stages.py"))["lc4"]
            API["scientific"](OUT, "lc4", bindings, P, s, plan,
                              lambda tmp:stage(tmp, s, observations, rehearsal=False))
        API["read_stage"](OUT, "lc4", bindings, original)
        check(not (ORIGINAL_LIVE / "lc4").exists(), "Canonical LC3 decision must remain untouched")


if __name__ == "__main__":
    main()
