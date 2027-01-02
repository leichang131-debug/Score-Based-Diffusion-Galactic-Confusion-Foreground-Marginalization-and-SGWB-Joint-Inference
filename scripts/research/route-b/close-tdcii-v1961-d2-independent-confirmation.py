"""Bind the terminal independent confirmation to the four D3 requirements."""

import argparse
import gzip
import json
from pathlib import Path
import runpy
import subprocess
import sys

from tdcii_v194_d2_r2_common import digest, read_json, require

SCRIPTS = Path("scripts/research/route-b")
RESULTS = Path("results/research/route-b")
RUNNER = SCRIPTS / "run-tdcii-v1961-d2-independent-confirmation.py"
AUDIT = SCRIPTS / "audit-tdcii-v1961-d2-independent-confirmation.py"
PLAN = Path("configs/research/route-b/v1961-d2-independent-confirmation/protocol.json")
OUT = RESULTS / "v1961-d2-independent-confirmation"
INITIALIZER = SCRIPTS / "run-tdcii-v1961-d2-initializer-recheck.py"
HANDOFF = RESULTS / "v195-step065a-a800-handoff/final/numerical-handoff.json"
D3 = RESULTS / "v1961-jan04-07/d3"

OLDER = {
    "v194-step065a-d2-round2/weak-development.json": ("families", "episode_seed", "paired_input_sha256"),
    "v194-step065a-d2-round4/original.json": ("families", "episode_seed", "matched_input_sha256"),
    "v194-step065a-d2-round4/anisotropic.json": ("families", "episode_seed", "matched_input_sha256"),
    "v196-first-parallel/d2-round5/engineering.json": ("single", "engineering_seed", "engineering_panel_sha256"),
    "v1961-first-parallel/d2/engineering.json": ("single", "engineering_seed", "panel"),
    "v1961-first-parallel/d2/shadow.json.gz": ("rows", "seed", "panel"),
    "v1961-d2-round7/d2/engineering.json": ("panels", "key", "panel"),
    "v1961-d2-round7/d2/shadow.json.gz": ("rows", "seed", "panel"),
}


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as file:
        return json.load(file)


def supplemental_isolation(plan, raw):
    old_keys, old_fingerprints, hashes = set(), set(), {}
    for path, (shape, key, fingerprint) in OLDER.items():
        path = RESULTS / path
        ref = subprocess.check_output(["git", "rev-parse", f"{plan['base_git']}:{path.as_posix()}"],
                                      text=True).strip()
        actual = subprocess.check_output(["git", "hash-object", str(path)], text=True).strip()
        require(ref == actual, f"Changed older opened archive: {path}")
        v = read(path)
        if shape == "families":
            rows = [row for group in v["families"].values() for row in group]
        elif shape == "single":
            rows = [v]
        elif shape == "panels":
            rows = list(v["panels"].values())
        else:
            rows = v
        old_keys.update(row[key] for row in rows)
        old_fingerprints.update(row[fingerprint] for row in rows)
        hashes[str(path)] = digest(path)
    new_rows = [row for group in raw["families"].values() for row in group]
    new_keys = {row["episode_seed"] for row in new_rows}
    new_fingerprints = {row["paired_input_sha256"] for row in new_rows}
    require(len(new_keys) == len(new_fingerprints) == plan["roster"]["episodes"], "Incomplete unique confirmation")
    require(not old_keys & new_keys and not old_fingerprints & new_fingerprints,
            "Collision with additional earlier open archive")
    return dict(duplicate_keys=0, duplicate_inputs=0, keys_checked=len(old_keys),
                fingerprints_checked=len(old_fingerprints), historical_inputs=hashes)


def exact_trajectory_replays(plan, raw):
    runner = runpy.run_path(str(RUNNER))
    original = runpy.run_path(str(INITIALIZER))
    parent = original["lock_plan"](Path(plan["parent_protocol"]))
    r8, ops, _, _ = original["load_operations"](parent)
    cells = {(family, name): cell for family, _, name, cell in runner["registered_cells"](ops.cfg["training"])}
    focus = {
        "exact_zero": ("0.2|0|0",), "sparse_weak": ("1.57079632679|3e-06|0", "0.49|3e-06|0"),
        "mixed_weak": ("1.57079632679|3e-06|0.16",), "strong": ("0.2|0|0.16",),
    }
    result = {}
    for family, names in focus.items():
        for name in names:
            block = [row for row in raw["families"][family] if row["cell"] == name]
            for row in (block[0], block[-1]):
                panel, cal = ops.prepare(r8["R5"]["make_panel"](
                    ops.src, ops.cfg, cells[family, name], row["episode_seed"]))
                require(panel.fingerprint == row["paired_input_sha256"], "Repeat used different observations")
                for arm in plan["arms"]:
                    trial = r8["train"](ops, panel, arm, cal, {})
                    require(trial == row["arms"][arm], "Independent terminal trajectory replay differs")
                    result[f"{row['episode_id']}/{arm}"] = trial["terminal_sha256"]
    require(len(result) == 30, "Wrong deterministic replay denominator")
    return result


def d3_state(confirmed):
    handoff = read_json(HANDOFF)
    axis = read_json(D3 / "numerical-review.json")
    isolation = read_json(D3 / "isolation-preflight.json")
    require(handoff["numerical_handoff_issued"] and not handoff["held"]["original_sha256_gate_passed"],
            "06.5a.3/.4 signed historical boundary changed")
    require(not axis["D3_admitted"] and not isolation["certified_isolation"] and
            all(r["assigned_center_count"] == 0 for r in isolation["formal_intake"]),
            "Physical preflight was replaced")
    verdicts = {
        "full_065a_3_4_numerical_handoff": True,
        "independent_synthetic_confirmation_same_candidate_optimizer": confirmed,
        "actual_physical_set_per_center_256_axis_same_white_joint_receipts": False,
        "formal_fit_selection_and_independent_retest_isolation": False,
    }
    return dict(gates=verdicts, satisfied=sum(verdicts.values()), required=len(verdicts),
                admitted=all(verdicts.values()),
                open_development_a_charts_with_axis_preflight=axis["opened_A_preflight_coverage"],
                open_development_a_centers_with_isolation_preflight=isolation["opened_A_fingerprints"]["center"],
                formal_roles=isolation["formal_intake"], physical_fit_started=False)


def close(args):
    code = runpy.run_path(str(RUNNER))
    plan = code["require_plan"](args.protocol)
    evi = args.evidence
    names = ("registry.json", "execution-lock.json", "confirmation.json.gz", "audit.json")
    files = {n: digest(evi/n) for n in names}
    raw = read(evi/"confirmation.json.gz")
    audit = read_json(evi/"audit.json")
    # A failed complete confirmation is still archived, with no adaptive rerun.
    confirmed = audit["confirmed"]
    require(type(confirmed) is bool and audit["synthetic_confirmation_opened"] and
            audit["restrictions"] == raw["restrictions"] == plan["restrictions"] and
            audit["protocol_sha256"] == raw["protocol_sha256"] == digest(args.protocol) and
            audit["confirmation_sha256"] == files["confirmation.json.gz"] and
            audit["registry_sha256"] == raw["registry_sha256"] == files["registry.json"] and
            audit["execution_lock_sha256"] == raw["lock_sha256"] == files["execution-lock.json"] and
            audit["runner_sha256"] == raw["runner_sha256"] == digest(RUNNER) and
            audit["auditor_sha256"] == digest(AUDIT), "Independent confirmation receipt has inconsistent identity")
    supplementary = supplemental_isolation(plan, raw)
    replay = exact_trajectory_replays(plan, raw) if args.replay else {}
    return dict(schema="tdcii-v1961-d2-independent-confirmation-closeout-v1",
                protocol_sha256=digest(args.protocol), executor_sha256=digest(RUNNER),
                independent_auditor_sha256=digest(AUDIT), closeout_sha256=digest(__file__),
                files_sha256=files, new_synthetic_units=raw["episode_counts"],
                optimizer_updates=raw["updates"], cpu_seconds=raw["cpu_seconds"],
                wall_seconds=raw["wall_seconds"], synthetic_confirmation_opened=True,
                confirmed=confirmed, confirmation_completed_once=True,
                no_size_change=True, no_candidate_change=True, new_physical_observations=0,
                supplemental_open_archive_isolation=supplementary,
                exact_additional_trajectory_replays=replay, new_units_from_replay=0,
                d3=d3_state(confirmed), restrictions=plan["restrictions"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PLAN)
    parser.add_argument("--evidence", type=Path, default=OUT)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    print(json.dumps(close(args), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
