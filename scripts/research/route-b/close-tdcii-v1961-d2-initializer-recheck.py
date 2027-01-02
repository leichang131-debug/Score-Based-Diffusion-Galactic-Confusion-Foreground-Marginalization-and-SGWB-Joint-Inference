"""Close engineering, full development and sizing separately from stream authorization."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import runpy
import subprocess
import sys

from tdcii_v194_d2_r2_common import digest, read_json, require

SCRIPTS = Path("scripts/research/route-b")
RUNNER = SCRIPTS / "run-tdcii-v1961-d2-initializer-recheck.py"
NULL = SCRIPTS / "audit-tdcii-v1961-d2-initializer-null.py"
SIZING = SCRIPTS / "audit-tdcii-v1961-d2-initializer-sizing.py"
CONFIG = Path("configs/research/route-b/v1961-d2-initializer-recheck/protocol.json")
DEFAULT = Path("results/research/route-b/v1961-d2-initializer-recheck")
R8 = Path("results/research/route-b/v1961-d2-round8/d2/decision.json")


def raw_records(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def audit(args):
    runner = runpy.run_path(str(RUNNER))
    plan = runner["lock_plan"](args.protocol)
    old = read_json(R8)
    require("reinit" in old["shadow_eligible"] and old["shadow_safe"]
            and old["engineering_passed"], "Inherited unchanged mixed one-step gate missing")
    root = args.evidence
    hashes = {name: digest(root / name) for name in (
        "engineering.json", "opened-null-replay.json", "gram.json",
        "development.json.gz", "execution-lock.json", "null-audit.json", "sizing.json")}
    engineering = read_json(root / "engineering.json")
    gram = read_json(root / "gram.json")
    null = read_json(root / "null-audit.json")
    sizing = read_json(root / "sizing.json")
    proto = digest(args.protocol)
    require(engineering["passed"] and gram["passed"] and
            engineering["protocol_sha256"] == null["protocol_sha256"] == sizing["protocol_sha256"] == proto
            and engineering["runner_sha256"] == null["runner_sha256"] == digest(RUNNER)
            and engineering["gram_sha256"] == hashes["gram.json"]
            and engineering["opened_null_sha256"] == hashes["opened-null-replay.json"]
            and null["auditor_sha256"] == digest(NULL) and sizing["sizing_verifier_sha256"] == digest(SIZING)
            and sizing["engineering_sha256"] == hashes["engineering.json"]
            and null["development_sha256"] == sizing["development_sha256"] == hashes["development.json.gz"]
            and null["execution_lock_sha256"] == sizing["lock_sha256"] == hashes["execution-lock.json"],
            "Unbound component receipts")
    require(len(engineering["sparse_controls"]) == 12 and len(engineering["restart"]) == 5 and
            len(engineering["rejected"]) == 45 and set(engineering["gain_norms"]) == {"0.65", "0.85"}
            and len(engineering["refusal"]) == 4 and engineering["tiny_nonzero_fell_back"],
            "Incomplete engineering")
    raw = raw_records(root / "development.json.gz")
    require(raw["restrictions"] == sizing["restrictions"] == plan["restrictions"] and
            not null["confirmation_opened"] and not sizing["synthetic_confirmation_opened"] and
            not sizing["decision"]["may_open_confirmation_stream"], "Unexpected confirmation state")
    arms = runner["ARMS"]
    targets = runner["TARGETS"]
    roster = Counter()
    restart_keys = {r["key"] for r in engineering["restart"].values()}
    restart_panels = {r["fingerprint"] for r in engineering["restart"].values()}
    special_replays = {}
    for family, rows in raw["families"].items():
        for row in rows:
            require(row["episode_seed"] not in restart_keys and
                    row["paired_input_sha256"] not in restart_panels,
                    "Engineering and development reused a key or input")
            for arm in arms:
                record = row["arms"][arm]
                info = record["initialization"] or {}
                action = info.get("recheck_policy")
                if family == "exact_zero":
                    require(action == "shared_exact_zero" and info["common_null_delta_floor"] == .015 and
                            info["shared_floor_axes"] == (240 if arm == "reinit" else 256),
                            "Incomplete shared full-null initialization")
                    roster[arm, action] += 1
                elif arm == "reinit" and family == "sparse_weak" and row["cell"] in targets:
                    require(action == "dominant_pair" and info["mass_gain"] == targets[row["cell"]]
                            and info["minimum_dominance_margin"] > 0
                            and len(info["selected_output_coordinates"]) == 8,
                            "Changed gain or selected support")
                    roster[row["cell"], str(info["mass_gain"])] += 1
                else:
                    require(action in (None, "inherited"), "Unexpected initializer outside admitted regime")
    for arm in arms:
        require(roster[arm, "shared_exact_zero"] == 48, "Wrong null denominator")
    require(roster["1.57079632679|3e-06|0", "0.65"] == 16 and
            roster["0.49|3e-06|0", "0.85"] == 48, "Wrong sparse target denominator")

    if args.replay:
        r8, ops, _, _ = runner["load_operations"](plan)
        groups = runner["get_panels"](ops, r8, raw, "sparse_weak")
        selected = {r["episode_id"] for cell in targets
                    for r in (next(v for v in raw["families"]["sparse_weak"] if v["cell"] == cell),
                              next(v for v in reversed(raw["families"]["sparse_weak"]) if v["cell"] == cell))}
        for row, panel, cal in groups:
            if row["episode_id"] not in selected:
                continue
            for arm in arms:
                reproduced = r8["train"](ops, panel, arm, cal, {})
                require(reproduced == row["arms"][arm], "Focal optimization replay mismatch")
                special_replays[f"{row['episode_id']}/{arm}"] = reproduced["terminal_sha256"]
        require(len(special_replays) == 12, "Incomplete focal trajectory replay")
        rerun = subprocess.check_output([sys.executable, "-B", str(SIZING), "--protocol", str(args.protocol),
                                        "--development", str(root / "development.json.gz"),
                                        "--runner", str(RUNNER)])
        require(rerun == (root / "sizing.json").read_bytes(), "Independent sizing replay changed")

    proposed = sizing["decision"]["recommended_size"]
    null_gate = null["registered_development_null_gates"]
    require(null_gate["count"] == 48 and len(null["new_bitwise_replays"]) == 48
            and len(null["public_archive_original_gates"]["failing_episodes"]) == 5,
            "Null audit lost failures or readouts")
    n_uniform = sum(len(m["uniform_absolute_diagnostics"]) for m in null_gate["endpoints"].values())
    ready = bool(proposed and null_gate["passed"] and n_uniform == 0
                 and sizing["performance"]["development_passed"])
    return dict(
        schema="tdcii-v1961-d2-initializer-recheck-closeout-v1", protocol_sha256=proto,
        developer_evidence=hashes, engineering_passed=True, prior_mixed_shadow_gate_inherited=True,
        initialization_counts={":".join(k): v for k, v in roster.items()},
        focal_bitwise_replays=special_replays, full_null_passed=null_gate["passed"],
        full_null_uniform_absolute_failures=n_uniform,
        all_development_gates_passed=sizing["performance"]["development_passed"],
        confirmation_size_signed=ready,
        signed_design=proposed if ready else None,
        eligible_to_register_separate_confirmation=ready, synthetic_confirmation_opened=False,
        d3_gate_closed=True, new_physical_observations=0, restrictions=plan["restrictions"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=CONFIG)
    parser.add_argument("--evidence", type=Path, default=DEFAULT)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    print(json.dumps(audit(args), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
