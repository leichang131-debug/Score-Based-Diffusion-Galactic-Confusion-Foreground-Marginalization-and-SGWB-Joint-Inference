#!/usr/bin/env python3
"""Resume the approved Item 05 G chains from their verified first budget."""
import argparse
import fcntl
from importlib import import_module
import platform
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from tdcii_budget_data import archive, read, require, sha
from tdcii_item05_sampler import sample
from tdcii_item05_target import Target
from tdcii_risk_physical import atomic_json

CONFIG = Path("configs/research/route-b/tdcii-v191-step05-formal-retry-extension.json")
OUT = Path("results/research/route-b/v191-step05-formal-retry-extension")
PARENT = OUT.with_name("v191-step05-formal-retry")
production = import_module("run-tdcii-item05-formal-retry")
audit = import_module("verify-tdcii-item05-formal")


def register():
    cfg, previous_rev = production.register()
    plan = read(CONFIG)
    rev = production.qualification.committed(CONFIG)
    require(subprocess.run(["git", "merge-base", "--is-ancestor", rev, "refs/remotes/origin/main"],
                           check=False).returncode == 0, "Publish the extension before resuming")
    for path, expected in plan["pinned_sha256"].items():
        require(sha(path) == expected, f"Pinned input changed: {path}")
    parent = read(PARENT/"independent-verification.json")
    decision = read(PARENT/"decision.json")
    require(plan["law"] == "G" and plan["first_budget_commit"] == previous_rev
            and plan["first_budget_protocol_sha256"] == sha(production.CONFIG)
            and parent["protocol_commit"] == previous_rev
            and parent["protocol_sha256"] == sha(production.CONFIG)
            and decision["independent_receipt_sha256"] == sha(PARENT/"independent-verification.json")
            and parent["independent_replay_passed"] and parent["both_laws_verified"]
            and parent["laws"]["G"]["extend_eligible"] and not parent["laws"]["G"]["passed"]
            and parent["laws"]["P"]["passed"]
            and decision["eligible_for_extension_by_law"] == {"G": True, "P": False}
            and decision["gate_pass_by_law"] == {"G": False, "P": True}
            and all(cfg["sampling"].values())
            and cfg["sampling"] == plan["sampling"] == parent["sampling"] == decision["sampling"]
            and not any(x["confirmation_streams_opened"] for x in (cfg, plan, parent, decision)),
            "The original paired decision must admit G only")
    require(cfg["formal_gates"] == audit.ORIGINAL_GATES
            and cfg["extension"] == audit.ORIGINAL_EXTENSION
            and cfg["peak_frequency_cuts"] == audit.CUTS
            and plan["streams"] == cfg["streams"]
            and plan["g_transition_keys"] == cfg["production_seeds"]["G"]
            and plan["p_final_checkpoint_sha256"] == parent["laws"]["P"]["final_checkpoint_sha256"],
            "Acceptance rules, streams, and P archive must be preserved")
    first, final = (cfg["extension"][key] for key in ("first_steps", "last_steps"))
    require(plan["extension_checkpoint_steps"] == list(range(first + 1536, final + 1, 1536))
            and plan["g_start_checkpoint_sha256"] == parent["laws"]["G"]["final_checkpoint_sha256"],
            "Extension budget or verified G restart identity changed")
    for law in ("G", "P"):
        path = PARENT/law/f"checkpoint-{first:05d}.npz"
        prior = parent["laws"][law]
        require(sha(path) == prior["final_checkpoint_sha256"]
                and sha(path.with_suffix(".json")) == prior["checkpoint_receipts"][str(first)]["receipt_sha256"]
                and sha(path.parent/"registration.json") == prior["registration_sha256"],
                f"{law} first-budget custody differs")
    cfg["checkpoint_steps"] += plan["extension_checkpoint_steps"]
    return cfg, rev, production.pilot_config(cfg), parent


def custody(cfg, rev, parent):
    return dict(law="G", protocol_commit=rev, extension_plan_sha256=sha(CONFIG),
                original_protocol_sha256=sha(production.CONFIG),
                initial_g_checkpoint_sha256=parent["laws"]["G"]["final_checkpoint_sha256"],
                retained_p_checkpoint_sha256=parent["laws"]["P"]["final_checkpoint_sha256"],
                transition_keys=cfg["production_seeds"]["G"],
                continuation_checkpoints=cfg["checkpoint_steps"][len(production.runner.SETTINGS):],
                confirmation_streams_opened=False, sampling=cfg["sampling"])


def run(out, cfg, rev, parent):
    directory = out/"G"
    directory.mkdir(parents=True, exist_ok=True)
    stamp = directory/"extension-registration.json"
    identity = custody(cfg, rev, parent)
    if stamp.exists():
        require(read(stamp) == identity, "Extension registration changed")
    else:
        atomic_json(stamp, identity)

    previous = PARENT/"G"/f"checkpoint-{cfg['extension']['first_steps']:05d}.npz"
    status = read(previous.with_suffix(".json"))
    source = read(previous.parent/"registration.json")
    require(source["host"] == platform.platform() and source["python"] == platform.python_version()
            and source["numpy"] == np.__version__ and source["device"] == "CPU"
            and source["transition_keys"] == cfg["production_seeds"]["G"],
            "Use the original numerical runtime and G random states")
    target = Target(cfg, "G")
    fit = read(cfg["proposals"]["G"]["path"])
    require(target.observation_sha256 == source["observation_sha256"]
            and sha(cfg["proposals"]["G"]["path"]) == source["proposal_sha256"],
            "G observation or proposal differs from the first budget")
    proposal = {**fit, "starts": fit["start_logits"]}
    for step in identity["continuation_checkpoints"]:
        path = directory/f"checkpoint-{step:05d}.npz"
        receipt = path.with_suffix(".json")
        stage = dict(step=step, prefix_sha256=status["sha256"], law="G",
                     protocol_sha256=source["protocol_sha256"], proposal_sha256=source["proposal_sha256"])
        if not receipt.exists():
            started = perf_counter()
            if not path.exists():
                sample(target, proposal, cfg["proposal"], cfg["production_seeds"]["G"], step, path, previous)
            raw = archive(path)
            audit.check_shapes(raw, step, f"G extension {step}")
            with np.load(previous, allow_pickle=False) as prefix:
                for key in audit.TRAJECTORY:
                    np.testing.assert_array_equal(raw[key][:, :status["step"]], prefix[key])
            elapsed = float(raw["wall_seconds"])
            saved = {**stage, "sha256": sha(path), "likelihood_calls": int(raw["likelihood_calls"]),
                     "wall_seconds": elapsed, "segment_wall_seconds": elapsed-status["wall_seconds"],
                     "receipt_overhead_seconds": perf_counter()-started,
                     "peak_rss_gib": production.runner.rss_gib(), "confirmation_streams_opened": False}
            atomic_json(receipt, saved)
        saved = read(receipt)
        require(saved["sha256"] == sha(path) and all(saved[k] == v for k,v in stage.items())
                and not saved["confirmation_streams_opened"], f"G continuation custody failed at {step}")
        print(f"G checkpoint {step}/{cfg['extension']['last_steps']} per chain, "
              f"calls={saved['likelihood_calls']}, cumulative_seconds={saved['wall_seconds']:.2f}", flush=True)
        previous, status = path, saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    cfg, rev, _, parent = register()
    directory = args.out/"G"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/".run.lock").open("a") as locked:
        fcntl.flock(locked, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.out, cfg, rev, parent)


if __name__ == "__main__":
    main()
