#!/usr/bin/env python3
"""Tabulate the retained short-chain excursions used in the 06.0.1 audit."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

CONFIG = Path("configs/research/route-b/v193-step0601/protocol.json")
OUT = Path("results/research/route-b/v193-step0601")


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def record(mask, branches, accepted):
    entered = ~mask[:, :-1] & mask[:, 1:]
    exited = mask[:, :-1] & ~mask[:, 1:]
    if not np.all(accepted[entered | exited]):
        raise ValueError("A rejected step changed a recorded stress region")
    by_branch = {}
    for branch,name in ((0, "global_joint"), (1, "acc_ast_conditional")):
        by_branch[name] = {
            "enter": (entered & (branches == branch)).sum(axis=1).tolist(),
            "exit": (exited & (branches == branch)).sum(axis=1).tolist(),
        }
    return {
        "inside_retained_steps": mask.sum(axis=1).tolist(),
        "entered": entered.sum(axis=1).tolist(),
        "exited": exited.sum(axis=1).tolist(),
        "any_bidirectional_traversal": bool(entered.any() and exited.any()),
        "chains_with_repeated_sides": int((entered.any(axis=1) & exited.any(axis=1)).sum()),
        "by_branch": by_branch,
    }


def summarize(root, protocol):
    cfg = json.loads(protocol.read_text())
    if cfg["parameter_order"] != ["N_acc_amp", "delta_x_amp", "log_A1", "alpha1", "log_A2",
                                  "alpha2", "log_Omega_ast", "alpha_ast", "log_Omega_0", "log_fp"]:
        raise ValueError("The original ten-parameter order is required")
    discard = cfg["short"]["discard"]
    steps = cfg["short"]["steps"]
    out = {}
    for method in ("D", "B2"):
        out[method] = {}
        for law in ("G", "P"):
            out[method][law] = {}
            for run in ("continuous", "restart-continuous"):
                path = root/method/"short"/law/f"{run}.npz"
                with np.load(path, allow_pickle=False) as archive:
                    theta = archive["theta"][:, discard:]
                    accepted = archive["accepted"][:, discard + 1:]
                    branch = archive["branch"][:, discard + 1:]
                    if int(archive["next_step"]) != steps or theta.shape != (4, steps-discard, 10):
                        raise ValueError(f"Incomplete short chain at {path}")
                acc, ast, alpha2 = theta[..., 0], theta[..., 6], theta[..., 5]
                masks = dict(
                    ast_lt_minus_13_9=ast < -13.9,
                    ast_lt_minus_13_5=ast < -13.5,
                    acc_lt_0_03=acc < .03,
                    acc_lt_0_1_and_ast_ge_minus_11_5=(acc < .1) & (ast >= -11.5),
                    alpha2_ge_minus_5_725=alpha2 >= -5.725,
                )
                regions = {name: record(mask, branch, accepted) for name,mask in masks.items()}
                out[method][law][run] = {"sha256":sha(path),"retained_per_chain":len(theta[0]),
                                         "regions":regions}
    return {
        "protocol_sha256":sha(protocol),
        "scope":"Read-only region traversal summary on the two independent qualification streams. No sample pooling, new acceptance cutoffs, or inference on blind observations.",
        "required_regions_by_plan": ["ast_lt_minus_13_9", "acc_lt_0_1_and_ast_ge_minus_11_5",
                                     "alpha2_ge_minus_5_725"],
        "short_chains":out,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=OUT)
    parser.add_argument("--protocol", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.results,args.protocol),indent=2)+"\n")
