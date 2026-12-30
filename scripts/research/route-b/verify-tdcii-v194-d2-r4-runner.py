#!/usr/bin/env python3
"""Run the gated fixed-axis D2 five-arm training after budget certification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

import numpy as np
import torch

from tdcii_v194_d2_r4_common import (
    block_budget, digest, load_protocol, rng_for, stream_key, validate_advance,
    validate_selection, write_json,
)


ROOT = Path("scripts/research/route-b")
R3_RUNNER = ROOT / "verify-tdcii-v194-d2-r3-runner.py"
R2_RUNNER = ROOT / "verify-tdcii-v194-d2-r2-weak.py"
ORIGINAL_TRAINER = ROOT / "train-tdcii-v193-step064-grouped.py"
ORIGINAL_PROTOCOL = Path("configs/research/route-b/v193-step064/protocol.json")
FAMILIES = ("exact_zero", "sparse_weak", "mixed_weak", "strong")
ARMS = ("baseline", "uniform", "legacy_relative", "stratified_symmetric", "stratified_one_sided")
BLOCKS = ("weak", "strong", "other")
RANK = 128
D = 2 * RANK
RECOVERY_FAMILY = "mixed_weak"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def fit_calibration(r3, engine, panel, protocol, old, round2, arms, caps, active_weak):
    """Freeze each candidate block gain using only its shared initial fit batch."""
    original = tuple(arm for arm in arms if arm not in ARMS[-2:])
    calibration = r3["match_budgets"](engine, panel, protocol, old, round2, original)
    if len(original) == len(arms):
        return calibration

    model, _, _ = r3["initialize"](engine, panel, protocol, old, round2)
    params = tuple(model.parameters())
    losses, grad, norm = (r3[k] for k in ("losses", "grad", "norm"))
    _, old_parts, _, _ = losses(engine, model, panel, protocol, 0, "legacy_relative", 1.)
    old_gradients = [grad(part, params) for part in old_parts]
    old_total = norm(sum(old_gradients))
    old_norms = dict(zip(BLOCKS, map(norm, old_gradients), strict=True))
    check(tuple(panel.masks) == BLOCKS, "Unexpected fitted block order")

    fit_count = protocol["training"]["fit_centers_per_episode"]
    labels = panel.truth[:fit_count].reshape(-1, D).numpy()
    measured_weak = bool(np.any(labels[:, panel.masks["weak"]] != 0.))
    check(measured_weak == active_weak, "Registered weak support disagrees with fit-only labels")
    targets = dict(old_norms)
    targets["weak"] = max(old_norms["weak"], protocol["budget"]["weak_target_fraction"] * old_total) if active_weak else 0.

    for arm in (arm for arm in arms if arm in ARMS[-2:]):
        _, raw_parts, _, _ = losses(engine, model, panel, protocol, 0, arm, 1.)
        raw_vectors = [grad(part, params) for part in raw_parts]
        raw_norms = dict(zip(BLOCKS, map(norm, raw_vectors), strict=True))
        rows = block_budget(panel.fit_q[arm].numpy(), labels, panel.masks, targets, raw_norms, caps)
        scales = np.zeros(D)
        for block in BLOCKS:
            scales[panel.masks[block]] = rows[block]["scale"]
        combined = sum(rows[block]["scale"] * g for block, g in zip(BLOCKS, raw_vectors, strict=True))
        calibration[arm] = {
            "scale": scales.tolist(), "blocks": rows, "reference_gradient_norm": old_total,
            "initial_gradient_norm": norm(combined), "raw_gradient_norm": norm(sum(raw_vectors)),
            "cap_limited": any(row["cap_limited"] for row in rows.values()),
            "fit_scale_q_max": max(row["fit_scale_q_max"] for row in rows.values()),
            "original_gradient_norm_by_block": old_norms, "weak_truth_nonzero_on_fit": active_weak,
        }
    return calibration


def driver_plan(protocol, args):
    """Verify all receipts before constructing any random stream."""
    advance = validate_advance(args.advance, protocol)
    caps = advance["caps"]
    check(tuple(sorted(caps)) == tuple(sorted(BLOCKS)), "Missing certified effective caps")
    settings = protocol["training"]
    check(tuple(settings["families"]) == FAMILIES and tuple(settings["arms"]) == ARMS,
          "Unexpected D2 training denominator")
    check((protocol["d2"]["groups"], protocol["d2"]["rank_per_group"]) == (2, RANK),
          "Fixed D2 rank differs")
    if args.phase == "confirmation":
        choice = validate_selection(args.selection, protocol, args.advance)
        arm = choice["candidate"]["arm"]
        check(arm in ARMS[-2:], "Unqualified D2 confirmation candidate")
        arms, count = ("baseline", "uniform", arm), choice["confirmation_replicates_per_cell"]
    else:
        check(args.selection is None, "Development must precede the confirmation lock")
        arms, count = ARMS, settings["development_replicates_per_cell"]
    check(type(count) is int and count >= 2, "Missing independent episodes per registered cell")
    return arms, count, caps


def checkpoint_binding(args, panel, arm, calibration):
    return {
        "protocol": digest(args.protocol), "advance": digest(args.advance),
        "selection": digest(args.selection) if args.selection else None, "runner": digest(__file__),
        "phase": args.phase, "panel": panel.fingerprint, "arm": arm,
        "calibration": calibration,
    }


def runnable_calibration(arm, calibration):
    """Keep stored calibration portable while applying axis-shaped gains."""
    if arm not in ARMS[-2:]:
        return calibration
    return {**calibration, "scale": torch.as_tensor(calibration["scale"], dtype=torch.float64)}


def evaluated_episode(args, r3, engine, protocol, old, round2, caps, cell, episode_seed, arms,
                      checkpoint_dir=None, restore=False):
    episode_rng = np.random.Generator(np.random.PCG64(episode_seed))
    panel = r3["make_panel"](protocol, old, round2, cell, episode_rng)
    calibration = fit_calibration(r3, engine, panel, protocol, old, round2, arms, caps, cell[1] != 0.)
    results = {}
    for arm in arms:
        stored_calibration = calibration[arm]
        binding = checkpoint_binding(args, panel, arm, stored_calibration) if checkpoint_dir else None
        results[arm] = r3["train_arm"](
            engine, panel, protocol, old, round2, arm, runnable_calibration(arm, stored_calibration),
            binding=binding, checkpoint=checkpoint_dir / f"{arm}.pt" if checkpoint_dir else None,
            restore=restore,
        )
    return panel, calibration, results


def run(args):
    check(not args.out.exists(), "D2 receipt output already exists")
    protocol = load_protocol(args.protocol)
    arms, count, caps = driver_plan(protocol, args)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    old = json.loads(ORIGINAL_PROTOCOL.read_bytes())
    round2, r3, engine = (runpy.run_path(str(p)) for p in (R2_RUNNER, R3_RUNNER, ORIGINAL_TRAINER))
    settings = protocol["training"]
    rng = rng_for(protocol, args.phase)

    if args.resume_test_dir is not None:
        preceding = FAMILIES[:FAMILIES.index(RECOVERY_FAMILY)]
        skip = count * sum(len(list(r3["cells"](name, settings))) for name in preceding)
        for _ in range(skip):
            rng.integers(0, 2**63, dtype=np.int64)
        recovery_seed = int(rng.integers(0, 2**63, dtype=np.int64))
        cell = next(r3["cells"](RECOVERY_FAMILY, settings))
        _, _, restored = evaluated_episode(
            args, r3, engine, protocol, old, round2, caps, cell, recovery_seed, arms,
            checkpoint_dir=args.resume_test_dir, restore=True,
        )
        return restored

    seen = set()
    grouped = {}
    with tempfile.TemporaryDirectory(prefix="d2-round4-resume-") as temporary:
        resume_dir = Path(temporary)
        for family in FAMILIES:
            rows = []
            grouped[family] = rows
            for index, cell in enumerate(r3["cells"](family, settings)):
                tags = [f"{x:.12g}" for x in cell]
                for replica in range(count):
                    key = int(rng.integers(0, 2**63, dtype=np.int64))
                    check(key not in seen, "Duplicate D2 episode seed")
                    recovery_case = family == RECOVERY_FAMILY and index == replica == 0
                    seen.add(key)
                    panel, match, results = evaluated_episode(
                        args, r3, engine, protocol, old, round2, caps, cell, key, arms,
                        checkpoint_dir=resume_dir if recovery_case else None,
                    )
                    rows.append({
                        "episode_id": f"{family}-{index:03d}-{replica:02d}",
                        "cell": "|".join(tags), "replica": replica, "episode_seed": key,
                        "paired_input_sha256": panel.fingerprint,
                        "same_h_relative_span": panel.same_h_relative_span,
                        "allocation_frobenius_span": panel.allocation_frobenius_span,
                        "masks": {k: np.flatnonzero(v).tolist() for k, v in panel.masks.items()},
                        "gradient_calibration": match, "arms": results,
                    })
        resumed_report = resume_dir / "restarted.json"
        command = [sys.executable, "-B", str(Path(__file__).resolve()), "--protocol", str(args.protocol),
                   "--advance", str(args.advance), "--phase", args.phase, "--out", str(resumed_report),
                   "--resume-test-dir", str(resume_dir)]
        if args.selection is not None:
            command.extend(["--selection", str(args.selection)])
        subprocess.run(command, check=True)
        restarted = json.loads(resumed_report.read_bytes())
        check(restarted == grouped[RECOVERY_FAMILY][0]["arms"],
              "Fresh-process Adam/EMA checkpoint did not reproduce the full round-four result")

    return {
        "schema": "tdcii-v194-d2-round4-weak-screen-v1", "phase": args.phase,
        "protocol_sha256": digest(args.protocol), "implementation_sha256": digest(__file__),
        "advance_sha256": digest(args.advance), "selection_sha256": digest(args.selection) if args.selection else None,
        "stream_key": stream_key(protocol, args.phase), "families": grouped, "held": protocol["held"],
        "certified_caps": caps, "exact_recovery": dict.fromkeys(arms, True),
        "recovery": {"exact_fresh_process": True, "step": protocol["adam"]["interrupt_after"],
                     "episode": grouped[RECOVERY_FAMILY][0]["episode_id"], "checked_arms": list(arms)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--advance", type=Path, required=True)
    parser.add_argument("--phase", choices=("development", "confirmation"), required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume-test-dir", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    write_json(args.out, run(args))


if __name__ == "__main__":
    main()
