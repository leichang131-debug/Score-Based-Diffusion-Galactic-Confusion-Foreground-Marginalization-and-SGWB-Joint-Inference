#!/usr/bin/env python3
"""Verify the P5.5 run matrix and summarize the frozen structural decision."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
from shutil import copyfile
from statistics import mean, stdev
from math import sqrt

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "configs/research/route-b"
CASES = ("block_null", "mean_shift", "position_diagonal", "local_off_diagonal", "tdcii_probe")
RUNS = {
    "baseline": ("tdcii-p5-known-answers", None),
    "score-matching": ("tdcii-p5-known-answers-score-matching", "tdcii-p5-learning-followup.json"),
    "vp": ("tdcii-p5-known-answers-vp", "tdcii-p5-vp-affine.json"),
    "vp-confirmation": ("tdcii-p5-known-answers-vp-confirmation", "tdcii-p5-vp-affine-confirmation.json"),
}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def produce(run_root, replay_root, output):
    config = CONFIGS / "tdcii-p5-experiment-matrix.json"
    expected = read(config)
    gates = expected["gates"]["known_answer_learning_pilot"]
    oracle = ROOT / "results/research/route-b/p5-tdcii-experiment-matrix/known-answers.npz"
    hashes = {"matrix_sha256": digest(config), "oracle_sha256": digest(oracle)}
    outcomes, summary_rows, first_streams = {}, [], {}
    for stage, (directory, followup) in RUNS.items():
        run = run_root / directory
        config_hash = digest(CONFIGS / followup) if followup else None
        path = replay_root / stage / "verification.json"
        source = read(run / "verification.json")
        replay = read(path)
        models = ("B-affine",) if stage.startswith("vp") else ("B-small", "B-affine")
        count = len(CASES) * len(models) * 3
        if len(source["runs"]) != count or len(replay["runs"]) != count:
            raise ValueError(f"Incomplete registered run set: {stage}")
        if any(table[k] != h for table in (source, replay) for k, h in hashes.items()):
            raise ValueError("Run matrix or known oracle mismatch")
        if source.get("followup_sha256") != config_hash or replay.get("followup_sha256") != config_hash:
            raise ValueError("Follow-up recipe identity mismatch")
        keys, passes, tests = set(), 0, 0
        for row, replay_row in zip(source["runs"], replay["runs"], strict=True):
            identity, training, metrics = (row[k] for k in ("identity", "training", "metrics"))
            case, model, seed = (identity[k] for k in ("case", "variant", "seed_index"))
            key = (case, model, seed)
            if (key in keys or case not in CASES or model not in models or seed not in range(3)
                    or metrics != replay_row["metrics"] or row["gate"] != replay_row["gate"]
                    or training["loss_history"] != replay_row["training"]["loss_history"]
                    or training["paired_batch_stream_sha256"] != replay_row["training"]["paired_batch_stream_sha256"]):
                raise ValueError(f"Replayed training or validation differs: {stage} {key}")
            keys.add(key)
            root = run / case / model / f"seed-{seed}"
            if digest(root / "ema.npz") != training["ema_sha256"]:
                raise ValueError("Stored EMA fingerprint mismatch")
            if stage == "score-matching" and model == "B-affine":
                first_streams[case, seed] = training["paired_batch_stream_sha256"]
            if stage == "vp" and first_streams[case, seed] != training["paired_batch_stream_sha256"]:
                raise ValueError("VP envelope comparison did not use the same training stream")
            if model == "B-affine" and case != "tdcii_probe":
                tests += 1
                if case == "block_null":
                    passed = metrics["score_rmse_low_t"] <= gates["affine_null_score_rmse_per_coordinate_max"]
                else:
                    maximum = min(gates["affine_nonzero_toy_clean_parameter_pair_log_r_rmse_max"],
                                  gates["affine_nonzero_toy_pair_rmse_fraction_of_zero_correction_max"]
                                  * metrics["zero_correction_pair_rmse"])
                    passed = (metrics["relative_score_rmse_low_t"] <= gates["affine_nonzero_toy_relative_score_rmse_max"]
                              and metrics["pair_log_r_rmse"] <= maximum)
                if passed != row["gate"]:
                    raise ValueError("Stored gate does not match the frozen rule")
                passes += passed
            summary_rows.append({"stage": stage, "case": case, "model": model, "seed": seed,
                                 "updates": training["updates"], "wall_seconds": training["seconds"],
                                 "low_t_absolute_score_rmse": metrics["score_rmse_low_t"],
                                 "low_t_relative_score_rmse": metrics["relative_score_rmse_low_t"],
                                 "pair_log_r_rmse": metrics["pair_log_r_rmse"], "gate": row["gate"]})
            if stage in ("baseline", "vp-confirmation"):
                destination = output / "ema" / stage / case / model
                destination.mkdir(parents=True, exist_ok=True)
                copyfile(root / "ema.npz", destination / f"seed-{seed}.npz")
        outcomes[stage] = {"runs": count, "passed": passes, "gated_trials": tests,
                           "replayed_metrics_and_loss_equal": True,
                           "configuration_sha256": config_hash}
        copyfile(run / "verification.json", output / f"{stage}.json")

    selected = outcomes["vp-confirmation"]
    if selected["passed"] != selected["gated_trials"]:
        raise ValueError("VP affine failed one or more frozen gates")
    physical = run_root / "tdcii-p5-physical-smoke"
    report = read(physical / "verification.json")
    if report["locked_case_accessed"] or digest(physical/"ema.npz") != report["ema_sha256"]:
        raise ValueError("Physical pilot isolation or model fingerprint failed")
    improvements = [mean(row["P"])-mean(row["G"]) for row in report["validation"]["realizations"]]
    copyfile(physical / "verification.json", output / "physical-smoke.json")
    copyfile(physical / "ema.npz", output / "physical-smoke-ema.npz")
    with (output/"scores.csv").open("w", newline="") as handle:
        table = csv.DictWriter(handle, fieldnames=list(summary_rows[0]), lineterminator="\n")
        table.writeheader()
        table.writerows(summary_rows)
    receipt = {"phase": "P5-TDCII.5", "decision": "B-affine-VP for P5.6 learned likelihood qualification",
               "run_status": outcomes, "physical_validation": report["validation"]["summary"],
               "physical_paired_P_minus_G": {"mean": mean(improvements), "mcse": stdev(improvements)/sqrt(len(improvements))},
               "locked_test_opened": False, "exact_oracle_hashes": hashes}
    (output/"selection.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
    print(outcomes)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("run-root", "replay-root", "output"):
        cli.add_argument("--"+name, required=True, type=Path)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    produce(args.run_root, args.replay_root, args.output)
