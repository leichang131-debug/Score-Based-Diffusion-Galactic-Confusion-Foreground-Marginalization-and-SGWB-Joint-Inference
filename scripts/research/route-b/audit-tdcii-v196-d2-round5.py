#!/usr/bin/env python3
"""Reconstruct the R5 fixed-cell selection from archived endpoint and update rows."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

from tdcii_v194_d2_r3_selection import comparison, planning_n


def require(test, label):
    if not test:
        raise ValueError(label)


def record(path):
    compressed = path.with_suffix(path.suffix + ".gz")
    if compressed.exists():
        raw = gzip.decompress(compressed.read_bytes())
        if path.exists():
            require(path.read_bytes() == raw, "Compressed and uncompressed receipts differ")
    else:
        raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def validate_rows(archive, cfg, arms, repeat, prior_keys):
    settings = cfg["training"]
    expected = {
        "exact_zero": len(settings["overlap_angles"]) * repeat,
        "sparse_weak": len(settings["overlap_angles"]) * len(settings["weak_H"]) * repeat,
        "mixed_weak": len(settings["overlap_angles"]) * len(settings["weak_H"]) * len(settings["strong_H"]) * repeat,
        "strong": len(settings["overlap_angles"]) * len(settings["strong_H"]) * repeat,
    }
    observed = {family: len(rows) for family, rows in archive["families"].items()}
    require(observed == expected == archive["episode_counts"], "Episode count changed")
    known = set(prior_keys)
    fingerprints, hours = set(), []
    bad = {arm: Counter() for arm in arms}
    exceeding_episodes = {arm: [] for arm in arms}
    max_ratio = dict.fromkeys(arms, 0.)
    max_reference = dict.fromkeys(arms, 0.)
    clip_counts = dict.fromkeys(arms, 0)
    clip_by_family = {family: dict.fromkeys(arms, 0) for family in observed}
    updates = 0
    for family, rows in archive["families"].items():
        require(set(Counter(row["cell"] for row in rows).values()) == {repeat}, "Incomplete cells")
        for episode in rows:
            fingerprint = episode["paired_input_sha256"]
            seed = episode["episode_seed"]
            require(seed not in known and fingerprint not in fingerprints, "Reused synthetic input")
            known.add(seed)
            fingerprints.add(fingerprint)
            require(episode["arms"].keys() == set(arms), "Missing paired arm")
            for arm, data in episode["arms"].items():
                endpoint = data["endpoint_rows"]
                for metric in ("excess", "undershoot", "tensor", "probe", "weak_probe"):
                    require(len(endpoint[metric]) == settings["test_centers_per_episode"], "Readout denominator")
                    require(math.isclose(data[metric], fmean(endpoint[metric]), rel_tol=1e-14),
                            "Endpoint mean mismatch")
                for metric in ("zero_tensor", "zero_trace", "zero_probe", "strong_null_probe"):
                    require(data[metric] == max(endpoint[metric]), "Endpoint maximum mismatch")
                require((data["initialization"] is not None) == (arm == "guarded_feasible_init"),
                        "Unexpected feasible initializer")
                if data["initialization"]:
                    require(data["initialization"]["kkt_relative"] <= 1e-10 and
                            data["initialization"]["solved_pairs"] <= 128, "Invalid initializer")
                    hours.append(data["initialization_cpu_seconds"])
                trace = data["guard_and_axis_block_trace"]
                require(list(range(1, cfg["adam"]["updates"] + 1)) == [d["update"] for d in trace],
                        "Incomplete update trace")
                require(len(trace) == data["updates"], "Trace length differs")
                counts = {
                    "gradient_absolute":sum(d["gradient_norm"] > cfg["adam"]["gradient_abs_norm_max"] for d in trace),
                    "coherent_ratio":sum(d["added_gradient_fraction"] > cfg["adam"]["coherent_ratio_max"] for d in trace),
                    "adam_bound":sum(d["max_adam_bound_overrun"] > 0 for d in trace),
                    "independent_reference":sum(not d["reference_ok"] for d in trace),
                }
                require(counts == data["violations"] and data["guards_passed"] == (not any(counts.values())),
                        "Update guard disposition mismatch")
                bad[arm].update(counts)
                max_ratio[arm] = max(max_ratio[arm], max(d["added_gradient_fraction"] for d in trace))
                max_reference[arm] = max(
                    max_reference[arm], max(d["reference_max_scaled_error"] for d in trace)
                )
                clips = sum(d["clip"] < 1. for d in trace)
                clip_counts[arm] += clips
                clip_by_family[family][arm] += clips
                over_steps = [d["update"] for d in trace if d["added_gradient_fraction"] > cfg["adam"]["coherent_ratio_max"]]
                if over_steps:
                    exceeding_episodes[arm].append({"episode_id":episode["episode_id"], "steps":over_steps})
                updates += len(trace)
    require(updates == archive["updates"], "Missing updates")
    return {"episodes": observed, "updates": updates, "max_actual_gradient_ratio": max_ratio,
            "guard_violations_by_arm":bad, "coherent_cap_exceedances":exceeding_episodes,
            "max_adam_ema_scaled_reference_error":max_reference,
            "clip_count_by_arm":clip_counts, "clip_count_by_family":clip_by_family,
            "feasible_initialization_total_cpu_seconds":sum(hours)}, known


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    proto, sha = record(args.protocol)
    cfg = proto["settings"]
    close, close_sha = record(args.directory / "closeout.json")
    require(close["protocol_sha256"] == sha and cfg["held"] == close["held"],"Changed frozen protocol")
    for name, expected in close["receipts"].items():
        bound, actual = record(args.directory / name)
        require(expected == actual and bound["protocol_sha256"] == sha, "Receipt differs " + name)
    eng, _ = record(args.directory / "engineering.json")
    require(eng["passed"] == close["engineering_passed"], "Engineering disposition")
    require(all(eng["fresh_process_recovery"].values()) and eng["wrong_arm_rejected"], "Fresh-process restart")
    prior = json.loads(Path("results/research/route-b/v194-step065a-d2-round4/weak-development.json").read_text())
    old_keys = [e["episode_seed"] for rows in prior["families"].values() for e in rows]
    historical_path = "results/research/route-b/v194-step065a-d2-round4/closeout.json"
    historical, historical_sha = record(Path(historical_path))
    require(historical_sha == proto["input_sha256"][historical_path], "Historical failure record changed")
    require(not historical["D3"]["admitted"], "Changed original D3 disposition")
    report = {"scope":"recount of complete raw development endpoint and guard rows",
              "closeout_sha256": close_sha, "protocol_sha256":sha, "prior_dev_episode_keys_checked":len(old_keys),
              "round4_failure_fingerprint_preserved":historical_sha}
    if close["development_opened"]:
        dev, _ = record(args.directory / "development.json")
        d, keys = validate_rows(dev,cfg,proto["arms"],cfg["training"]["development_replicates_per_cell"],
                              old_keys+[eng["engineering_seed"]])
        lock, _ = record(args.directory / "selection.json")
        for arm, check in zip(proto["selection"]["arms"],lock["screens"],strict=True):
            score = comparison(dev["families"],cfg["acceptance"],arm)
            score["confirmation_replicates_if_eligible"] = planning_n(cfg["acceptance"],score) if score["passed"] else None
            require(score == check,"Recomputed selection mismatch")
        picked = next((x for x in lock["screens"] if x["confirmation_replicates_if_eligible"] is not None),None)
        require(lock["candidate"] == (None if picked is None else picked["arm"]) and
                lock["confirmation_allowed"] == bool(picked),"Lock differs")
        report["development"] = d
        if picked:
            val, _ = record(args.directory / "confirmation.json")
            val_summary,_ = validate_rows(val,cfg,("baseline","uniform",picked["arm"]),
                                           picked["confirmation_replicates_if_eligible"],keys)
            confirm = comparison(val["families"],cfg["acceptance"],picked["arm"])
            require(confirm == close["independent_synthetic_confirmation"]["results"],"Confirmation recount")
            report["confirmation"]=val_summary
        else:
            require(not (args.directory / "confirmation.json").exists() and
                    not close["independent_synthetic_confirmation"]["opened"],"Unqualified confirmation stream")
    report["confirmation_opened"] = close["independent_synthetic_confirmation"]["opened"]
    report["passed"] = True
    with args.out.open("x") as archive:
        json.dump(report,archive,indent=2,allow_nan=False)
        archive.write("\n")


if __name__ == "__main__":
    main()
