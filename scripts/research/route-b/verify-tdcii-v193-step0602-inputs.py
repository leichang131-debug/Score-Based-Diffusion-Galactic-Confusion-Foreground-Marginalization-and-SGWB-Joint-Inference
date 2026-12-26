#!/usr/bin/env python3
"""Check the pinned 06.0.2 input files and independently recover the probe row IDs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


DEFAULT = Path("configs/research/route-b/v193-step0602/protocol.json")


def sha256(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def array_hash(values, dtype):
    return hashlib.sha256(np.ascontiguousarray(values, dtype=dtype)).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checks(protocol_path, raw_inputs=True):
    cfg = json.loads(protocol_path.read_text())
    for path, signature in cfg["pinned_repository_sha256"].items():
        require(sha256(path) == signature, f"Changed registered repository input {path}")
    guard = cfg["preregistered_guard_subprotocol"]
    require(sha256(guard["path"]) == guard["sha256"], "Changed carrier and radius subprotocol")
    root = Path("results/research/route-b/v193-step0601")
    previous = json.loads((root / "decision.json").read_text())
    require(previous["eligible_for_06_0_2"] and all(previous["gates"].values()),
            "06.0.1 did not grant admission")
    require(cfg["legacy_sampling"] == previous["legacy_sampling"]
            and all(cfg["legacy_sampling"].values()), "Legacy pause status changed")
    source_rng = cfg["randomness"]
    old_cfg = json.loads(Path("configs/research/route-b/v193-step0601/protocol.json").read_text())
    physical_roots = old_cfg["physical_stream_roots_reserved_unopened"]
    require(source_rng["development_root"] == physical_roots["operator_development"]
            and len(set(physical_roots.values())) == len(physical_roots)
            and not source_rng["independent_physical_confirmation_opened"],
            "Source phase or independent physical stream changed")
    layout = cfg["observational_layout"]
    starts = np.asarray(layout["raw_day_starts_tcb_s"])
    raw_count = layout["raw_samples_per_day"]
    day_step = raw_count * layout["cadence_s"]
    require(cfg["phase_epoch_tcb_s"] == 0 and
            starts.tolist() == [180., 86580.] and
            np.array_equal(np.diff(starts), [day_step]) and
            layout["fft_samples"] == raw_count - 2 * layout["crop_each_side"],
            "Global time, crop or sampling layout changed")
    report = {
        "passed": True, "protocol_sha256": sha256(protocol_path),
        "repository_hashes_verified": len(cfg["pinned_repository_sha256"]) + 1,
        "same_layout_as_06_0_1": layout == json.loads(
            Path("configs/research/route-b/tdcii-v19-step01.json").read_text()
        )["observation"],
        "raw_day_starts_tcb_s": starts.tolist(),
        "global_tcb_phase_epoch_s": cfg["phase_epoch_tcb_s"],
        "physical_confirmation_read": False,
        "preexisting_sampler_pause_flags": cfg["legacy_sampling"],
    }
    if raw_inputs:
        for path, signature in cfg["local_input_sha256"].items():
            require(sha256(path) == signature, f"Changed registered local payload {path}")
        convergence = next(p for p in cfg["local_input_sha256"] if p.endswith("spectral-levels.npz"))
        catalogue_path = next(p for p in cfg["local_input_sha256"] if p.endswith("GB_Catalog_Alternative.npy"))
        controlled = next(p for p in cfg["local_input_sha256"] if p.endswith("controlled-pool.npz"))
        with np.load(convergence, allow_pickle=False) as f:
            ids = f["recommended_guarded_row_ids"]
            uncut = f["recommended_global_row_ids"]
        with np.load(controlled, allow_pickle=False) as f:
            model_ids = f["row_ids"]
        table = np.load(catalogue_path, mmap_mode="r", allow_pickle=False)
        scope = cfg["canonical_guard_pool"]
        require(len(ids) == len(np.unique(ids)) == scope["row_count"] and
                array_hash(ids, "<i8") == scope["source_ids_sha256"] and
                np.all(np.isin(ids, uncut)) and np.all(np.isin(uncut, model_ids)),
                "Source membership, order or parent pool changed")
        fc = table[ids, 1]
        chosen = []
        carrier_bins = cfg["direct_waveform_cases"]["carrier_bin_candidates"]
        for center in np.asarray(carrier_bins) / (layout["fft_samples"] * layout["cadence_s"]):
            index = np.lexsort((ids, abs(fc - center)))
            chosen.append(next(int(ids[j]) for j in index if int(ids[j]) not in chosen))
        probe_rows = table[chosen]
        report.update(local_hashes_verified=len(cfg["local_input_sha256"]),
                      official_catalogue_rows=len(table),
                      controlled_rows=len(model_ids), power_rank_retained_rows=len(uncut),
                      canonical_guarded_rows=len(ids), probe_source_ids=chosen,
                      probe_native_rows_sha256=array_hash(probe_rows, "<f8"),
                      probe_frequency_hz=probe_rows[:, 1].tolist(),
                      probe_fdot_hz_per_s=probe_rows[:, 2].tolist())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT)
    parser.add_argument("--portable", action="store_true", help="Skip the local catalogue readback")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(checks(args.protocol, raw_inputs=not args.portable), indent=2,
                        allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x") as file:
            file.write(result)
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
