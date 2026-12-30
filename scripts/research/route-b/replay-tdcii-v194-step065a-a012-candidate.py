#!/usr/bin/env python3
"""Replay a-012 on immutable inputs with only the primary rank update replaced."""

import argparse
from fractions import Fraction
from hashlib import file_digest
import json
import os
from pathlib import Path
import platform
import resource
import runpy
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np

from tdcii_v194_c_rank_update import RankUpdateWorkspace


ENGINE = Path("scripts/research/route-b/run-tdcii-v193-step065a-formal-center.py")
PLAN = Path("configs/research/route-b/v193-step065a/formal-executor.json")
PIN = "c55958b65856fb96af747d38dca97d6e584b5647ed5f466b9081adc2fc9e2ed7"
ARCHIVED = Path("results/research/route-b/v193-step065a-formal-execution/first-two-centers/pilot/continuous/a-012")
ORIGINAL_RECEIPT = "b784332da8838354d4fb163c5de139a5777df1f935d39f525f3f28435acc3528"
ORIGINAL_COORDINATES = "ec307051a8b399965a96075fc72230d446e8439038a150fd5d714a5e6233d163"
EXPECTED = {"diagonal": 4740, "strict_mixed": 11231430}


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def original_binding(previous):
    check(digest(previous / "receipt.json") == digest(ARCHIVED / "receipt.json") == ORIGINAL_RECEIPT,
          "Original terminal receipt differs from the archive")
    checkpoint = "coordinates/checkpoint.json"
    check(digest(previous / checkpoint) == digest(ARCHIVED / checkpoint),
          "Original coordinates checkpoint differs from the archive")
    archived_science = ARCHIVED / "coordinates/science.json"
    check(digest(previous / "coordinates/science.json") == digest(archived_science) == ORIGINAL_COORDINATES,
          "Original coordinates result differs from the archive")
    prior = read(ARCHIVED / checkpoint)["prior_checkpoint_sha256"]
    receipts = {"coordinates": digest(ARCHIVED / checkpoint)}
    for stage in ("contraction", "chart"):
        folder = previous / stage
        path = folder / "checkpoint.json"
        check(digest(path) == prior, f"Original {stage} checkpoint lineage differs")
        stage_receipt = read(path)
        check(stage_receipt["center"] == "a-012" and stage_receipt["stage"] == stage, "Wrong center or stage")
        for name, expected in stage_receipt["artifacts_sha256"].items():
            rel = Path(name)
            check(not rel.is_absolute() and ".." not in rel.parts, "Invalid receipt path")
            check(digest(folder / rel) == expected, f"Original artifact differs: {stage}/{rel}")
        receipts[stage] = prior
        prior = stage_receipt.get("prior_checkpoint_sha256")
    return read(archived_science), receipts


def verify_science(candidate, archived, limits):
    for name in ("source_count", "coefficient_batches", "combined_covariance_sha256", "reference_sheet_sha256"):
        check(candidate[name] == archived[name], f"Original comparison chart changed: {name}")
    check(candidate["source_count"] == 218547 and candidate["coefficient_batches"] == 720,
          "Incomplete source or batch count")
    coordinate_gates = {}
    for family, count in EXPECTED.items():
        row = candidate["counts"][family]
        check(row["checked"] == count == archived["counts"][family]["checked"], "Coordinate denominator differs")
        def below(field, limit):
            return row[field] is not None and 0 <= Fraction(row[field]) <= Fraction(limits[limit])
        coordinate_gates[family] = (row["joint_passed"] == count
                                    and below("arithmetic_max", "arithmetic_relative")
                                    and below("white_max", "whitening_relative")
                                    and below("total_max", "total_relative")
                                    and below("independent_point_max", "total_relative"))

    models = {}
    check(set(candidate["model_rows"]) == set(archived["model_rows"]) and candidate["model_count"] == 6,
          "Original model denominator differs")
    for arm, entries in candidate["model_rows"].items():
        old_entries = archived["model_rows"][arm]
        check(set(entries) == set(old_entries), "Original model family differs")
        for family, row in entries.items():
            old = old_entries[family]["signed_loss"]["interval"]
            new = row["signed_loss"]["interval"]
            inside_budget = (Fraction(row["q_lower"]) > 0
                             and 0 <= Fraction(row["white_relative_upper"]) <= Fraction(limits["whitening_relative"])
                             and 0 <= Fraction(row["arithmetic_relative_upper"]) <= Fraction(limits["arithmetic_relative"])
                             and 0 <= Fraction(row["total_relative_upper"]) <= Fraction(limits["total_relative"]))
            overlap = max(old[0], new[0]) <= min(old[1], new[1])
            models[f"{arm}/{family}"] = {"old_interval": old, "candidate_interval": new,
                                         "passed": bool(inside_budget and overlap and row["passed"])}
    check(len(models) == 24, "Incomplete model endpoints")
    passed = bool(candidate["passed"] and candidate["all_source_double_trace"]["passed"]
                  and all(coordinate_gates.values()) and all(row["passed"] for row in models.values()))
    return coordinate_gates, models, passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("protocol", "bank", "previous", "reference-sheets", "out"):
        parser.add_argument(f"--{field}", required=True, type=Path)
    parser.add_argument("--backend", choices=("portable_dsyrk", "tiled_dsyrk_dgemm"), required=True)
    args = parser.parse_args()
    check(digest(args.protocol) == PIN, "Engineering protocol changed")
    protocol = read(args.protocol)
    names = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")
    check(all(os.environ.get(name) == "1" for name in names), "Set all BLAS thread limits to 1")
    check(not args.out.exists() and all(not args.out.resolve().is_relative_to(path.resolve())
          for path in (args.bank, args.previous, args.reference_sheets)), "Use an isolated new output")
    for p, pin in protocol["input_sha256"].items():
        check(digest(Path(p)) == pin, f"Frozen input changed: {p}")
    archived, prior = original_binding(args.previous)
    args.out.mkdir(parents=True)
    parameters = SimpleNamespace(plan=PLAN, bank=args.bank, out=args.out, previous=args.previous,
                                 control_runtime=None, reference_sheets=args.reference_sheets, center="a-012")
    executor = runpy.run_path(str(ENGINE))
    coordinate_stage = executor["coordinate_stage"]

    def attach(implementation, dimension):
        gram = implementation(dimension)
        gram.product = np.empty((dimension, dimension), dtype=np.float64, order="F")
        return RankUpdateWorkspace(dimension, args.backend, protocol["c"]["tile_width"]).attach(gram)

    coordinate_stage.__globals__["proved_rank_update"] = attach
    inputs = executor["statements"](parameters)
    start, cpu = perf_counter(), process_time()
    coordinate_stage(parameters, *inputs)
    wall, cpu = perf_counter() - start, process_time() - cpu
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    science = read(args.out / "science.json")
    cells, model_gates, passed = verify_science(science, archived, protocol["thresholds"])
    timing = {"original_archived_wall_seconds": read(args.previous / "coordinates/timing.json")["wall_seconds"],
              "candidate_wall_seconds": wall, "candidate_cpu_seconds": cpu,
              "peak_rss_bytes": rss if platform.system() == "Darwin" else rss * 1024}
    report = {
        "scope": "isolated_all_source_a012_coordinate_stage", "protocol_sha256": PIN, "backend": args.backend,
        "original_terminal_sha256": ORIGINAL_RECEIPT, "original_stage_sha256": prior,
        "original_science_sha256": ORIGINAL_COORDINATES,
        "candidate_science_sha256": digest(args.out / "science.json"),
        "executor_sha256": digest(ENGINE), "wrapper_sha256": digest(Path(__file__)),
        "candidate_kernel_sha256": digest(Path(RankUpdateWorkspace.attach.__globals__["__file__"])),
        "source_count": science["source_count"], "coefficient_batches": science["coefficient_batches"],
        "coordinate_counts": science["counts"], "coordinate_gates": cells, "model_gates": model_gates,
        "timing": timing, "passed": passed, "held": protocol["held"],
    }
    with (args.out / "candidate-receipt.json").open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(f"Candidate a-012 passed={passed}, CPU {cpu:.2f} s", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
