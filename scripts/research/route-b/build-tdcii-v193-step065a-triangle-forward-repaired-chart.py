#!/usr/bin/env python3
"""Build newly certified dual-limb whitening charts for the two forward banks."""

import argparse
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np

RESULTS = Path("results/research/route-b")
SCRIPTS = Path("scripts/research/route-b")
PLAN = Path("configs/research/route-b/v193-step065a/triangle-forward-missing-only.json")
BASELINE = PLAN.with_name("repaired-whitening.json")
ENGINE = SCRIPTS / "build-tdcii-v193-step065a-repaired-chart-blocked.py"
HANDOFF = RESULTS / "v193-step065a-repaired-whitening/handoff.json"
SPATIAL = RESULTS / "v193-step065a-spatial-whitening-recheck"
OPS = runpy.run_path(str(ENGINE))
CORE, RAYS = OPS["CORE"], OPS["RAYS"]
digest, read, write, require = (OPS[name] for name in ("digest", "read", "write", "require"))


def inputs(args):
    plan = read(PLAN)
    baseline = read(BASELINE)
    flags = RAYS["paused_flags"](baseline)
    require(plan["controls"]["centers"] == baseline["controls"]["centers"]
            and all(plan[key] == value for key, value in flags.items())
            and plan["gates"]["total_relative"] == baseline["thresholds"]["total_relative"] == 1e-10
            and plan["gates"]["covariance_whitening_at_endpoint"]
            == baseline["thresholds"]["whitening_relative"] == 2e-11
            and plan["gates"]["source_at_endpoint"] == baseline["thresholds"]["source_relative_allocation"]
            and plan["gates"]["arithmetic_at_endpoint"] == baseline["thresholds"]["arithmetic_relative_allocation"]
            and all(digest(Path(name)) == sha for name, sha in plan["pinned_files"].items()),
            "Changed frozen thresholds, pinned inputs or old-phase holds")
    center = f"a-{args.ordinal:03d}"
    require(center in plan["controls"]["centers"], "Unregistered control center")
    paths = {"bank": args.source / "source-bank.json", "fine_gram": args.gram / "receipt.json",
             "assembly": args.source / "assembly-receipt.json",
             "original_chart": SPATIAL / f"endpoint-moments-chol-{center}.json",
             "repaired_whitening_handoff": HANDOFF, "threshold_reference": BASELINE}
    pinned = {key: digest(path) for key, path in paths.items()}
    bank, gram, assembly, previous = (read(paths[k]) for k in ("bank", "fine_gram", "assembly", "original_chart"))
    require(all(obj[key] == value for obj in (bank, gram, assembly) for key, value in flags.items())
            and gram["protocol_sha256"] == assembly["protocol_sha256"]
            == bank["triangle_forward_protocol_sha256"] == digest(PLAN)
            and gram["label"] == bank["stable_response_copy"] == args.side
            and gram["bank_manifest_sha256"] == assembly["bank_manifest_sha256"] == pinned["bank"]
            and gram["assembly_receipt_sha256"] == pinned["assembly"]
            and gram["known_answer"]["passed"]
            and len(gram["bands"]) == len(bank["moments"]) == 7
            and gram["batches"] == len(bank["coefficient_files"]) == 720
            and gram["sources"] == bank["source_count"] == 218547
            and assembly["source_geometry_verified"]
            and assembly["scope_counts"] == {"original_retained": 606, "previously_recovered_original": 7,
                                             "fresh_triangle_forward": 104, "out_of_scope_prior_replacement": 3},
            "Wrong Triangle replay assembly, fine Gram lineage or source count")
    for i, (row, moment) in enumerate(zip(gram["bands"], bank["moments"], strict=True)):
        require(row["band"] == moment["band_index"] == i
                and row["stored_plane_sha256"] == moment["sha256"] == digest(args.source / moment["file"])
                and row["bundle_sha256"] == digest(args.gram / f"band-{i:02d}.npy")
                and row["accumulation_radius_frobenius_upper"] >= 0,
                f"Changed fresh rounded or fine Gram on band {i}")
    return {
        "schema": "tdcii-v193-step065a-forward-repaired-whitening-chart-freeze-v1",
        "center": center, "bank": args.side, "protocol_sha256": digest(PLAN),
        "input_file_sha256": pinned, "thresholds": OPS["THRESHOLDS"],
        "runner_sha256": digest(Path(__file__)),
        "dependency_sha256": {path.name: digest(path) for path in
                              (ENGINE, OPS["RAY_CODE"], OPS["FACTOR_CODE"], OPS["POSITIVE_CODE"],
                               SCRIPTS/"tdcii_cov_eft.c", Path(OPS["blocked"].__file__))},
        "fine_gram_bundle_sha256": [row["bundle_sha256"] for row in gram["bands"]],
        **flags,
    }, baseline, bank, gram, previous


def chart(args, lib, native, reg, plan, bank, gram, previous):
    target = args.out / "chart"
    target.mkdir()
    original, _, _ = CORE["REF"]["history"](args.ordinal)
    theta = np.asarray(original["center"]["theta"])
    names, axes, probes, masses, q = CORE["build_model"](theta, original)
    stationary, weights = CORE["OLD"]["centered_stationary"](theta, bank)
    stationary_pin = CORE["array_pin"](stationary)
    dim = CORE["DIM"]
    require(names == plan["controls"]["hypotheses"] and axes.shape == (256, dim)
            and probes.shape == (24, dim) and masses.shape == (6, 256) and q.shape == (6, 4)
            and stationary_pin == previous["stationary_sha256"] and np.all(weights >= 0)
            and weights.tolist() == previous["represented_weights"],
            "The original stationary term, physical weights or endpoint model changed")
    combined = np.lib.format.open_memmap(target/"combined.npy", mode="w+", dtype=np.float64,
                                         shape=(3, dim, dim))
    rounded = stationary.copy()
    combined[0] = stationary
    combined[1:] = 0.
    for i, (row, moment) in enumerate(zip(gram["bands"], bank["moments"], strict=True)):
        raw_path = args.source / moment["file"]
        fine_path = args.gram / f"band-{i:02d}.npy"
        require(digest(raw_path) == row["stored_plane_sha256"]
                and digest(fine_path) == row["bundle_sha256"], "Fresh Gram changed during chart build")
        raw = np.load(raw_path, mmap_mode="r", allow_pickle=False)
        fine = np.load(fine_path, mmap_mode="r", allow_pickle=False)
        require(raw.shape == (dim, dim) and raw.dtype == np.float64
                and fine.shape == (3, dim, dim) and fine.dtype == np.float64,
                "Changed rounded or fine Gram representation")
        rounded += weights[i] * raw
        lib.tdcii_cov_dense_add(dim * dim, *combined, *fine, float(weights[i]))
    combined.flush()
    rounded = (rounded + rounded.T)*.5
    initial = CORE["DenseGaussian"].factor(rounded)
    scale = initial.scale
    anchor = initial.lower if args.side == "A" else CORE["blocked_factor"](
        rounded, scale, block_size=160)[0]
    arrays = {"rounded": rounded, "factor": anchor, "scale": scale, "axes": axes, "probes": probes,
              "masses": masses, "q": q, "weights": weights}
    for name, values in arrays.items():
        np.save(target / f"{name}.npy", values, allow_pickle=False)
    write(target / "chart.json", {
        "schema": "tdcii-v193-step065a-repaired-whitening-chart-v1",
        "center": reg["center"], "bank": reg["bank"], "dimension": dim,
        "thresholds": reg["thresholds"], "protocol_sha256": reg["protocol_sha256"],
        "registration_sha256": digest(args.out/"registration.json"), "runner_sha256": reg["runner_sha256"],
        "original_chart_receipt_sha256": reg["input_file_sha256"]["original_chart"],
        "fine_gram_sha256": reg["input_file_sha256"]["fine_gram"], "native": native,
        "bank_manifest_sha256": reg["input_file_sha256"]["bank"],
        "fine_gram_bundle_sha256": reg["fine_gram_bundle_sha256"], "stationary_sha256": stationary_pin,
        "factor_representation_sha256": CORE["array_pin"](anchor), "scale_sha256": CORE["array_pin"](scale),
        "array_sha256": {name: digest(target/f"{name}.npy") for name in (*arrays, "combined")},
        "model_names": names, "theta": theta.tolist(), **RAYS["paused_flags"](plan),
    })
    return anchor, scale, rounded, combined, stationary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "run"))
    parser.add_argument("--ordinal", type=int, required=True)
    parser.add_argument("--side", choices=("A", "B"), required=True)
    for name in ("source", "gram", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    args.stationary_proof = None
    reg, plan, bank, gram, previous = inputs(args)
    registration = args.out / "registration.json"
    if args.mode == "freeze":
        args.out.mkdir(parents=True)
        write(registration, reg)
    else:
        started = perf_counter()
        require(reg == read(registration), "Chart inputs differ from frozen registration")
        lib, native = RAYS["native_library"](args.out / "native.json")
        anchor, scale, rounded, combined, stationary = chart(args, lib, native, reg, plan, bank, gram, previous)
        factor = OPS["make_factor"](args, lib, native, plan, reg, anchor, scale, rounded, combined)
        del anchor, scale, rounded, combined
        OPS["make_dominance"](args, lib, plan, reg, stationary, factor)
        print(reg["center"], reg["bank"], f"chart ready after {perf_counter()-started:.2f} s", flush=True)


if __name__ == "__main__":
    main()
