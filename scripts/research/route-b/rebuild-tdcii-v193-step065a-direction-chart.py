#!/usr/bin/env python3
"""Recreate and pin the frozen a-012/A covariance chart for high precision checks."""

import argparse
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np

SCRIPTS = Path("scripts/research/route-b")
CONFIG = Path("configs/research/route-b/v193-step065a/high-precision-direction-controls.json")
RESULTS = Path("results/research/route-b")
PREV = RESULTS / "v193-step065a-legacy-fine-gram"
OLD = RESULTS / "v193-step065a-direct-ray-recovery"
RAYS = runpy.run_path(str(SCRIPTS / "replay-tdcii-v193-step065a-direct-rays.py"))
CORE = RAYS["CORE"]
digest, read, require, write = (CORE[k] for k in ("digest", "read", "require", "write"))
TOTAL, BUDGET = 1e-10, 2e-11


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "gram", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    started = perf_counter()
    plan = read(CONFIG)
    require(plan["schema"] == "tdcii-v193-step065a-high-precision-direction-controls-v1"
            and plan["center"] == "a-012" and plan["bank"] == "A"
            and plan["thresholds"] == {"total_relative": TOTAL, "whitening_relative": BUDGET}
            and not plan["new_observation_draws"] and not plan["original_sha256_gate_passed"]
            and not plan["held_out_physical_confirmation_opened"] and not plan["formal_52_started"]
            and all(digest(Path(f)) == sha for f, sha in plan["pinned_files"].items()),
            "Changed frozen plan or input")
    args.out.mkdir(parents=True, exist_ok=False)
    gram = read(args.gram / "receipt.json")
    archived = read(PREV / "fine-gram-a.json")
    require(all(gram[key] == archived[key] for key in archived if key not in
                ("native", "elapsed_seconds", "registration_sha256"))
            and gram["native"]["c_source_sha256"] == archived["native"]["c_source_sha256"],
            "Recreated Gram differs from the seven archived bundles")
    source = read(args.source / "source-bank.json")
    require(digest(args.source / "source-bank.json") == gram["bank_manifest_sha256"]
            and source["source_count"] == 218547 and len(source["coefficient_files"]) == 720
            and source["stable_response_copy"] == "A", "Changed registered source bank")
    previous = read(OLD / "priority-a-012-A.json")
    history, _, _ = CORE["REF"]["history"](12)
    theta = np.asarray(history["center"]["theta"])
    names, axes, probes, masses, q = CORE["build_model"](theta, history)
    stationary, weights = CORE["OLD"]["centered_stationary"](theta, source)
    dim = CORE["DIM"]
    rounded = stationary.copy()
    compensated = np.lib.format.open_memmap(args.out / "combined.npy", mode="w+",
                                            dtype=np.float64, shape=(3, dim, dim))
    compensated[0] = stationary
    compensated[1:] = 0.
    lib, native = RAYS["native_library"](args.out / "chart.json")
    for band, row in enumerate(gram["bands"]):
        plane = args.source / source["moments"][band]["file"]
        fine = args.gram / f"band-{band:02d}.npy"
        require(digest(plane) == row["stored_plane_sha256"]
                and digest(fine) == row["bundle_sha256"], "Changed Gram bundle")
        rounded += weights[band] * np.load(plane, mmap_mode="r")
        lib.tdcii_cov_dense_add(dim * dim, *compensated, *np.load(fine, mmap_mode="r"),
                                float(weights[band]))
    compensated.flush()
    rounded = (rounded + rounded.T) * .5
    factor = CORE["DenseGaussian"].factor(rounded)
    require(CORE["array_pin"](stationary) == previous["stationary_sha256"]
            and weights.tolist() == previous["represented_weights"]
            and CORE["array_pin"](factor.lower) == previous["banks"]["A"]["factor_representation_sha256"]
            and CORE["array_pin"](factor.scale) == previous["banks"]["A"]["scale_sha256"],
            "Changed original represented factor")
    arrays = {"rounded": rounded, "factor": factor.lower, "scale": factor.scale,
              "probes": probes, "axes": axes, "weights": weights, "masses": masses, "q": q}
    for name, values in arrays.items():
        np.save(args.out / f"{name}.npy", values, allow_pickle=False)
    files = {name: digest(args.out / f"{name}.npy") for name in (*arrays, "combined")}
    write(args.out / "chart.json", {
        "schema": "tdcii-v193-step065a-a012-frozen-chart-v1", "center": "a-012", "bank": "A",
        "protocol_sha256": digest(CONFIG), "runner_sha256": digest(Path(__file__)),
        "fine_gram_sha256": digest(args.gram / "receipt.json"),
        "archived_fine_gram_sha256": digest(PREV / "fine-gram-a.json"),
        "fine_gram_bundle_sha256": [b["bundle_sha256"] for b in gram["bands"]],
        "bank_manifest_sha256": gram["bank_manifest_sha256"],
        "stationary_sha256": CORE["array_pin"](stationary),
        "factor_representation_sha256": CORE["array_pin"](factor.lower),
        "scale_sha256": CORE["array_pin"](factor.scale), "native": native,
        "array_sha256": files, "model_names": names, "theta": theta.tolist(),
        "original_total_relative_gate": TOTAL, "original_whitening_allocation": BUDGET,
        **RAYS["paused_flags"](plan), "wall_seconds": perf_counter() - started,
    })
    print("Verified chart, factor and all seven Gram bundles", flush=True)


if __name__ == "__main__":
    main()
