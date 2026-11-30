#!/usr/bin/env python3
"""Check likelihood scaling and peak sensitivity on the expanded covariance grid."""

import argparse
import importlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from pilot_inputs import digest, read_json, require
from sgwb_diffusion.likelihoods.matched_gaussian import make_matched_gaussian

RUN = importlib.import_module("run-p3-6-injections")
FIT = RUN.FIT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    start = perf_counter()
    config = read_json(RUN.CONFIG)
    root = config["root_seed"]
    scale = read_json(args.scale / "verification.json")
    archive = args.scale / scale["artifact"]["name"]
    require(digest(archive) == scale["artifact"]["sha256"], "Wrong expanded cache")
    cache = FIT.read_npz(archive)
    handoff = FIT.read_npz(FIT.ROUTE / "p2.7-p3-handoff/p3-engineering-inputs.npz")
    cal = read_json(FIT.SHARED / "foreground-reweighting.json")
    tab = read_json(FIT.ROUTE.parent / "shared/p1.5-foreground-reweighting/verification.json")["calibrated_bands"]
    cal["catalogue_power"] = np.asarray([row["source_power"] for row in tab])
    opts = RUN.matched_options(cache, cal)
    f = cache["frequency_hz"]
    factor, h0 = float(handoff["likelihood_factor"]), float(handoff["hubble_s_inv"])
    theta = handoff["injection_code"]
    packed = {"frequency": f, **{f"tables/{key}": cache[key] for key in ("response", "acc_transfer", "oms_transfer")}}
    packed["data/obs_csd_star"] = np.zeros((len(cache["days_one_based"]), len(f), 3, 3), dtype=np.complex128)
    base = make_matched_gaussian(packed, factor, h0, **opts)
    covariance = np.asarray(base.covariance(theta))
    scale_block = np.max(np.abs(covariance), axis=(-1,-2), keepdims=True)
    normalized = covariance / scale_block
    chol = np.linalg.cholesky(normalized)
    dx = np.zeros(10)
    dx[-1] = 1e-4
    deriv = (np.asarray(base.covariance(theta + dx)) - np.asarray(base.covariance(theta - dx))) / (2 * dx[-1])
    derivative = np.linalg.solve(normalized, deriv / scale_block)
    info = np.trace(derivative @ derivative, axis1=-2, axis2=-1).real
    require(np.isfinite(info).all() and np.min(info) >= 0, "Invalid block Fisher diagnostic")
    old_bins = cache["original_band_indices"]
    rng = RUN.rng_for(root, 3, 0, 1)
    size = covariance.shape[:-1]
    z = (rng.normal(size=size) + 1j*rng.normal(size=size)) / np.sqrt(2)
    coeff = (np.einsum("dfij,dfj->dfi", chol, z) * np.sqrt(factor * scale_block[..., 0])).conj()
    packed["data/obs_csd_star"] = csd = RUN.left_csd(coeff)
    kernel = make_matched_gaussian(packed, factor, h0, **opts)
    t = perf_counter()
    baseline = float(kernel.loglike(theta))
    first = perf_counter() - t
    times = []
    for _ in range(5):
        tick = perf_counter()
        vals = [float(kernel.loglike(theta + (i % 3 - 1) * dx)) for i in range(64)]
        require(np.isfinite(vals).all(), "Nonfinite expanded likelihood")
        times.append(perf_counter() - tick)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    saved = out / "expanded-block-control.npz"
    np.savez_compressed(saved, observation_csd=csd, coefficients=coeff, frequency_hz=f,
                        per_block_conditional_fisher_log_fp=info)
    seed = int(RUN.rng_for(root, 3, 0, 10).integers(0, 2**32, dtype=np.uint32))
    row = FIT.run_fit(out, "expanded_control", seed, handoff,
                      ({"id": "expanded_control", "likelihood": "A-matched"}, "expanded-block-control",
                       kernel.loglike, baseline, csd),
                      {**config, "absolute_loglike_tolerance": read_json(FIT.CONFIG)["absolute_loglike_tolerance"]})
    data = {"status": "pass_expanded_block_control", "config_sha256": digest(RUN.CONFIG),
            "implementation_sha256": digest(Path(__file__)), "scale_archive_sha256": digest(archive),
            "generator": "independent proper complex blocks using the full expanded covariance at the injection",
            "coefficient_stream": [root,3,0,1], "archive_sha256": digest(saved),
            "block_shape": list(csd.shape), "first_call_seconds": first,
            "steady_calls_per_second": 64 / float(np.median(times)), "call_batch_seconds": times,
            "conditional_fisher_fixed_other_parameters": {
                "old_bins_same_eight_day_response": float(info[:,old_bins].sum()),
                "expanded_bins_same_eight_day_response": float(info.sum()),
                "fraction_from_above_injected_peak": float(info[:,f > 10**theta[-1]].sum() / info.sum()),
            }, "fit": row, "wall_seconds": perf_counter() - start}
    (out / "verification.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print("Expanded covariance block control passed", flush=True)


if __name__ == "__main__":
    main()
