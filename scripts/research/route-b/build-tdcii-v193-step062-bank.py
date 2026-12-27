#!/usr/bin/env python3
"""Build the full dense covariance bank behind the 06.2 physical comparisons."""

import argparse
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import resource
import runpy
import sys
from time import perf_counter

import numpy as np

from sgwb_diffusion.likelihoods.tdcii_stationary_spectrum import stationary_component_psds
from sgwb_diffusion.physics.foreground import target_band_power


CONFIG = Path("configs/research/route-b/v193-step062/protocol.json")
RESULTS = Path("results/research/route-b/v193-step062")
SPECTRA = Path("results/research/route-b/v193-step0603/spectral-tables.npz")
PARENT = Path("scripts/research/route-b/build-tdcii-v193-step0604-physical.py")


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def points(cfg):
    return np.vstack((np.asarray(cfg["panel"]["theta"], dtype=np.float64),
                       [row["theta"] for row in cfg["panel"]["additional_diagnostics"]]))


def build(protocol, receipt, output):
    started = perf_counter()
    cfg = read(protocol)
    freeze = read(receipt)
    require(freeze["passed"] and digest(protocol) in (
        freeze.get("protocol_sha256"), freeze.get("frozen_protocol_sha256")),
        "Missing the 06.2 input freeze")
    for path, expected in {**cfg["pinned_repository_sha256"], **cfg["pinned_local_sha256"]}.items():
        require(digest(path) == expected, f"Changed frozen input: {path}")
    require(cfg["legacy_sampling"] == {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True}
            and cfg.get("held_out_physical_confirmation_opened", False) is False, "Invalid experimental scope")
    source = runpy.run_path(str(PARENT))
    context, old, kernel, dim, bins, positions, ids, layout, reference = source["layout_setup"]()
    require(dim == 4740 and len(ids) == 218547 and np.array_equal(bins,np.arange(87,482)),
            "Changed registered full real chart")
    moments, _, moment_witness = source["coherent_moments"](context, old, kernel, dim, positions, ids)
    print(f"Frozen whole-window coherent moments rebuilt, {perf_counter()-started:.1f}s", flush=True)
    spectra = source["load"](SPECTRA)
    theta = points(cfg)
    h = spectra["hubble_si"].item()
    ratios = target_band_power(kernel["band_edges_hz"], theta[:,2:6], h,
                               kernel["reference_frequency_hz"].item(),
                               order=kernel["quadrature_order"].item())
    ratios = ratios[:,kernel["populated_band_indices"]] / kernel["uncut_catalogue_power"]
    nraw, nfft, dt = (layout[k] for k in ("raw_samples_per_day", "fft_samples", "cadence_s"))
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for index, (point, ratio) in enumerate(zip(theta, ratios, strict=True)):
        begin = perf_counter()
        components = stationary_component_psds(spectra, point, h)
        stationary = sum(components.values()).conj() / (2*dt)
        require(not np.any(stationary[[0,-1]]), "Frozen stationary DC or Nyquist changed")
        covariance = reference["dense_band_periodic"](stationary,nraw,nfft,bins)
        covariance += np.einsum("b,bij->ij",ratio,moments)
        covariance = (covariance+covariance.T)*.5
        require(np.isfinite(covariance).all() and np.all(covariance.diagonal()>0),
                f"Invalid physical covariance at node {index}")
        path = output/f"cov-{index:02d}.npy"
        source["save_matrix"](path, covariance)
        rows.append({"file":path.name, "sha256":digest(path), "index":index, "theta":point.tolist(),
                     "wall_seconds":perf_counter()-begin})
        print(f"D covariance {index+1}/{len(theta)} built ({perf_counter()-begin:.1f}s)",flush=True)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    bank = {
        "protocol_sha256":digest(protocol), "input_freeze_sha256":digest(receipt),
        "parent_physical_builder_sha256":digest(PARENT), "source_count":len(ids),
        "source_ids_sha256":sha256(np.ascontiguousarray(ids,dtype="<i8")).hexdigest(),
        "moment_witness":moment_witness, "matrix_dimension":4740, "nodes":rows,
        "threads":{key:os.environ.get(key) for key in ("VECLIB_MAXIMUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS")},
        "representation":"Raw packed stable XYZ; original full finite-window physical covariance",
        "wall_seconds":perf_counter()-started, "peak_rss_bytes":rss*(1 if sys.platform=="darwin" else 1024),
        "legacy_sampling":cfg["legacy_sampling"], "held_out_physical_confirmation_opened":False,
    }
    (output/"covariance-bank.json").write_text(json.dumps(bank,indent=2,allow_nan=False)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=CONFIG)
    parser.add_argument("--freeze-receipt",type=Path,default=RESULTS/"input-freeze.json")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    build(args.protocol,args.freeze_receipt,args.out)


if __name__=="__main__":
    main()
