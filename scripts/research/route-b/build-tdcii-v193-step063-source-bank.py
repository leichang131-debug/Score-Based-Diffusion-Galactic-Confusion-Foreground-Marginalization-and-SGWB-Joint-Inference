#!/usr/bin/env python3
"""Rebuild sparse, coherent source quadratures and the 06.2 foreground Gram."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np

S = Path("scripts/research/route-b")
CONFIG = Path("configs/research/route-b/v193-step063/protocol.json")
PHYSICAL_PARENT = S/"build-tdcii-v193-step0604-physical.py"
ACTIONS = Path("results/research/route-b/v193-step0602/population-forward/streamed-actions.npz")


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def relative(a, b):
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))


def write_bank(protocol, output):
    started = perf_counter()
    cfg = json.loads(protocol.read_text())
    for path, signature in cfg.get("pinned_repository_sha256", {}).items():
        require(digest(path) == signature, f"Frozen path changed: {path}")
    for path, signature in cfg.get("pinned_local_sha256", {}).items():
        require(digest(path) == signature, f"Frozen data changed: {path}")
    phase = cfg["foreground"]
    require(cfg["legacy_sampling"] == {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True}
            and cfg["held_out_physical_confirmation_opened"] is False, "Invalid experimental scope")
    parent = runpy.run_path(str(PHYSICAL_PARENT))
    ctx, reference, kernel, d, bins, small, ids, layout, _ = parent["layout_setup"]()
    ids_hash = sha256(np.ascontiguousarray(ids,dtype="<i8")).hexdigest()
    require(d == cfg["layout"]["full_real_dimension"] == 4740
            and list(bins[[0,-1]]) == cfg["layout"]["full_fft_bin_inclusive"]
            and np.array_equal(bins[small],cfg["layout"]["projection_fft_bins"])
            and ids_hash == phase["source_ids_sha256"] and len(ids) == phase["source_ids_count"]
            and layout["fft_samples"] == cfg["layout"]["fft_samples"],
            "Rebuilt foreground chart or source identity changed")
    output.mkdir(parents=True, exist_ok=False)
    batches_dir = output/"coefficients"
    batches_dir.mkdir()
    moments = np.zeros((len(kernel["populated_band_indices"]),d,d))
    roster = np.zeros(len(ids),dtype=np.uint8)
    with np.load(ACTIONS,allow_pickle=False) as archived:
        probes = archived["probes"]
        old_actions = archived["moments_by_band"]
    accumulated = np.zeros_like(old_actions)
    reference["coefficient_batches"].__globals__["DIM"] = d
    collection = []
    for j, (band,take,cols,pos,neg) in enumerate(
            reference["coefficient_batches"](ctx,kernel,np.arange(len(bins)))):
        require(not np.any(roster[take]) and len(take) == len(np.unique(take)),
                "Duplicate source in sparse coherent bank")
        roster[take] += 1
        cosine, sine = (reference["pack"](value).reshape(len(take),-1)
                        for value in (pos+neg,1j*(pos-neg)))
        require(cosine.shape == sine.shape == (len(take),len(cols))
                and np.isfinite(cosine).all() and np.isfinite(sine).all(),
                "Invalid coherent variance coefficients")
        moments[band][np.ix_(cols,cols)] += (cosine.T@cosine+sine.T@sine)/2
        vec = probes[:,cols]
        accumulated[band][:,cols] += ((vec@cosine.T)@cosine + (vec@sine.T)@sine)/2
        batch = Path("coefficients")/f"batch-{j:04d}.npz"
        np.savez(output/batch,columns=cols,source_rows=take,source_ids=ids[take],cosine=cosine,sine=sine)
        collection.append({"file":batch.as_posix(),"count":len(take),"band_index":int(band),
                           "sha256":digest(output/batch)})
    require(np.all(roster == 1), "Omitted source in coherent bank")
    subset = np.arange(d).reshape(2,len(bins),6)[:,small].ravel()
    checks = {
        "small_projected_moments_relative": relative(moments[:,subset[:,None],subset],kernel["band_covariance"]),
        "full_dense_vs_canonical_direct_actions_relative": relative(moments@probes.T, accumulated.transpose(0,2,1)),
        "full_direct_vs_prior_operator_relative": relative(accumulated,old_actions),
    }
    tol = cfg["acceptance"]["moment_and_tensor_relative_max"]
    require(max(checks.values()) <= tol, "Foreground bank failed frozen moment closure")
    entries = []
    for band, array in enumerate(moments):
        name = f"foreground-{band:02d}.npy"
        np.save(output/name,array)
        entries.append({"file":name,"band_index":band,"catalogue_band_index":int(kernel["populated_band_indices"][band]),
                        "sha256":digest(output/name)})
    np.save(output/"source-ids.npy",ids)
    receipt = {
        "protocol_sha256":digest(protocol),
        "script_sha256":digest(Path(__file__)),
        "physical_parent_sha256":digest(PHYSICAL_PARENT),
        "source_count":len(ids),
        "source_ids_sha256":ids_hash,
        "source_ids_file":{"file":"source-ids.npy","sha256":digest(output/"source-ids.npy")},
        "phase_epoch_tcb_s":phase["phase_epoch_tcb_s"],
        "matrix_dimension":d,
        "frequency_bins":bins.tolist(),
        "moments":entries,
        "coefficient_files":collection,
        "moment_witness":checks,
        "passed":True,
        "wall_seconds":perf_counter()-started,
    }
    to = output/"source-bank.json"
    with to.open("x") as stream:
        json.dump(receipt,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print(f"06.3 source bank: {len(ids)} rows, {len(collection)} batches, {receipt['wall_seconds']:.1f} s",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=CONFIG)
    parser.add_argument("--out",type=Path,required=True)
    opts = parser.parse_args()
    write_bank(opts.protocol,opts.out)


if __name__ == "__main__":
    main()
