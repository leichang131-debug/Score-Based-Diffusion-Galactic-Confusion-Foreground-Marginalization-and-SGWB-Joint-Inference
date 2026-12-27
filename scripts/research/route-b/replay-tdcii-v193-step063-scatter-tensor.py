#!/usr/bin/env python3
"""Independently materialize the complete 60D whitened fourth tensor norm."""
from argparse import ArgumentParser
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular

from tdcii_explicit_tensor import build_caches, compare_tensors
from tdcii_v193_step062_gaussian import DenseGaussian


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def relative(value,reference):
    return float(abs(value-reference)/max(abs(reference),np.finfo(float).tiny))


def run(protocol, source, dense, output):
    start = perf_counter()
    cfg = read(protocol)
    dense_path, source_path = dense/"covariance-bank.json", source/"source-bank.json"
    bank, roster = read(dense_path), read(source_path)
    if bank["protocol_sha256"] != digest(protocol) or bank["foreground_moments_receipt_sha256"] != digest(source_path):
        raise ValueError("Wrong analytical replay input banks")
    bins = np.asarray(cfg["layout"]["projection_fft_bins"])
    indices = np.arange(4740).reshape(2,395,6)[:,bins-87].ravel()
    position = np.full(4740,-1,dtype=np.int64)
    position[indices] = np.arange(len(indices))
    blocks = []
    for row in roster["coefficient_files"]:
        src = source/row["file"]
        if digest(src) != row["sha256"]:
            raise ValueError(f"Source batch changed: {src}")
        with np.load(src,allow_pickle=False) as data:
            mapped = position[data["columns"]]
            keep = mapped>=0
            if keep.any():
                blocks.append((row["band_index"],mapped[keep],
                               data["cosine"][:,keep],data["sine"][:,keep]))
    n_sources = sum(len(x[2]) for x in blocks)
    physical = build_caches(blocks,())
    values = []
    for node in bank["nodes"]:
        begin = perf_counter()
        path = dense/node["file"]
        if digest(path) != node["sha256"]:
            raise ValueError(f"Dense covariance changed: {path}")
        matrix = np.load(path,allow_pickle=False,mmap_mode="r")[np.ix_(indices,indices)]
        model = DenseGaussian.factor(matrix)
        transform = solve_triangular(model.lower,np.eye(len(indices)),lower=True)/model.scale[None,:]
        # compare_tensors takes a row-coordinate transform.
        amp = np.sqrt(node["foreground_band_weights"])
        stats = compare_tensors(physical,transform.T,amp,np.eye(len(indices))[:8])
        phase_mixed = float(np.linalg.norm(stats["K_ref"]-stats["K_E"])/np.linalg.norm(stats["K_ref"]))
        exact_norm, phase_norm = np.sqrt([stats["norm_ref_squared"],stats["norm_E_squared"]])
        norm_error = relative(phase_norm,exact_norm)
        closure = float(np.sqrt(stats["full_error_squared"])/exact_norm)
        vals = {
            "id":node["id"], "theta":node["theta"], "matrix_sha256":node["sha256"],
            "full_frobenius":float(exact_norm),"full_frobenius_independent_phase":float(phase_norm),
            "full_H":stats["H_ref"],"full_H_independent_phase":stats["H_E"],
            "full_tensor_phase_relative_error":closure,
            "full_norm_phase_relative_error":norm_error,
            "mixed_coordinate_matrix_relative_error":phase_mixed,"seconds":perf_counter()-begin,
        }
        values.append(vals)
        print(f"{node['id']}: complete 60D tensor Frobenius {exact_norm:.8g}; error {closure:.3g}",flush=True)
    limit = cfg["acceptance"]["moment_and_tensor_relative_max"]
    outcome = {
        "stage":"06.3 supplemental exact 60D complete tensor Frobenius independent calculation",
        "protocol_sha256":digest(protocol), "source_bank_sha256":digest(source_path),
        "covariance_bank_sha256":digest(dense_path),"verifier_sha256":digest(Path(__file__)),
        "source_rows_intersecting_five_scatter":n_sources,"centers":values,"wall_seconds":perf_counter()-start,
        "passed":all(max(row["full_tensor_phase_relative_error"],row["full_norm_phase_relative_error"],
                         row["mixed_coordinate_matrix_relative_error"])<=limit for row in values),
        "legacy_sampling":cfg["legacy_sampling"],"held_out_physical_confirmation_opened":False,
    }
    with output.open("x") as stream:
        json.dump(outcome,stream,indent=2,allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=Path("configs/research/route-b/v193-step063/protocol.json"))
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--dense",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    opt = parser.parse_args()
    run(opt.protocol,opt.source,opt.dense,opt.out)
