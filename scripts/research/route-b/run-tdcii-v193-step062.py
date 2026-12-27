#!/usr/bin/env python3
"""Evaluate all frozen 06.2 selectors, parameter pairs and Gaussian solvers."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import resource
import runpy
import sys
from time import perf_counter

import numpy as np

from sgwb_diffusion.likelihoods.tdcii_shared_gaussian import solve_shared

from tdcii_v193_step062_gaussian import (
    DenseGaussian, ExactHannGaussian, Radius128Gaussian, algebra_probes,
    fixed_hann_layout, independent_lu_parts, native_algebra_probes,
)


CONFIG = Path("configs/research/route-b/v193-step062/protocol.json")
R = Path("results/research/route-b/v193-step062")
METHODS = ("dense", "dense_lu", "radius128", "hann_exact", "matched")


def read(path):
    return json.loads(Path(path).read_text())


def file_sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def hash_array(array, dtype="<f8"):
    return sha256(np.ascontiguousarray(array,dtype=dtype)).hexdigest()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def raw_xyz_logpdf(dimension, quad, logdet):
    return (dimension//3)*np.log(6.) - .5*(dimension*np.log(2*np.pi) + logdet + quad)


def packed_indices(full, bins):
    found = np.searchsorted(full,bins)
    np.testing.assert_array_equal(full[found], bins)
    return np.arange(12*len(full)).reshape(2,len(full),6)[:,found].ravel()


def subset(covariance, indices):
    return covariance if len(indices) == len(covariance) else covariance[np.ix_(indices,indices)]


def matched_parts(blocks, observations):
    """Evaluate the historical A-matched law in precisely the selected chart."""
    d = observations.shape[0]
    frames = blocks.reshape(-1,6,6)
    values = observations.reshape(len(frames),6,-1)
    q = np.zeros(observations.shape[-1])
    determinant = 0.
    for frame, data in zip(frames, values, strict=True):
        model = DenseGaussian.factor(frame)
        q += model.quad(data)
        determinant += model.logdet
    check(6*len(frames)==d,"A-matched lost observation coordinates")
    return q, determinant


def make_inputs(protocol, receipt, bank):
    cfg = read(protocol)
    entry = read(receipt)
    physical = read(bank/"covariance-bank.json")
    check(entry["passed"] and file_sha(protocol) == physical["protocol_sha256"]
          and file_sha(receipt) == physical["input_freeze_sha256"], "Frozen physical bank changed")
    for path, digest in cfg["pinned_repository_sha256"].items():
        check(file_sha(path) == digest, f"Frozen tracked input changed: {path}")
    panel = cfg["panel"]
    theta = np.vstack((panel["theta"],[row["theta"] for row in panel["additional_diagnostics"]]))
    check(len(physical["nodes"]) == len(theta), "Incomplete physical bank")
    paths = []
    for i,row in enumerate(physical["nodes"]):
        path = bank/row["file"]
        check(row["index"] == i and row["theta"] == theta[i].tolist() and file_sha(path) == row["sha256"],
              f"Changed input covariance node {i}")
        paths.append(path)
    input_cfg = cfg["inputs"]
    with np.load(input_cfg["historical_g"]["archive"],allow_pickle=False) as history:
        G = history["G_observations"]
        np.testing.assert_array_equal(theta[:26],history["theta"])
    with np.load(input_cfg["disclosed_gp"]["archive"],allow_pickle=False) as disclosed:
        pair = disclosed["new_gp_paired_observations"]
    with np.load(input_cfg["matched_baseline"]["archive"],allow_pickle=False) as original:
        np.testing.assert_array_equal(original["theta"],theta[:26])
        matched = original["blocks"][:,input_cfg["matched_baseline"]["candidate_index"]]
    observations = np.vstack((G,pair))
    check(observations.shape == (66,4740) and matched.shape == (26,2,395,6,6)
          and entry["observations_sha256"] == hash_array(observations)
          and entry["protocol_sha256"] == file_sha(protocol),
          "Historical G and disclosed G/P denominator differs")
    return cfg, theta, paths, observations, matched


def analytic_grid(paths, indices, fitted, observations, near, steps):
    """Roll up exact-equivalent Gaussian score and curvature from covariance stencils."""
    center = subset(np.load(paths[0],mmap_mode="r",allow_pickle=False), indices)
    z = fitted.whiten(observations)
    score, curve = [], []
    for direction in near:
        first, second = [], []
        for (a,b),h in zip(direction[-2:],steps[-2:],strict=True):
            lower = subset(np.load(paths[a],mmap_mode="r",allow_pickle=False),indices)
            upper = subset(np.load(paths[b],mmap_mode="r",allow_pickle=False),indices)
            first.append(fitted.whiten(fitted.whiten((upper-lower)/(2*h)).T).T)
            two = ((upper-center)+(lower-center))/h**2
            second.append(fitted.whiten(fitted.whiten(two).T).T)
        d1 = (4*first[1]-first[0])/3
        d2 = (4*second[1]-second[0])/3
        change = d1 @ z
        score.append(.5*(np.sum(z*change,axis=0)-np.trace(d1)))
        curve.append(.5*(np.sum(z*(d2@z),axis=0)-2*np.sum(change*change,axis=0)
                         +np.sum(d1*d1)-np.trace(d2)))
    return np.array(score), np.array(curve)


def numeric_witness(model, dense, matrix, probes, diagnostic):
    raw = diagnostic(model,dense,matrix,probes)
    return {
        "white_roundtrip":raw["whitening_roundtrip_relative"],
        "white_adjoint":raw["whitening_adjoint_relative"],
        "white_true_congruence":raw["true_white_congruence_relative"],
        "white_represented_congruence":raw["represented_white_congruence_relative"],
        "solve_residual":raw["true_solve_residual_relative"],
        "solve_represented_residual":raw["represented_solve_residual_relative"],
    }


def run(protocol, receipt, bank, output):
    start = perf_counter()
    cfg, theta, paths, observations, matched = make_inputs(protocol, receipt, bank)
    output.mkdir(parents=True, exist_ok=False)
    layout_cfg = cfg["layout"]
    panel = cfg["panel"]
    near = np.asarray(panel["near"])
    steps = np.asarray(panel["steps"])
    bins_all = np.arange(87,482)
    leaves = 32
    specs = {window["id"]:np.asarray(window["fft_bins"])
             for level in cfg["ladders"] for window in level["windows"]}
    selectors = {key:packed_indices(bins_all,bins) for key,bins in specs.items()}
    layouts = {key:fixed_hann_layout(layout_cfg["fft_samples"],bins) for key,bins in specs.items()}
    probe_plan = cfg["action_and_whitening_probes"]
    probe_rng = np.random.Generator(np.random.PCG64(
        np.random.SeedSequence([probe_plan["root"],probe_plan["role"]])))
    native_probes = probe_rng.standard_normal((4740,probe_plan["count"]))
    full_probes = np.empty_like(native_probes)
    full_probes[layouts["f395-0"].permutation] = native_probes
    relative_impl = runpy.run_path("scripts/research/route-b/build-tdcii-v193-step0604-physical.py")["relative_density"]
    centers = {}
    reference = np.load(paths[0],allow_pickle=False,mmap_mode="r")
    for key,idx in selectors.items():
        block = subset(reference,idx)
        fitted = DenseGaussian.factor(block)
        centers[key] = block,fitted,fitted.whiten(observations[:,idx].T)
    arrays = {
        "theta":theta,"near":near,"far":np.asarray(panel["far"]),
        "directions":np.asarray(panel["directions"]), "steps":steps,
        "pair_indices":np.asarray(panel["pairs"]), "pair_is_near":np.asarray(panel["pair_is_near"]),
    }
    rows = {(key,method):[] for key in specs for method in METHODS}
    details, failures = [], []
    completed = {key:[] for key in specs}
    for i,path in enumerate(paths):
        begin = perf_counter()
        covariance = np.load(path,mmap_mode="r",allow_pickle=False)
        for key,bins in specs.items():
            indices = selectors[key]
            y = observations[:,indices].T
            matrix = subset(covariance,indices)
            dimension = len(indices)
            probes = full_probes[indices]
            mark = perf_counter()
            dense = DenseGaussian.factor(matrix)
            factor_time = perf_counter()-mark
            mark = perf_counter()
            q = dense.quad(y)
            record = numeric_witness(dense,dense,matrix,probes,algebra_probes)
            native = numeric_witness(dense,dense,matrix,probes,
                                     lambda model,_,c,e: native_algebra_probes(model,c,e))
            record.update(("native_"+field,value) for field,value in native.items())
            if i < 26:
                center, chart, center_y = centers[key]
                if i:
                    delta = chart.whiten(chart.whiten(matrix-center).T).T
                    rc,rl = relative_impl(delta,center_y)
                else:
                    rc,rl = np.zeros(y.shape[1]),np.zeros(y.shape[1])
                record.update(relative_cholesky=rc, relative_lu=rl)
            rows[key,"dense"].append(dict(quad=q,logdet=dense.logdet,logpdf=raw_xyz_logpdf(dimension,q,dense.logdet),
                                          factor_seconds=factor_time, action_seconds=perf_counter()-mark,**record))
            mark = perf_counter()
            q, logdet = independent_lu_parts(matrix,y)
            rows[key,"dense_lu"].append(dict(quad=q,logdet=logdet,logpdf=raw_xyz_logpdf(dimension,q,logdet),
                                             factor_and_action_seconds=perf_counter()-mark))
            for name, factor in (
                    ("radius128",lambda: Radius128Gaussian.factor(matrix,bins)),
                    ("hann_exact",lambda: ExactHannGaussian.factor(layouts[key],matrix,leaf_width=leaves,rank=None))):
                mark = perf_counter()
                try:
                    fitted = factor()
                except np.linalg.LinAlgError as error:
                    if name != "radius128":
                        raise
                    completed[key].append(False)
                    failures.append({"method":name,"window":key,"node":i,"reason":str(error)})
                    rows[key,name].append({})
                    continue
                if name == "radius128":
                    completed[key].append(True)
                factor_time = perf_counter()-mark
                mark = perf_counter()
                if name == "hann_exact":
                    exact_shared = solve_shared(fitted,y,dense.unwhiten(probes),raw_xyz_measure=True)
                    q = np.square(exact_shared.observation_white).sum(axis=0)
                    normalized = raw_xyz_logpdf(dimension,q,fitted.logdet)
                    corrected = exact_shared.corrected_logpdf(0.)
                    zero = float(np.max(np.abs(corrected-normalized)))
                    check(zero <= 1e-7 and np.array_equal(corrected,exact_shared.gaussian_logpdf),
                          f"{key}: unit likelihood correction changed the Gaussian density")
                else:
                    q = fitted.quad(y)
                    zero = None
                record = numeric_witness(fitted,dense,matrix,probes,algebra_probes)
                if zero is not None:
                    record["zero_correction_abs_nat"] = zero
                native = numeric_witness(fitted,dense,matrix,probes,
                                         lambda model,_,c,e: native_algebra_probes(model,c,e))
                record.update(("native_"+field,value) for field,value in native.items())
                rows[key,name].append(dict(quad=q,logdet=fitted.logdet,
                                           logpdf=raw_xyz_logpdf(dimension,q,fitted.logdet),
                                           factor_seconds=factor_time, action_seconds=perf_counter()-mark,**record))
            if i < 26:
                mark = perf_counter()
                q, logdet = matched_parts(matched[i][:,bins-87],y)
                rows[key,"matched"].append(dict(quad=q,logdet=logdet,logpdf=raw_xyz_logpdf(dimension,q,logdet),
                                                factor_and_action_seconds=perf_counter()-mark))
        details.append({"index":i,"total_seconds":perf_counter()-begin})
        print(f"06.2 node {i+1}/{len(theta)}: {len(specs)} selectors and joint full band complete "
              f"({details[-1]['total_seconds']:.2f}s)",flush=True)

    for (key,method),values in rows.items():
        template = next((r for r in values if r),None)
        if template is None:
            template = {field:np.nan for field in ("logdet","factor_seconds","action_seconds")}
            template.update(quad=np.full(66,np.nan), logpdf=np.full(66,np.nan))
        for field,sample in template.items():
            absent = np.full_like(sample,np.nan,dtype=np.float64)
            data = [row.get(field,absent) for row in values if field not in
                    ("relative_cholesky","relative_lu") or field in row]
            arrays[f"{key}__{method}__{field}"] = np.stack(data)
    for key,values in completed.items():
        arrays[f"{key}__radius128__completed"] = np.asarray(values,dtype=bool)
    for key, indices in selectors.items():
        center = subset(np.load(paths[0],mmap_mode="r",allow_pickle=False),indices)
        model = DenseGaussian.factor(center)
        analytic_score, analytic_curvature = analytic_grid(paths,indices,model,observations[:,indices].T,near,steps)
        arrays[f"{key}__dense__analytic_score"] = analytic_score
        arrays[f"{key}__dense__analytic_curvature"] = analytic_curvature
    witness = output/"solver-witness.npz"
    np.savez_compressed(witness,**arrays)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    execution = {
        "protocol_sha256":file_sha(protocol), "input_freeze_sha256":file_sha(receipt),
        "solver_witness_sha256":file_sha(witness), "runner_sha256":file_sha(__file__),
        "gaussian_helper_sha256":file_sha(Path(__file__).with_name("tdcii_v193_step062_gaussian.py")),
        "covariance_bank_sha256":file_sha(bank/"covariance-bank.json"),
        "original_observations_sha256":hash_array(observations),
        "observation_count":66, "registered_pair_node_count":26, "additional_node_count":len(theta)-26,
        "methods":list(METHODS), "numeric_dtype":"float64", "normalized_raw_xyz_density":True,
        "operators_built_from_whole_window_covariance":True,
        "fft_windows":{key:{"fft_bins":bins.tolist(),"dimension":len(selectors[key]),
                            "packed_indices_sha256":hash_array(selectors[key],"<i8"),
                            "hann_window_fingerprint":layouts[key].window.fingerprint}
                       for key,bins in specs.items()},
        "algebra_probe_count":probe_plan["count"],
        "algebra_probe_seed":probe_plan["root"], "algebra_probe_role":probe_plan["role"],
        "algebra_probes_packed_sha256":hash_array(full_probes), "radius128_failures":failures,
        "per_node_timings":details,"wall_seconds":perf_counter()-start,
        "peak_rss_bytes":rss*(1 if sys.platform=="darwin" else 1024),
        "legacy_sampling":cfg["legacy_sampling"],"held_out_physical_confirmation_opened":False,
    }
    (output/"execution.json").write_text(json.dumps(execution,indent=2,allow_nan=False)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=CONFIG)
    parser.add_argument("--freeze-receipt",type=Path,default=R/"input-freeze.json")
    parser.add_argument("--bank",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    run(args.protocol,args.freeze_receipt,args.bank,args.out)


if __name__=="__main__":
    main()
