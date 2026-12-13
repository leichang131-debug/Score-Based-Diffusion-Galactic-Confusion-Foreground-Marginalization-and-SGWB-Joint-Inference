#!/usr/bin/env python3
"""Verify LC5 archived identities and independently recover scale metrics."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
RESULTS = ROOT / "results/research/route-b/p66-tdcii-lc5"
CONFIG = ROOT / "configs/research/route-b/tdcii-p66-lc5.json"
DRIVER = ROOT / "scripts/research/route-b/audit-tdcii-p66-lc5.py"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def main():
    cfg = read(CONFIG)
    reports = {stage: read(RESULTS/f"{stage}.json") for stage in
               ("registration","generator","model-moments","attribution","scale")}
    for name, receipt in reports.items():
        check(receipt["config_sha256"]==sha(CONFIG),name+" config")
        check(receipt["code_sha256"]==sha(DRIVER),name+" runner")
        check(receipt["registration_sha256"]==sha(RESULTS/"protocol.md"),name+" protocol")
        check(receipt["resources"]["wall_seconds"]<=cfg["budget"]["stage_seconds"],name+" time")
        check(receipt["resources"]["peak_rss_bytes"]<=cfg["budget"]["peak_rss_gib"]*1024**3,name+" memory")
    reg = reports["registration"]
    check(reg["sampling_paused"] and not reg["locked_test_opened"],"scope")
    ns = {reg["diagnostic"]["namespace"],reg["reserved"]["namespace"]}
    check(len(ns)==2 and not ns.intersection(reg["historical_namespaces"]),"random namespaces")
    theta = np.asarray(reg["center_and_stencils"])
    parts = [RESULTS/name for name in ("diagnostic.npz","new-models.npz","scale-loglike.npz")]
    for part, stage, key in zip(parts,("generator","model-moments","scale"),
                               ("states_sha256","archive_sha256","likelihood_archive_sha256"),strict=True):
        check(sha(part)==reports[stage][key],part.name)
    with np.load(parts[0],allow_pickle=False) as p, np.load(parts[1],allow_pickle=False) as m:
        np.testing.assert_array_equal(theta,p["theta"])
        np.testing.assert_array_equal(theta,m["theta"])
        y = p["states"]
        check(y.shape==(2,cfg["diagnostic"]["count"],4740),"state shape")
        hashes = [hashlib.sha256(v.tobytes()).hexdigest() for v in y.reshape(-1,4740)]
        check(len(set(hashes))==128 and hashes==reports["generator"]["realization_value_hashes"],"draws")
        check(np.isfinite(m["cov"]).all() and m["cov"].shape==(13,5,60,60),"projected model")
        check(reports["attribution"]["inputs"]["diagnostic.npz"]==sha(parts[0]) and
              reports["attribution"]["inputs"]["new-models.npz"]==sha(parts[1]),"attribution provenance")
        direct = m["a_blocks"][:,:,cfg["probes"]].reshape(13,10,6,6)
        marginal = m["cov"][:,0]
        scale = np.sqrt(direct.diagonal(axis1=-2,axis2=-1))
        ids = np.arange(60).reshape(10,6)
        adapter_error = float(np.max(np.abs((direct-marginal[:,ids[:,:,None],ids[:,None,:]])/
                                             scale[:,:,:,None]/scale[:,:,None,:])))
        check(adapter_error<=cfg["thresholds"]["normalized_operator_abs"],"packed adapter")
    th = cfg["thresholds"]
    check(max(reports["generator"]["checks"].values())<=th["moment_peak_relative"],"projector")
    expected_bands = {(int(width),s) for width,starts in cfg["band_slices"].items() for s in starts}
    report = reports["scale"]
    check({(r["width"],r["start"]) for r in report["bands"]}==expected_bands,"band ladder")
    numeric_flags, expected_arrays, passes = [], set(), []
    with np.load(parts[2],allow_pickle=False) as p:
        for r in report["bands"]:
            width, start = r["width"],r["start"]
            prefix = f"w{width}_s{start}_"
            dense = p[prefix+"dense"]
            expected_arrays.add(prefix+"dense")
            check(dense.shape==(13,2,64) and np.isfinite(dense).all(),"dense shape")
            oracle = r["checks"]["dense"]
            numeric = (oracle["absolute_logpdf_error_nat"]<=th["normalized_logpdf_abs_nat"]
                       and oracle["solve_residual_max"]<=th["normalized_operator_abs"]
                       and oracle["score_step_max"]<=th["step_nat_per_u"]
                       and oracle["min_scaled_cholesky_diagonal"]>0)
            check(numeric==oracle["numerical_checks_pass"],"dense gate")
            numeric_flags.append(numeric)
            for label, stats in r["checks"].items():
                if label=="dense":
                    continue
                if not stats["positive_definite"]:
                    check(len(stats["failed"])>0 and prefix+label not in p,"failed candidate data")
                    continue
                expected_arrays.add(prefix+label)
                residual = p[prefix+label]-dense
                pairs = np.stack([residual[i]-residual[j] for i in range(len(residual)) for j in range(i)])
                rmse = np.sqrt(np.mean(pairs*pairs,axis=(0,2)))
                np.testing.assert_allclose(rmse,stats["pair_rmse"],atol=1e-8,rtol=1e-10)
                np.testing.assert_allclose(np.max(np.abs(pairs),axis=(0,2)),stats["pair_max"],atol=1e-8,rtol=1e-10)
                check(bool(rmse[0]<=stats["gaussian_control_limit"])==stats["gaussian_pair_screen"],"G gate")
                if width==395 and stats["gaussian_pair_screen"]:
                    passes.append(label)
        check(set(p.files)==expected_arrays,"unregistered likelihood arrays")
    check(all(numeric_flags)==report["dense_passed"],"dense flags")
    stable_path = RESULTS/"dense-stable.json"
    stable = read(stable_path)
    stable_likelihood = RESULTS/"dense-stable-loglike.npz"
    coordinate_audit = read(RESULTS/"lc3-packing-recheck.json")
    check(stable["script_sha256"]==sha(DRIVER.with_name("verify-tdcii-p66-lc5-dense.py")),"stable code")
    check(stable["config_sha256"]==sha(CONFIG) and stable["archive_sha256"]==sha(stable_likelihood),"stable identity")
    check(stable["physical_receipt_sha256"]==sha(RESULTS/"generator.json") and
          stable["initial_scale_sha256"]==sha(RESULTS/"scale.json"),"stable inputs")
    check(coordinate_audit["classification_changes"]==0 and
          coordinate_audit["counts"]=={"failed_material_shift":46,"insufficient_evidence":2},"LC3 scope")
    check(read(RESULTS/"lc2-packing-recheck.json")["maximum_error_nat"]<1e-7,"LC2 alignment")
    stable_results = []
    with np.load(stable_likelihood,allow_pickle=False) as packed, np.load(parts[2],allow_pickle=False) as raw:
        for band in stable["bands"]:
            prefix = f"w{band['width']}_s{band['start']}_"
            dense = packed[prefix+"dense"]
            np.testing.assert_allclose(np.ptp(dense-raw[prefix+"dense"],axis=0).max(),
                                       band["unconditioned_pair_span_nat"],atol=1e-11,rtol=1e-8)
            ok = (band["absolute_logpdf_error_nat"]<=th["normalized_logpdf_abs_nat"] and
                  max(band["solve_residual"],band["pre_symmetry_error"])<=th["normalized_operator_abs"] and
                  band["min_root_diagonal"]>0 and band["unconditioned_pair_span_nat"]<th["strict_pair_span_nat"] and
                  band["score_step_max"]<=th["step_nat_per_u"])
            check(ok==band["numerically_qualified"],"stable dense gates")
            base = raw[prefix+"A_matched"]-dense
            a,b = np.triu_indices(len(base),1)
            limit = min(th["gaussian_pair_rmse_absolute_nat"],
                        th["gaussian_pair_rmse_fraction_of_a_matched"]*np.sqrt(np.mean((base[a,0]-base[b,0])**2)))
            evaluated = {}
            for key in raw.files:
                if not key.startswith(prefix) or key==prefix+"dense":
                    continue
                residual = raw[key]-dense
                error = residual[a]-residual[b]
                rmse = np.sqrt(np.mean(error**2,axis=(0,2)))
                directions = residual[1:].reshape(3,2,2,2,64)
                fine = (directions[:,1,1]-directions[:,1,0])/(2*cfg["stencil_h"][1])
                evaluated[key[len(prefix):]] = dict(pair_rmse_nat=rmse.tolist(),
                    pair_max_nat=np.max(np.abs(error),axis=(0,2)).tolist(),
                    score_error_rmse_nat_per_u=np.sqrt(np.mean(fine**2,axis=-1)).tolist(),
                    gaussian_pair_screen=bool(rmse[0]<=limit))
            stable_results.append(dict(width=band["width"],start=band["start"],
                                       dense_pass=ok,limit_nat=float(limit),models=evaluated))
    check(len(stable_results)==len(expected_bands) and
          all(x["dense_pass"] for x in stable_results)==stable["numerically_qualified"],"stable coverage")
    att = reports["attribution"]
    for label,n in (("historical",288),("historical_packed_corrected",288),("fresh",72)):
        check(len(att[label])==n,"decomposition axis coverage")
        for row in att[label]:
            if row["status"]=="evaluated":
                np.testing.assert_allclose(np.asarray(row["quadratic_means"])+row["determinant"],
                                           row["score_means"],atol=1e-10,rtol=0)
                check(abs(row["moment_expected_quadratic"]+row["determinant"]-
                          row["moment_expected_total"])<1e-10,"moment decomposition")
    out = dict(verified=True,normalized_adapter_block_error=adapter_error,component_draw_hashes=len(hashes),bands=len(expected_bands),
               likelihood_arrays=len(expected_arrays),dense_passed=report["dense_passed"],
               full_band_G_screen_passes_initial=passes,stable_dense_passed=stable["numerically_qualified"],
               stable_scale_metrics=stable_results,likelihood_dimensions=[192,384,768,1536,4740],
               evidence_sha256={p.name:sha(p) for p in
                   (*parts,stable_path,stable_likelihood,RESULTS/"lc2-packing-recheck.json",
                    RESULTS/"lc3-packing-recheck.json",*(RESULTS/f"{name}.json" for name in reports))})
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
