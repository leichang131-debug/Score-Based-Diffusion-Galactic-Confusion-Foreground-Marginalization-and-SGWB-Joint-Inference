#!/usr/bin/env python3
"""Recheck selected weights under strict ODE and contrast frequency rankings."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import runpy

import jax
import numpy as np

from sgwb_diffusion.data.tdcii_p5_cohort import load_tdcii_fit_member
from sgwb_diffusion.likelihoods.gaussian_reference import GaussianVPReference
from sgwb_diffusion.likelihoods.tdcii_correlated import MODES, load_tdcii_correlated, packed_probes

HERE = Path(__file__).resolve()
CORE = runpy.run_path(str(HERE.with_name("run-tdcii-p5-validation-timing.py")))
ROOT, Validation, digest = (CORE[k] for k in ("ROOT", "Validation", "digest"))
CACHE = ROOT / "results/research/route-a/p3-tdcii-correlated/finite-window-cache.npz"
ORACLE = ROOT / "results/research/route-b/p5-tdcii-error-separation/known-answer-learning.json"


def order(metrics):
    return sorted(metrics, key=metrics.get, reverse=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    v = Validation(args.cohort)
    selection_path = args.evidence/"validation.json"
    report = json.loads(selection_path.read_text())
    if report["matrix_sha256"] != digest(CORE["MATRIX"]):
        raise ValueError("Wrong selection")
    cache_sha = json.loads(ORACLE.read_text())["cache_sha256"]
    _, probe = load_tdcii_correlated(v.paths[0], v.paths[1], CACHE, "E5", expected_cache_sha256=cache_sha)
    with np.load(CACHE, allow_pickle=False) as a:
        positions = a["probe_positions"]
    result = {"selection_sha256": digest(selection_path), "runner_sha256": digest(HERE),
              "cache_sha256": digest(CACHE), "locked_test_accessed": False, "scans": {}, "frequency_rank": {}}
    limit = v.matrix["protocol"]["gates"]["fast_pair_max_abs_nat_lt"]
    for name, candidate in report["selected"].items():
        weights_path = args.evidence/candidate["path"]
        if digest(weights_path) != candidate["weights_sha256"]:
            raise ValueError("Weights changed")
        bind = v.bind(weights_path, candidate["identity"])
        summary = result["scans"][name] = {}
        for row in (r for r in v.obs if len(r["points"]) > 1 and not r["smoke"]):
            for law in ("G", "P"):
                key = f'{row["id"]}/{law}'
                archived = candidate["parameter_scans"][key]
                target = replace(v.target(row, law), bind_residual=bind, settings=v.tight)
                records = []
                for point, fast in zip(row["points"], archived, strict=True):
                    strict = target.evaluate(point["theta_code"])
                    if point["label"] != fast["label"] or abs(strict.log_g-fast["log_g"]) > 1e-8:
                        raise ValueError("Reference and archived scan differ")
                    records.append({"label": point["label"], "log_g": strict.log_g, "log_r": strict.log_r,
                                    "fast_minus_strict_nat": fast["log_r"]-strict.log_r, "nfe": strict.flow.nfe})
                error = float(np.ptp([r["fast_minus_strict_nat"] for r in records]))
                summary[key] = {"max_pair_error_nat": error, "passed": error < limit, "points": records}
                print(name, key, error, flush=True)
    for row in (r for r in v.obs if len(r["points"]) > 1):
        points = [point for point in row["points"] if point["label"] in ("injection", "log_fp_minus", "log_fp_plus")]
        for law in ("G", "P"):
            key = f'{row["id"]}/{law}'
            data = load_tdcii_fit_member(args.cohort/"fit-manifest.json", row["id"], law, split="validation",
                                         expected_manifest_sha256=v.matrix["fit_manifest_sha256"])
            x = packed_probes(data["data/fft_xyz"], positions)
            probe_values = {mode: {} for mode in (MODES[0], MODES[2])}
            for point in points:
                for mode, values in probe_values.items():
                    cov = np.asarray(probe[mode].covariance(point["theta_code"]))
                    values[point["label"]] = GaussianVPReference(np.zeros_like(x), cov, v.schedule).evaluate(x, 0.).logpdf
            ranks = {}
            full = {}
            for name, candidate in report["selected"].items():
                scan = (result["scans"][name][key]["points"] if key in result["scans"][name]
                        else candidate["parameter_scans"][key])
                subset = [p for p in scan if p["label"] in {q["label"] for q in points}]
                full["A-matched"] = {p["label"]: p["log_g"] for p in subset}
                full[name] = {p["label"]: p["log_g"]+p["log_r"] for p in subset}
            for name, values in (full | probe_values).items():
                ranks[name] = {"order": order(values),
                               "minus_injection_nat": {p: value-values["injection"] for p, value in values.items()}}
            result["frequency_rank"][key] = ranks
    result["status"] = "passed" if all(row["passed"] for model in result["scans"].values()
                                       for row in model.values()) else "failed"
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
