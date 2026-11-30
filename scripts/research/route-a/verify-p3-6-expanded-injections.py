#!/usr/bin/env python3
"""Verify the four expanded paired observations and their fit artifacts."""

import argparse
import importlib
import json
from pathlib import Path

import numpy as np

from pilot_inputs import digest, read_json, require

EXPANDED = importlib.import_module("run-p3-6-expanded-injections")
SUMMARY = importlib.import_module("summarize-p3-6-injections")
RUN, FIT = EXPANDED.RUN, EXPANDED.FIT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--source-run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config = read_json(EXPANDED.CONFIG)
    root = read_json(RUN.CONFIG)["root_seed"]
    scale_file = args.source_run / "verification.json"
    scale = read_json(scale_file)
    scale_path = args.source_run / scale["artifact"]["name"]
    require(digest(scale_path) == scale["artifact"]["sha256"] and scale["guard_pass"], "Invalid scale convergence")
    cache = FIT.read_npz(scale_path)
    baseline = read_json(EXPANDED.SOURCE.AUDIT.PREVIOUS / "run-index.json")
    components = (*RUN.COMPONENTS, "P", "G_matched")
    existing = {key:{r["coefficient_hashes"][key] for r in baseline["observations"]} for key in components}
    known = read_json(FIT.ROUTE / "p3.1-experiment-matrix/verification.json")
    truth = known["injection_code"]
    reports = []
    for i in range(config["expanded_injections"]):
        folder = args.runs / f"expanded-{i:02d}"
        report_path = folder / "verification.json"
        manifest = read_json(report_path)
        require(manifest["status"] == "completed_expanded_population_injection"
                and manifest["observation"] == folder.name
                and manifest["config_sha256"] == digest(EXPANDED.CONFIG)
                and manifest["source_archive_sha256"] == scale["artifact"]["sha256"],
                "Unexpected expanded trial")
        archive = folder / "coefficients.npz"
        require(digest(archive) == manifest["archive_sha256"], "Changed observation archive")
        with np.load(archive,allow_pickle=False) as data:
            for key in ("frequency_hz","days_one_based"):
                np.testing.assert_array_equal(data[key],cache[key])
            np.testing.assert_array_equal(data["population_phase"],cache["population"][i])
            np.testing.assert_array_equal(data["matched_gaussian_latent"],cache["gaussian"][i])
            shared = sum(data[k] for k in RUN.COMPONENTS[:4])
            np.testing.assert_array_equal(data["P"],shared+data["population_phase"])
            np.testing.assert_array_equal(data["G_matched"],shared+data["matched_gaussian_latent"])
            for key in components:
                sha = RUN.array_hash(data[key])
                require(sha == manifest["coefficients_sha256"][key] and sha not in existing[key],
                        f"Duplicate or changed component: {key}")
                existing[key].add(sha)
            for stream, key in enumerate(RUN.COMPONENTS,1):
                require(manifest["streams"][key] == [root,4,i,stream], "Unexpected RNG stream")
            csd_sha = {key: RUN.array_hash(RUN.left_csd(data[key])) for key in ("P","G_matched")}
        methods = RUN.METHODS if i == 0 else RUN.METHODS[:2]
        require(tuple(manifest["fits"]) == methods, "Unexpected fit roster")
        fits = []
        for method in methods:
            sub = folder / method
            result = sub / "summary.json"
            require(digest(result) == manifest["fits"][method]["summary_sha256"], "Fit result changed")
            row = read_json(result)
            data = "G_matched" if method == "G_matched_control" else "P"
            require(row["observation_csd_sha256_complex128_le"] == csd_sha[data], "Fit used wrong observation")
            samples = sub / "samples.npz"
            SUMMARY.ARCHIVES.check_sample_archive(samples,row)
            with np.load(samples,allow_pickle=False) as a:
                np.testing.assert_array_equal(a["parameter_names"],known["parameter_order"])
                covered = {}
                for j, par in enumerate(known["parameter_order"]):
                    q025,q16,median,q84,q975 = SUMMARY.quantiles(a["samples"][:,j],a["weights"])
                    covered[par] = {"bias": median-truth[j],"central68_contains": bool(q16<=truth[j]<=q84),
                                    "central95_contains":bool(q025<=truth[j]<=q975)}
            fits.append({"method": method, "interval_diagnostics": covered, **row})
        reports.append({"injection":manifest,"manifest_sha256":digest(report_path),"fits":fits})
    args.output.mkdir(parents=True,exist_ok=True)
    path = args.output / "verification.json"
    data = {"status":"verified_expanded_independent_paired_fits","scale_report_sha256":digest(scale_file),
            "verifier_sha256":digest(Path(__file__)), "pairs":len(reports),
            "fits":sum(len(r["fits"]) for r in reports),"reports":reports}
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    print(f"Verified {data['pairs']} expanded pairs and {data['fits']} fits",flush=True)


if __name__ == "__main__":
    main()
