#!/usr/bin/env python3
"""Recheck flagged P3.6 fits and recompute a targeted-budget sensitivity summary."""

import argparse
import csv
import importlib
import json
from pathlib import Path

import numpy as np

from pilot_inputs import digest, read_json, require

AUDIT = importlib.import_module("run-p3-6-audit-refit")
SUMMARY = importlib.import_module("summarize-p3-6-injections")
FIT = AUDIT.FIT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--partition", type=Path)
    args = parser.parse_args()
    baseline = AUDIT.PREVIOUS
    config = read_json(AUDIT.CONFIG)
    old = read_json(baseline / "verification.json")
    gate = read_json(FIT.CONFIG)["repeat_seed_gate"]
    require([[r["injection"], r["method"]] for r in old["seed_audits"] if not r["pass"]]
            == config["audit_jobs"], "Changed audit roster")
    stats, refits = {}, {}
    for tag, method in config["audit_jobs"]:
        folder = args.runs / f"{tag}-{method}"
        reference_dir = baseline / "audited-observations" / tag
        records = []
        for i in (0, 1):
            rfile = folder / f"seed{i}/summary.json"
            row = read_json(rfile)
            original_path = reference_dir / f"{method}-seed{i}/summary.json"
            original = read_json(original_path)
            required_hashes = {"original_summary_sha256": digest(original_path), "config_sha256": digest(AUDIT.CONFIG),
                               "implementation_sha256": digest(Path(AUDIT.__file__))}
            require(all(row[k] == v for k, v in required_hashes.items()), "Changed refit provenance")
            for key in ("seed","fit","likelihood","observation_id","observation_csd_sha256_complex128_le"):
                require(row[key] == original[key], f"Refit target mismatch: {key}")
            require(row["pre_live_delta_logz"] < config["sampler"]["dlogz"], "Refit did not reach stopping gate")
            SUMMARY.ARCHIVES.check_sample_archive(rfile.parent / "samples.npz", row)
            records.append(row)
        stats[tag, method] = FIT.compare_seeds(*records, gate)
        refits[tag, method] = records

    direct_audits = stats.copy()
    direct_runs = refits.copy()
    partition_samples, partition_hash = {}, None
    if args.partition:
        file = args.partition / "verification.json"
        final = read_json(file)
        key = ("fixed-00", "P_original")
        require(final["observation"] == "fixed-00:P" and final["method"] == key[1], "Changed partition target")
        for i, row in enumerate(final["runs"]):
            path = args.partition / f"seed{i}-weighted.npz"
            require(digest(path) == row["samples_sha256"], "Partition archive changed")
            arrays = FIT.read_npz(path)
            np.testing.assert_allclose(arrays["weights"].sum(), 1, rtol=0, atol=1e-12)
            np.testing.assert_allclose(1 / np.sum(arrays["weights"]**2), row["weighted_posterior_ess"], rtol=1e-12)
        check = FIT.compare_seeds(*final["runs"], gate)
        require(all(final[k] == v for k,v in check.items()), "Partition gate mismatch")
        partition_hash = digest(file)
        if check["pass"]:
            stats[key], refits[key] = check, final["runs"]
            partition_samples[key] = args.partition / "seed0-weighted.npz"

    old_outcomes = read_json(baseline / "run-index.json")["primary_fit_status"]
    # This is a mixed-budget sensitivity comparison. The registered
    # uniform-budget coverage report remains the source for that campaign.
    with (baseline / "posterior-diagnostics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    original_sha = digest(baseline/"posterior-diagnostics.csv")
    require(original_sha == old["artifacts_sha256"]["posterior-diagnostics.csv"], "Original CSV changed")
    data = {}
    for tag, method in refits:
        cache = partition_samples.get((tag, method), args.runs / f"{tag}-{method}" / "seed0/samples.npz")
        data[tag,method] = FIT.read_npz(cache)
    for row in rows:
        key = row["injection"], row["method"]
        row["truth"] = float(row["truth"])
        row["primary_ess_pass"] = row["primary_ess_pass"] == "True"
        row["repeat_audit_pass"] = None if not row["repeat_audit_pass"] else row["repeat_audit_pass"] == "True"
        for name in ("q025","q16","median","q84","q975","bias","width68","width95","weighted_cdf_at_truth"):
            row[name] = float(row[name])
        for name in ("covered68","covered95"):
            row[name] = row[name] == "True"
        row["budget"] = "registered_pilot"
        if key in data:
            sample = data[key]
            col = sample["parameter_names"].tolist().index(row["parameter"])
            x,w = sample["samples"][:,col],sample["weights"]
            q025,q16,med,q84,q975 = SUMMARY.quantiles(x,w)
            truth = row["truth"]
            row.update(q025=q025,q16=q16,median=med,q84=q84,q975=q975,bias=med-truth,width68=q84-q16,width95=q975-q025,
                       covered68=bool(q16<=truth<=q84),covered95=bool(q025<=truth<=q975),
                       weighted_cdf_at_truth=float(w[x<=truth].sum()/w.sum()),
                       primary_ess_pass=refits[key][0]["weighted_posterior_ess"] >= gate["minimum_weighted_ess"],
                       repeat_audit_pass=stats[key]["pass"],
                       budget="prior_partition_refit" if key in partition_samples else "higher_budget_refit")
    for row in old_outcomes:
        key = row["injection"], row["method"]
        if key in stats:
            row["repeat_pass"] = stats[key]["pass"]
            row["usable"] = refits[key][0]["weighted_posterior_ess"] >= gate["minimum_weighted_ess"]

    out = args.output
    out.mkdir(parents=True,exist_ok=True)
    csv_path = out/"mixed-budget-posterior-diagnostics.csv"
    with csv_path.open("w",newline="") as stream:
        writer = csv.DictWriter(stream,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    all_checks = sum(row["pass"] for row in old["seed_audits"]) + sum(row["pass"] for row in stats.values())
    report = {
        "status": "all_registered_repeat_checks_passed" if all_checks == len(old["seed_audits"])
                  else "refits_completed_with_residual_seed_sensitivity",
        "passed": all_checks, "scheduled": len(old["seed_audits"]), "refit_count": sum(map(len, refits.values())),
        "config_sha256": digest(AUDIT.CONFIG), "old_summary_sha256": digest(baseline/"verification.json"),
        "summary_implementation_sha256": digest(Path(__file__)), "mixed_budget_csv_sha256": digest(csv_path),
        "gate": gate, "partition_verification_sha256": partition_hash,
        "unpartitioned_audits": [{"injection": tag, "method": method, **row, "runs": direct_runs[tag,method]}
                                 for (tag,method),row in direct_audits.items()],
        "audits": [{"injection": tag, "method": method, **row,"runs":refits[tag,method]}
                   for (tag,method),row in stats.items()],
        "mixed_budget_coverage": SUMMARY.summarize(rows,old_outcomes,read_json(AUDIT.RUN.CONFIG)),
        "mixed_budget_paired_comparison": SUMMARY.paired_comparisons(rows),
    }
    SUMMARY.write_json(out/"verification.json",report)
    print(f"{report['status']}: {all_checks}/{len(old['seed_audits'])}",flush=True)


if __name__ == "__main__":
    main()
