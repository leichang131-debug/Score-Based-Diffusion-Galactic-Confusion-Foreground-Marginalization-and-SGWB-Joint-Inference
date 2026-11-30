#!/usr/bin/env python3
"""Refit one flagged P3.6 observation using its original data and sampler seeds."""

import argparse
import importlib
import json
from pathlib import Path

import numpy as np

from pilot_inputs import digest, read_json, require

RUN = importlib.import_module("run-p3-6-injections")
FIT = RUN.FIT
CONFIG = RUN.CONFIG.with_name("p3.6-follow-up.json")
PREVIOUS = FIT.ROUTE / "p3.6-independent-injections"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cfg = read_json(CONFIG)
    prior = read_json(PREVIOUS / "verification.json")
    flagged = [[r["injection"], r["method"]] for r in prior["seed_audits"] if not r["pass"]]
    require(flagged == cfg["audit_jobs"] and 0 <= args.job < len(flagged), "Unexpected failed-audit roster")
    tag, method = flagged[args.job]
    folder = PREVIOUS / "audited-observations" / tag
    manifest = read_json(folder / "manifest.json")
    archive = folder / "coefficients.npz"
    require(digest(archive) == manifest["coefficient_archive_sha256"], "Observation archive changed")
    handoff, _ = FIT.preflight(read_json(FIT.CONFIG), read_json(FIT.MATRIX))
    cache = FIT.read_npz(FIT.ROUTE / "p3.3-matched-control/band-covariance.npz")
    cal = read_json(FIT.SHARED / "foreground-reweighting.json")
    bands = read_json(FIT.ROUTE.parent / "shared/p1.5-foreground-reweighting/verification.json")["calibrated_bands"]
    cal["catalogue_power"] = np.asarray([entry["source_power"] for entry in bands])
    with np.load(archive, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["frequency_hz"], handoff["frequency_hz"])
        np.testing.assert_array_equal(data["days_one_based"], handoff["days_one_based"])
        csd = RUN.left_csd(data["G_matched" if method == "G_matched_control" else "P"])
    packed = {"frequency": handoff["frequency_hz"], "data/obs_csd_star": csd,
              **{f"tables/{key}": handoff[key] for key in ("response", "acc_transfer", "oms_transfer")}}
    factor, h0 = float(handoff["likelihood_factor"]), float(handoff["hubble_s_inv"])
    likelihood = "A-original" if method == "P_original" else "A-matched"
    evaluator = (RUN.make_gaussian_loglike(packed, factor, h0) if likelihood == "A-original"
                 else RUN.make_matched_gaussian(packed, factor, h0, **RUN.matched_options(cache, cal)).loglike)
    settings = {"sampler": cfg["sampler"], "absolute_loglike_tolerance": read_json(FIT.CONFIG)["absolute_loglike_tolerance"]}
    out = args.output / f"{tag}-{method}"
    out.mkdir(parents=True, exist_ok=True)
    for i, trial in enumerate(manifest["fits"][method]):
        reference = folder / trial["label"] / "summary.json"
        require(digest(reference) == trial["summary_sha256"], "Original summary changed")
        row = read_json(reference)
        require(RUN.array_hash(csd) == row["observation_csd_sha256_complex128_le"], "Fit is not on same data")
        entry = ({"id": method, "likelihood": likelihood}, row["observation_id"], evaluator,
                 row["injection_loglike"], csd)
        label = f"seed{i}"
        fit = FIT.run_fit(out, label, row["seed"], handoff, entry, settings)
        fit.update({"original_summary_sha256": digest(reference), "config_sha256": digest(CONFIG),
                    "implementation_sha256": digest(Path(__file__))})
        (out / label / "summary.json").write_text(json.dumps(fit, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
