#!/usr/bin/env python3
"""Read the frozen P3 cases through the existing XYZ likelihood interface."""

import argparse
import json
from pathlib import Path

import numpy as np

from verify_tdcii_p2_pilot import ROOT, file_digest, read
from sgwb_diffusion.data.route_b_features import unpack_xyz
from sgwb_diffusion.data.tdcii_p3_handoff import load_controlled_case
from sgwb_diffusion.likelihoods.gaussian import covariance_xyz, make_gaussian_loglike, spectrum_components


def complex_normal(fft, raw_covariance):
    """Independent NumPy density for the left-conjugated FFT covariance."""
    matrix = np.broadcast_to(raw_covariance, (*fft.shape, 3))
    factor = np.linalg.cholesky((matrix + matrix.conj().swapaxes(-2, -1)) / 2)
    whitened = np.linalg.solve(factor, fft.conj()[..., None])
    return float(-np.sum(np.abs(whitened)**2) - 2*np.log(factor.diagonal(axis1=-2, axis2=-1).real).sum()
                 - fft.size*np.log(np.pi))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = read(ROOT / "configs/research/route-a/tdcii-p3-handoff.json")
    m = read(args.manifest)
    checksum = file_digest(args.archive)
    if m["status"] != "frozen_two_day_engineering_inputs" or checksum != m["archive"]["sha256"]:
        raise ValueError("P3 fixture fingerprint mismatch")
    with np.load(args.archive, allow_pickle=False) as data:
        h0 = data["hubble_si"].item()
        points, ids, laws = (data[k].tolist() for k in ("points", "realization_ids", "laws"))

    tested = []
    for point in points:
        for r in ids:
            for law in laws:
                case = load_controlled_case(args.archive, point, r, law)
                fft, frequency = case["data/fft_xyz"], case["frequency"]
                theta = case["parameters_true"]
                q = case["fft_psd_factor"]
                tables = [case["tables/"+name] for name in ("response", "acc_transfer", "oms_transfer")]
                np.testing.assert_array_equal(unpack_xyz(case["data/packed_xyz"]), fft)
                if fft.shape != (2, 395, 3) or case["data/obs_csd_star"].shape != (2, 395, 3, 3):
                    raise ValueError("Unexpected P3 observation shape")
                jax = float(make_gaussian_loglike(case, q, h0)(theta))
                direct = complex_normal(fft, q*covariance_xyz(frequency, theta, *tables, h0))
                common = theta.copy()
                common[2] = -np.inf
                # Reference at the sampled truth. This test leaves the P3
                # parameter-dependent foreground cache and correlated model open.
                np.testing.assert_equal(spectrum_components(frequency, common)[0], 0.0)
                matched_at_truth = complex_normal(fft, q*covariance_xyz(frequency, common, *tables, h0)
                    + case["reference/foreground_csd_star_at_truth"])
                if (not np.isfinite([jax, direct, matched_at_truth]).all()
                        or abs(jax-direct) > cfg["likelihood_smoke_absolute_tolerance"]):
                    raise ValueError("P3 observation failed finite likelihood or density equivalence")
                tested.append({"point": point, "realization_id": r, "law": law, "a_original_jax": jax,
                               "a_original_direct_numpy": direct, "absolute_difference": abs(jax-direct),
                               "matched_covariance_numpy_at_truth": matched_at_truth})

    negatives = []
    for point, r, law in (("unregistered", ids[0], laws[0]), (points[0], -1, laws[0]),
                           (points[0], ids[0], "unregistered")):
        try:
            load_controlled_case(args.archive, point, r, law)
        except ValueError:
            negatives.append("rejected")
        else:
            raise ValueError("Loader accepted an unregistered case")
    result = {"status": "pass", "archive_sha256": checksum, "manifest_sha256": file_digest(args.manifest),
              "code_sha256": file_digest(Path(__file__)), "cases": tested, "invalid_selections": negatives,
              "max_abs_jax_numpy_difference": max(row["absolute_difference"] for row in tested),
              "matched_scope": "fixed covariance at registered injection values only"}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(f"PASS: {len(tested)} P3 fixture cases read and checked")


if __name__ == "__main__":
    main()
