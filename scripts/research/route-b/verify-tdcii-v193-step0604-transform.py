#!/usr/bin/env python3
"""Independent window Gram, triangular action and fixed-measure checks."""

import argparse
import hashlib
from math import fsum
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import cholesky, solve_triangular

from sgwb_diffusion.likelihoods.tdcii_fixed_prewhitening import FixedWindowPrewhitening


CONFIG = Path("configs/research/route-b/v193-step0604/protocol.json")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def relative(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def compare(actual, target, label, limit):
    residual = relative(actual, target)
    require(np.isfinite(residual) and residual <= limit, f"{label}: {residual} > {limit}")
    return residual


def product_grams(nfft, bins, mask):
    """Use Fourier identities for the products of independently demeaned rows."""
    h = np.hanning(nfft)*mask
    coeff = np.fft.fft(h)
    squared = np.fft.fft(h*h).real
    diff = (bins[:,None] - bins[None,:]) % nfft
    total = (bins[:,None] + bins[None,:]) % nfft
    count = np.count_nonzero(mask)
    c = coeff.real[bins]
    s = -coeff.imag[bins]
    return (
        (squared[diff]+squared[total])*.5 - np.outer(c,c)/count,
        (squared[diff]-squared[total])*.5 - np.outer(s,s)/count,
    )


def probe_factor(transform, group):
    """Reconstruct a triangular factor by applying the inverse map to basis rows."""
    basis = np.zeros((len(group),transform.dimension))
    basis[np.arange(len(group)),group] = 1.
    return transform.inverse(basis)[:,group].T


def log_density(covariance, x, mean):
    chol = cholesky(covariance,lower=True)
    y = solve_triangular(chol,(x-mean).T,lower=True)
    return -.5*(len(covariance)*np.log(2*np.pi)+np.sum(y*y,axis=0)) - np.log(np.diag(chol)).sum()


def synthetic(root, thresholds):
    rng = np.random.default_rng(np.random.SeedSequence([root,3,604]))
    nfft = 24
    bins = [np.array([2,4]), np.array([3,5,6])]
    masks = np.ones((2,nfft),dtype=bool)
    masks[1,[1,8,13,18]] = False
    w = FixedWindowPrewhitening.from_window(nfft,bins,masks)
    width = w.dimension
    offset = 0
    gram_errors = []
    for day, fs in enumerate(bins):
        indices = np.arange(offset, offset+6*len(fs)).reshape(-1,2,3)
        offset += 6*len(fs)
        for part, expected in enumerate(product_grams(nfft,fs,masks[day])):
            for channel in range(3):
                lower = probe_factor(w,indices[:,part,channel])
                gram_errors.append(compare(lower@lower.T,expected,f"masked {day}/{part}/{channel}",
                                           thresholds["relative_roundtrip_max"]))
    probe = rng.normal(size=(6,width))
    mean = rng.normal(size=width)
    raw, mapped, missing = [], [], []
    for key in range(3):
        a = rng.normal(size=(width,width))
        cov = a@a.T/width + np.eye(width)
        p = log_density(cov,probe,mean)
        q = log_density(w.covariance(cov),w.forward(probe),w.forward(mean))
        raw.append(p)
        mapped.append(q + w.logabsdet)
        missing.append(q-p)
    raw, mapped, missing = map(np.asarray,(raw,mapped,missing))
    max_absolute = float(np.max(np.abs(mapped-raw)))
    max_pair = float(np.max(np.abs((mapped[1:]-mapped[0])-(raw[1:]-raw[0]))))
    require(max_absolute <= thresholds["good_small_absolute_nat_max"]
            and max_pair <= thresholds["good_small_pair_nat_max"],
            "Fixed-window density/Jacobian disagrees on a well-conditioned fixture")
    require(np.max(np.abs(missing+w.logabsdet)) <= thresholds["good_small_absolute_nat_max"]
            and abs(w.logabsdet)>1., "Negative control failed to expose the omitted Jacobian")
    invalid = {
        "duplicate_bins": lambda: FixedWindowPrewhitening.from_window(24,[[2,2]]),
        "nyquist_imaginary_slots": lambda: FixedWindowPrewhitening.from_window(24,[[4,12]]),
        "too_few_valid_samples": lambda: FixedWindowPrewhitening.from_window(24,[[2,3]],[[False]*24]),
        "complex_coordinates": lambda: w.forward(np.zeros(width,dtype=complex)),
        "nonfinite_coordinates": lambda: w.forward(np.full(width,np.nan)),
    }
    rejected = []
    for name, function in invalid.items():
        try:
            function()
        except ValueError:
            rejected.append(name)
    require(len(rejected)==len(invalid),"The transform admitted an incompatible or rank-deficient layout")
    return {
        "dimension": width, "different_day_masks": [np.flatnonzero(x).tolist() for x in masks],
        "bins": [x.tolist() for x in bins], "max_direct_gram_relative": max(gram_errors),
        "max_absolute_nat": max_absolute, "max_pair_nat": max_pair,
        "omitted_jacobian_nat": float(abs(w.logabsdet)), "rejected_controls": rejected,
        "transform": w.diagnostics(),
    }


def compensated_action(covariance, probes):
    return np.stack([[fsum(row*probe) for row in covariance] for probe in probes])


def run(config, covariance_path, output):
    cfg = json.loads(config.read_text())
    accepted = json.loads(Path(cfg["parent_decision"]).read_text())
    require(accepted["eligible_for_06_0_4"] and accepted["passed"],"No 06.0.3 admission")
    for name, expected in cfg["pinned_sha256"].items():
        require(digest(Path(name)) == expected,"Changed pinned input "+name)
    d = cfg["layout"]
    nfft, nd = d["fft_samples"],d["days"]
    lower,upper = d["full_fft_bin_inclusive"]
    bins = np.arange(lower,upper+1)
    cov = np.load(covariance_path,mmap_mode="r",allow_pickle=False)
    dim = d["full_real_dimension"]
    require(cov.shape == (dim,dim) and np.isfinite(cov).all(),"Incomplete physical covariance")
    root = cfg["development_randomness"]["root"]
    threshold = cfg["acceptance"]
    limit = threshold["relative_roundtrip_max"]
    rng = np.random.default_rng(np.random.SeedSequence([root,1,604]))
    a, b = rng.standard_normal((2,dim))
    a_batch = np.vstack((a,b))
    reports, factor_payload = {}, {}
    base_bins = [bins]*nd
    transforms = [
        FixedWindowPrewhitening.from_anchor(cov, base_bins, diagonal_only=True),
        FixedWindowPrewhitening.from_anchor(cov, base_bins),
        FixedWindowPrewhitening.from_window(nfft,base_bins),
    ]
    group_idx = np.arange(dim).reshape(nd,len(bins),2,3)
    for transform in transforms:
        start = perf_counter()
        roundtrip = compare(transform.inverse(transform.forward(a_batch)), a_batch,
                            transform.family + " vector roundtrip", limit)
        inner_l, inner_r = np.dot(transform.forward(a),b),np.dot(a,transform.adjoint(b))
        denominator = np.linalg.norm(transform.forward(a))*np.linalg.norm(b)
        denominator += np.linalg.norm(a)*np.linalg.norm(transform.adjoint(b))
        adjoint = float(abs(inner_l-inner_r)/denominator)
        require(adjoint <= limit,"Transform and its transpose disagree")
        inverse_transpose = compare(transform.inverse_adjoint(transform.adjoint(a_batch)),a_batch,
                                    transform.family + " inverse adjoint",limit)
        dense = transform.covariance(cov)
        c_replay = compare(transform.inverse_covariance(dense),cov,
                           transform.family + " covariance roundtrip",limit)
        direct, actual = np.ascontiguousarray(a_batch@dense.T), transform.matvec(lambda x:x@cov.T,a_batch)
        # Covariance-vector multiplication can amplify forward rounding inside
        # W when the transformed-coordinate probe is pulled through W.T.
        # Report that comparison without changing the protocol's round-trip gate.
        action = relative(actual,direct)
        require(np.isfinite(action), "Nonfinite transformed action residual")
        pulled_native = transform.inverse_adjoint(a_batch)
        dense_from_native = pulled_native @ dense.T
        action_from_native = compare(transform.matvec(lambda x: x@cov.T,pulled_native),dense_from_native,
                                     transform.family + " pulled native action",limit)
        recovery_error = compare(transform.inverse(actual),transform.inverse(direct),
                                 transform.family + " native recovery after action",limit)
        sensitivity = {}
        if transform.family == "window_only":
            accurate = transform.matvec(lambda x: compensated_action(cov,x),a_batch)
            sensitivity = {
                "compensated_vs_dense_relative": relative(accurate,direct),
                "compensated_vs_standard_relative": relative(accurate,actual),
                "explanation": "Same input and transform. Compensated covariance-vector accumulation isolates arithmetic sensitivity of the unscaled native-coordinate application.",
            }
        sym = compare(dense,dense.T,transform.family + " dense symmetry",limit)
        del dense
        reports[transform.family] = {
            "vector_roundtrip_relative": roundtrip, "normalized_adjoint": adjoint,
            "inverse_adjoint_roundtrip_relative": inverse_transpose, "covariance_roundtrip_relative": c_replay,
            "matrix_free_dense_relative": action, "covariance_symmetry_relative": sym,
            "matrix_free_dense_from_native_input_relative": action_from_native,
            "action_output_relative_after_native_recovery": recovery_error, **sensitivity,
            "seconds": perf_counter()-start, "transform": transform.diagnostics(),
        }
        if transform.family == "window_only":
            for part, gram in enumerate(product_grams(nfft,bins,np.ones(nfft,dtype=bool))):
                key = ("cosine", "sine")[part]
                lower_factor = probe_factor(transform,group_idx[0,:,part,0])
                factor_payload[f"{key}_lower"] = lower_factor
                factor_payload[f"{key}_gram"] = gram
                reports[transform.family][f"{key}_gram_relative"] = compare(
                    lower_factor@lower_factor.T,gram,key+" exact Hann Gram",limit)
    output.mkdir(parents=True,exist_ok=False)
    path = output/"window-factors.npz"
    with path.open("xb") as f:
        np.savez_compressed(f, **factor_payload, bins=bins, fft_samples=nfft,
                            fingerprint=transforms[-1].fingerprint)
    result = {
        "passed": True, "protocol_sha256": digest(config), "covariance_sha256": digest(covariance_path),
        "window_factors_sha256": digest(path), "full_scope": reports,
        "small_masked_density": synthetic(root,threshold), "independent_physical_confirmation_opened": False,
        "legacy_sampling": cfg["legacy_sampling"],
    }
    (output/"transform-audit.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({
        "passed": True, "full_matrix_free_relative": {k:v["matrix_free_dense_relative"] for k,v in reports.items()},
        "masked_density_max_absolute_nat": result["small_masked_density"]["max_absolute_nat"],
        "masked_density_max_pair_nat": result["small_masked_density"]["max_pair_nat"],
        "window_factors_sha256": result["window_factors_sha256"],
    },indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=CONFIG)
    parser.add_argument("--covariance",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    run(args.protocol,args.covariance,args.out)
