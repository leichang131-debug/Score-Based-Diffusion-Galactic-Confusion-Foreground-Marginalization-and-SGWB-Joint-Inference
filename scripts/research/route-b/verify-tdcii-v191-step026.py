#!/usr/bin/env python3
"""Validate the archived 02.6 development panel from the repository root."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np


CONFIG = Path("configs/research/route-b/tdcii-v191-step026.json")
ROOT = Path("results/research/route-b")
AUDIT = Path("docs/research-plan/route-ab/v1.9.1-audit")
SCRIPTS = Path(__file__).resolve().parent
DIMENSION = 60
FITTED = ("fixed8", "best8", "rotated_nnls", "rotated_source")
DIAG = np.diag_indices(DIMENSION)
MIXED = np.triu_indices(DIMENSION, 1)


def check(ok, label):
    if not np.all(ok):
        raise ValueError(label)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def close(x, y, label, rtol=1e-9, atol=1e-14):
    check(np.shape(x) == np.shape(y), f"Shape mismatch: {label}")
    check(np.isfinite(x).all() and np.isfinite(y).all(), f"Nonfinite: {label}")
    np.testing.assert_allclose(x, y, rtol=rtol, atol=atol, equal_nan=False, err_msg=label)


def bind(cfg, record):
    revision = record["protocol_commit"]
    frozen = subprocess.check_output(["git", "show", f"{revision}:{CONFIG}"])
    check(frozen == CONFIG.read_bytes(), "Frozen registration drift")
    lineage = subprocess.run(["git", "merge-base", "--is-ancestor", cfg["base_revision"], revision],
                             check=False).returncode
    check(lineage == 0, "Registration commit lineage")
    check(record["protocol_sha256"] == digest(CONFIG), "Protocol digest")
    for name, value in cfg["pinned_sha256"].items():
        check(digest(name) == value, f"Pinned input digest: {name}")
    # The frozen protocol covers the main LOO tables; pin the two auxiliary
    # replay tables used by this verifier to the same Git base revision.
    for name in ("tensor.csv", "fold_projections.csv"):
        path = AUDIT / name
        base = subprocess.check_output(["git", "show", f'{cfg["base_revision"]}:{path}'])
        check(base == path.read_bytes(), f"Archived input drift: {name}")
    check(set(record["code_sha256"]) == {"run-tdcii-v191-step026.py", "tdcii_axis_fit.py",
          "tdcii_axis_tail.py", "tdcii_axis_diagnostics.py"}, "Required source files")
    for name, value in record["code_sha256"].items():
        check(Path(name).name == name, f"Invalid code file: {name}")
        candidate = SCRIPTS / name
        if not candidate.is_file():
            candidate = Path("scripts/research/route-b") / name
        check(digest(candidate) == value, f"Code digest: {name}")
    check(load(ROOT / "v191-step025/verification.json")["disposition"]["step026_development"],
          "Accepted 02.5 handoff")
    check(record["sampling"] == cfg["sampling"] ==
          {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True}, "Sampling pause")
    d = cfg["design"]
    check(len(set(d["streams"].values()) | set(d["reserved"])) ==
          len(d["streams"]) + len(d["reserved"]), "Stream separation")


def history_distance(theta, width):
    # Include the exact archives registered in 02.4, the old step-02 data,
    # the full previously used 02.4 cohort, and the archived LC4 grid.
    old = []
    cfg24 = load("configs/research/route-b/tdcii-v191-step024.json")
    for path in cfg24["design"]["historical_theta_archives"]:
        with np.load(path, allow_pickle=False) as z:
            old.extend(z["theta"].reshape(-1, len(width)))
    with np.load(ROOT / "v19-step02/cumulants.npz", allow_pickle=False) as z:
        old.extend(z["dev_centers"])
        old.extend(z["evaluation_centers"])
    with np.load(ROOT / "v191-step024/pilot.npz", allow_pickle=False) as z:
        old.extend(z["theta"])
    with np.load(ROOT / "p66-tdcii-lc58-lc4/lc4/lc4-grids.npz", allow_pickle=False) as z:
        for name in z.files:
            if name.endswith("/theta"):
                old.extend(z[name].reshape(-1, len(width)))
    previous = np.unique(old, axis=0)
    minimum = min(np.min(np.max(np.abs(previous-x)/width, axis=1)) for x in theta)
    between = np.max(np.abs(theta[:, None, :] - theta[None, :, :]) / width, axis=-1)
    np.fill_diagonal(between, np.inf)
    check(minimum > 1e-10 and np.min(between) > 1e-10, "Repeated development center")
    return len(previous), float(minimum), float(np.min(between))


def reproducing_centers(cfg, theta):
    d = cfg["design"]
    bounds = np.array(load("configs/research/route-b/tdcii-v19-step02.json")["design"]["bounds_code"])
    width = np.ptp(bounds, axis=1)
    rng = np.random.default_rng(d["streams"]["centers"])
    x = rng.uniform(*d["holdout_quantiles"], size=(d["holdout_centers"], len(width)))
    np.testing.assert_array_equal(theta, bounds[:, 0] + x*width)
    return history_distance(theta, width)


def all_basis(training, rank):
    positive = -training
    mean = positive.mean(axis=0)
    selected = np.argsort(-np.mean(positive[:, DIAG[0], DIAG[1]]**2, axis=0),
                          kind="stable")[:rank]
    eigenvalues, raw = np.linalg.eigh(mean)
    rotation = raw[:, ::-1][:, :rank].copy()
    anchor = np.argmax(np.abs(rotation), axis=0)
    for i in range(rank):
        if rotation[anchor[i], i] < 0:
            rotation[:, i] *= -1
    return np.stack((np.eye(DIMENSION)[:, :rank], np.eye(DIMENSION)[:, selected],
                     rotation, rotation)), eigenvalues[::-1]


def check_fit(training, contractions, axes, strengths, eigenvalues, cfg):
    """Compute fixed/source fits exactly and independently test the NNLS KKT condition."""
    design = cfg["design"]
    rank = design["rank"]
    expected, spectrum = all_basis(training, rank)
    close(axes, expected, "Fitted axes", rtol=1e-8, atol=1e-11)
    close(eigenvalues, spectrum, "Mean-slice eigenvalues")
    eye = np.broadcast_to(np.eye(rank), (len(FITTED), rank, rank))
    close(axes.transpose(0, 2, 1) @ axes, eye, "Orthogonality", rtol=0,
          atol=cfg["engineering"]["orthogonality_abs"])
    cap = 2 * design["lambda_value"] * design["delta_cap"]**4
    check((strengths >= 0) & (strengths < cap), "Strength cap")
    positive = -training
    average = positive.mean(axis=0)
    close(strengths[:2], np.einsum("j,mjk->mk", average.diagonal(), expected[:2]**2),
          "Fixed coordinate strengths")
    check(contractions.shape == (len(training), rank) and np.all(contractions <= 0),
          "Physical fit contractions")
    close(strengths[3], -contractions.mean(axis=0), "Fitted physical strengths")
    columns = axes[2]**2
    derivative = np.zeros(rank)
    for row, col in (DIAG, MIXED):
        matrix = columns[row] * columns[col]
        scale_squared = np.mean(np.sum(positive[:, row, col]**2, axis=1))
        derivative += matrix.T @ (matrix @ strengths[2] - average[row, col]) / scale_squared
    active = strengths[2] > 1e-15
    check(np.abs(derivative[active]) <= 1e-9, "NNLS active KKT gradient")
    check(derivative[~active] >= -1e-9, "NNLS inactive KKT gradient")


def historical_arrays():
    with np.load(ROOT / "v19-step02/development-cumulants.npz", allow_pickle=False) as data:
        return dict(data)


def historical_csv():
    with (AUDIT / "loo.csv").open(newline="") as f:
        primary = list(csv.DictReader(f))
    with (AUDIT / "fit_contracted.csv").open(newline="") as f:
        source = list(csv.DictReader(f))
    return primary, source

def tail_known_answers():
    """Independently benchmark Fourier tails against mixtures integrated in phase."""
    import importlib.util
    from scipy.optimize import brentq
    from scipy.special import ndtr
    spec = importlib.util.spec_from_file_location("tdcii_axis_tail", SCRIPTS / "tdcii_axis_tail.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    amplitudes = np.array([[0.0, 0.72], [0.0, 0.51]])
    result = module.physical_tails(amplitudes)["values"]
    reference = []
    phase = 2*np.pi*(np.arange(256)+0.5)/256
    for a in amplitudes.T:
        residual_sd = np.sqrt(1-0.5*np.dot(a, a))
        offset = a[0]*np.cos(phase)[:, None] + a[1]*np.cos(phase)[None, :]

        def cdf(x):
            return np.mean(ndtr((x-offset)/residual_sd) - ndtr((-x-offset)/residual_sd))

        reference.append([brentq(lambda q: cdf(q)-p, 0., 8., xtol=1e-13)
                          for p in (.95, .99)] + [1-cdf(3.)])
    close(result, reference, "Fourier tail vs direct phase convolution", rtol=0, atol=1e-10)

def check_legacy(data, cfg):
    old = historical_arrays()
    close(data["train_K"], old["physical_dev"], "Source replay, original 12 fitting tensors",
          rtol=0, atol=cfg["engineering"]["fourth_closure_abs"])
    np.testing.assert_array_equal(data["train_curves"], old["dev_centers"])
    primary, source = historical_csv()
    cols = ("diag_mse", "mixed_mse", "projection_mse")
    lookup = {(int(row["center"]), row["method"]): [float(row[col]) for col in cols]
              for row in primary}
    lookup.update({(int(row["center"]), "rotated_source"): [float(row[col]) for col in cols]
                   for row in source})
    alternatives = ("first8", "best8", "rotated", "rotated_source")
    expected = np.array([[lookup[i, method] for method in alternatives] for i in range(12)])
    close(data["loo"], expected, "Historical held-out center metrics",
          rtol=cfg["engineering"]["legacy_loo_rtol"], atol=cfg["engineering"]["legacy_loo_abs"])
    with (AUDIT / "own_axes.csv").open(newline="") as f:
        original_own = list(csv.DictReader(f))
    with (AUDIT / "tensor.csv").open(newline="") as f:
        original_tensor = list(csv.DictReader(f))
    fitted_excess = [[float(row["excess_frobenius_squared"]) for row in original_tensor
                      if int(row["center"]) == i] + [float(source[i]["tensor_excess"])]
                     for i in range(12)]
    close(data["loo_tensor_excess"], fitted_excess, "Historical 12 fold full tensor excess",
          rtol=cfg["engineering"]["legacy_loo_rtol"], atol=cfg["engineering"]["legacy_loo_abs"])
    own_nnls = (np.array([float(x["phys_abs_k4"]) - float(x["rot_abs_k4"])
                         for x in original_own]).reshape(12, 8)**2).mean(axis=1)
    close(data["loo_own_mse"][:, 2:], np.column_stack((
        own_nnls, [float(row["own_mse"]) for row in source]
    )), "Historical self-selected rotation error", rtol=cfg["engineering"]["legacy_loo_rtol"],
          atol=cfg["engineering"]["legacy_loo_abs"])
    # Sign canonicalization leaves an even contraction unchanged.
    with (AUDIT / "fold_projections.csv").open(newline="") as f:
        rotated = [[float(row[f"b{k+1}"]) for k in range(8)] for row in csv.DictReader(f)]
    close(data["loo_rotation_k4"], -np.reshape(rotated, (12, 12, 8)), "Historical rotation contractions",
          rtol=cfg["engineering"]["legacy_loo_rtol"], atol=cfg["engineering"]["legacy_loo_abs"])



def check_panel_geometry(data, cfg):
    d = cfg["design"]
    nc, dim, rank = d["holdout_centers"], cfg["observation"]["dimension"], d["rank"]
    projection_count = dim + 2*rank + d["independent_direction_count"]
    tail_count, metrics, mixtures = len(d["tail_direction_indices"]), len(d["tail_statistics"]), 7
    expected = {
        "centers": (nc, 10), "directions": (projection_count, dim), "axes": (4, dim, rank),
        "strengths": (4, rank), "eigenvalues": (dim,), "train_curves": (12, 10),
        "train_K": (12, dim, dim), "train_rotation_k4": (12, rank), "own_indices": (4, rank),
        "models": (mixtures,), "K": (nc, mixtures, dim, dim), "physical_K": (nc, dim, dim),
        "k4": (nc, mixtures, projection_count), "k6": (nc, mixtures, projection_count),
        "physical_k4": (nc, projection_count), "physical_k6": (nc, projection_count),
        "tensor_norm_ref_sq": (nc,), "tensor_error_sq": (nc, mixtures),
        "tensor_excess": (nc, mixtures), "projection_variance": (nc, projection_count),
        "tails": (nc, mixtures, tail_count, metrics), "physical_tail": (nc, tail_count, metrics),
        "physical_coarse": (nc, tail_count, metrics), "empirical_counts": (nc, tail_count, metrics),
        "empirical_expected": (nc, tail_count, metrics),
        "tail_counts_draws": (nc, d["draws_per_center"], tail_count),
        "tail_cdf_bound": (nc, tail_count, 2), "phase_k4": (nc, tail_count),
        "phase_k6": (nc, tail_count), "anchor_selection": (math.ceil(.01*cfg["observation"]["source_count"]),),
        "tail_gaussian_variance": (nc, tail_count), "tail_direct_sources": (nc, tail_count),
        "loo": (12, 4, 3), "loo_rotation_k4": (12, 12, rank),
        "loo_own_mse": (12, 4), "loo_tensor_excess": (12, 4),
        "E_K4_error": (nc,), "E_tensor_residual": (nc,), "E_H_error": (nc,),
        "E_H": (nc,), "E1_H": (nc,),
    }
    for name, shape in expected.items():
        check(data[name].shape == shape, f"Expected shape of {name}: {shape}")
        if name != "models":
            check(np.isfinite(data[name]), f"Nonfinite {name}")
    check(tuple(data["models"]) == ("D", "E", "E1", *FITTED), "Model names")
    axes = data["axes"]
    check_fit(data["train_K"], data["train_rotation_k4"], axes, data["strengths"],
              data["eigenvalues"], cfg)
    raw = np.random.default_rng(d["streams"]["independent_projections"]).standard_normal(
        (d["independent_direction_count"], dim))
    random_axes = raw / np.linalg.norm(raw, axis=1)[:, None]
    expected_directions = np.vstack((np.eye(dim), axes[1].T, axes[2].T, random_axes))
    close(data["directions"], expected_directions, "Frozen direction order")
    close(np.linalg.norm(data["directions"], axis=1), np.ones(projection_count), "Axis normalization")
    indices = data["own_indices"]
    check(np.issubdtype(indices.dtype, np.integer) and np.all((indices >= 0) & (indices < projection_count)),
          "Fitted axis mapping")
    close(data["directions"][indices], axes.transpose(0, 2, 1), "Fitted own axes")
    with np.load(ROOT / "v191-step025/panel.npz", allow_pickle=False) as panel25:
        np.testing.assert_array_equal(data["anchor_selection"],
                                      panel25["anchor_order"][:len(data["anchor_selection"])])
    return reproducing_centers(cfg, data["centers"])


def check_fourth_sixth(data, cfg):
    d, gates = cfg["design"], cfg["engineering"]
    physical_K, k4, k6 = data["physical_K"], data["physical_k4"], data["physical_k6"]
    check((physical_K <= 1e-15).all() and (k4 <= 1e-15).all() and (k6 >= 0).all(),
          "Physical cumulant signs")
    close(physical_K, physical_K.swapaxes(-1, -2), "Physical K symmetry")
    close(physical_K[:, DIAG[0], DIAG[1]], k4[:, :DIMENSION], "Physical fixed-axis contractions",
          rtol=0, atol=gates["fourth_closure_abs"])
    close(data["projection_variance"], np.ones_like(k4), "Projection covariance",
          rtol=0, atol=gates["white_and_projection_cov_abs"])
    i = d["tail_direction_indices"]
    close(data["phase_k4"], k4[:, i], "Eight-phase fourth-order reference",
          rtol=0, atol=gates["fourth_closure_abs"])
    close(data["phase_k6"], k6[:, i], "Eight-phase sixth-order reference",
          rtol=0, atol=gates["sixth_closure_abs"])
    check(np.all(data["K"] <= 1e-15), "Model fourth-order signs")
    check((data["k4"] <= 0).all() and (data["k6"] >= 0).all(), "Model cumulant signs")
    close(data["K"][:, 0], np.zeros_like(physical_K), "Gaussian K")
    close(data["k4"][:, 0], np.zeros_like(k4), "Gaussian fourth order")
    close(data["k6"][:, 0], np.zeros_like(k6), "Gaussian sixth order")
    close(data["K"][:, 1], physical_K, "Complete E matched K", rtol=0,
          atol=gates["fourth_closure_abs"])
    close(data["k4"][:, 1], k4, "Complete E matched fourth projections", rtol=0,
          atol=gates["fourth_closure_abs"])
    source_count = cfg["observation"]["source_count"]
    sum_v_sq = -k4 / 1.5
    bound = 10*sum_v_sq**1.5
    check((k6 >= bound/np.sqrt(source_count) - 1e-15) & (k6 <= bound + 1e-15),
          "Physical fourth/sixth consistency")
    # Projected E is a same-variance mixture. For its projected axis factor
    # h=(w.T u)**2 in [0,1], E[h**2]**1.5 <= E[h**3] <= E[h**2].
    for j in (1, 2):
        total = -np.sum(data["K"][:, j], axis=(1, 2))
        delta_e = (total/(2*d["lambda_value"]))**.25
        check((delta_e > 0) & (delta_e < d["delta_cap"]), "Explicit mixture cap")
        kappa4_fraction = -data["k4"][:, j] / total[:, None]
        kappa6_fraction = data["k6"][:, j] / (16*d["lambda_value"]*delta_e[:, None]**6)
        check((kappa4_fraction >= 0) & (kappa4_fraction <= 1 + 1e-13),
              "Explicit projected fourth moment mass")
        check((kappa6_fraction >= kappa4_fraction**1.5 - 1e-12)
              & (kappa6_fraction <= kappa4_fraction + 1e-12), "Explicit projected sixth moment mass")
    close(data["E_H"], -data["K"][:, 1].sum(axis=(1, 2)), "Explicit full mass",
          atol=gates["fourth_closure_abs"], rtol=0)
    close(data["E1_H"], -data["K"][:, 2].sum(axis=(1, 2)), "Explicit compressed mass",
          atol=gates["fourth_closure_abs"], rtol=0)
    check(data["K"][:, 2] >= physical_K - gates["fourth_closure_abs"],
          "E1 signed tensor slice contribution")
    check(data["k4"][:, 2] >= k4 - gates["fourth_closure_abs"], "E1 signed projected fourth contribution")
    directions, axes, a = data["directions"], data["axes"], data["strengths"]
    dot = np.einsum("di,mik->mdk", directions, axes)
    delta = (a / (2*d["lambda_value"]))**.25
    expected4 = -np.einsum("mdk,mk->md", dot**4, a)
    expected6 = 16*d["lambda_value"]*np.einsum("mdk,mk->md", dot**6, delta**6)
    expected_slices = -np.einsum("mik,mjk,mk->mij", axes**2, axes**2, a)
    broadcast = lambda expected, actual: np.broadcast_to(expected, actual.shape)
    for label, expected, actual in (
        ("Axis model slices", expected_slices, data["K"][:, 3:]),
        ("Axis model fourth contractions", expected4, data["k4"][:, 3:]),
        ("Axis model sixth contractions", expected6, data["k6"][:, 3:]),
    ):
        close(actual, broadcast(expected, actual), label, rtol=0, atol=1e-12)

    norm = data["tensor_norm_ref_sq"]
    errors, excess = data["tensor_error_sq"], data["tensor_excess"]
    check((errors >= 0).all() and (norm > 0).all(), "Tensor norm signs")
    # Off-diagonal slice monomials x_i^2 x_j^2 appear six times in the full
    # rectangular fourth tensor. Full norm must also not exceed H**2.
    slice_lower = np.sum(physical_K[:, DIAG[0], DIAG[1]]**2, axis=1)
    slice_lower += 6*np.sum(physical_K[:, MIXED[0], MIXED[1]]**2, axis=1)
    mass_upper = np.sum(physical_K, axis=(1, 2))**2
    check((norm >= slice_lower - 1e-13) & (norm <= mass_upper + 1e-13),
          "Reference tensor absolute norm bounds")
    close(errors[:, 0], norm, "Gaussian tensor squared loss")
    check(np.sqrt(errors[:, 1]) <= gates["fourth_closure_abs"], "Full E tensor norm")
    # A source omitted from E1 contributes a positive rank-one summand in
    # pair-symmetric coordinates. Its sum of fourth weights bounds its norm.
    remainder_h = np.sum(data["K"][:, 2] - physical_K, axis=(1, 2))
    check(errors[:, 2] <= remainder_h**2 + 1e-13, "E1 tensor truncation bound")
    close(excess, errors - norm[:, None], "Definition of tensor excess")
    projected = -k4[:, data["own_indices"]]
    fitted_excess = np.sum(a**2 - 2*a*projected, axis=-1)
    close(excess[:, 3:], fitted_excess, "Orthogonal full tensor excess")


def check_tails(data, cfg):
    """Recompute Monte Carlo counts and rank-eight projected Gaussian mixtures."""
    from scipy.optimize import brentq
    from scipy.special import ndtr
    d, gates = cfg["design"], cfg["engineering"]
    truth, tail, coarse = data["physical_tail"], data["tails"], data["physical_coarse"]
    for value in (truth, tail, coarse):
        check((value[..., 0] > 0) & (value[..., 1] > value[..., 0]) &
              (value[..., 2] > 0) & (value[..., 2] < 1), "Tail values within domain")
    check(np.abs(truth - coarse) <= gates["tail_refinement_abs"], "Physical-tail grid refinement")
    check((data["tail_gaussian_variance"] > 0) & (data["tail_gaussian_variance"] <= 1),
          "Tail Gaussian remainder variance")
    direct = data["tail_direct_sources"]
    check(np.issubdtype(direct.dtype, np.integer) &
          (direct >= 0) & (direct <= cfg["observation"]["source_count"]),
          "Direct-source tail counts")
    check(data["tail_cdf_bound"] >= 0, "Negative reference integration bound")
    n = d["draws_per_center"]
    expected = np.stack((np.full_like(truth[..., 0], .05*n), np.full_like(truth[..., 0], .01*n),
                         n*truth[..., 2]), axis=-1)
    close(data["empirical_expected"], expected, "Expected tail counts")
    thresholds = np.concatenate((truth[..., :2], np.full_like(truth[..., :1], 3.)), axis=-1)
    counts = np.sum(np.abs(data["tail_counts_draws"][..., None]) > thresholds[:, None], axis=1)
    np.testing.assert_array_equal(counts, data["empirical_counts"])
    check(np.issubdtype(data["empirical_counts"].dtype, np.integer), "Tail count integer dtype")

    direction = data["directions"][d["tail_direction_indices"]]
    projection = np.einsum("wd,mdk->mwk", direction, data["axes"])
    lam = d["lambda_value"]
    delta = (data["strengths"] / (2*lam))**.25
    sign = 2*((np.arange(2**d["rank"])[:, None] >> np.arange(d["rank"])) & 1)-1

    def sf(x, mean, sd):
        return ndtr((-x+mean)/sd) + ndtr((-x-mean)/sd)

    for j, axes in enumerate(projection):
        for i, dot in enumerate(axes):
            displacement = dot * delta[j]
            means = sign @ displacement
            std = np.sqrt(1 - np.dot(displacement, displacement))

            def model_tail(q):
                return (1-lam)*sf(q, 0, 1) + lam*np.mean(sf(q, means, std))

            observed = tail[:, 3+j, i]
            target = np.array([brentq(lambda q: model_tail(q)-p, 0., 8., xtol=1e-13)
                               for p in (.05, .01)] + [model_tail(3.)])
            close(observed, np.broadcast_to(target, observed.shape), "Rank-eight tails",
                  rtol=0, atol=gates["tail_mixture_root_abs"])
    base = np.array([brentq(lambda q: sf(q, 0, 1)-p, 0., 8., xtol=1e-13)
                     for p in (.05, .01)] + [sf(3., 0, 1)])
    close(tail[:, 0], np.broadcast_to(base, tail[:, 0].shape), "Gaussian tails",
          rtol=0, atol=gates["tail_mixture_root_abs"])
    tail_known_answers()

SUMMARY_FIELDS = (
    "model", "metric", "n_centers", "mean_error", "error_lo95", "error_hi95",
    "mean_excess_vs_D", "excess_lo95", "excess_hi95", "better", "worse", "rmse_ratio_vs_D",
)


def check_intervals(path, data, cfg):
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        check(tuple(reader.fieldnames) == SUMMARY_FIELDS, "Summary columns")
        records = list(reader)
    unseen = slice(DIMENSION + 2*cfg["design"]["rank"], None)
    dev = data["K"] - data["physical_K"][:, None, :, :]
    k4 = (data["k4"] - data["physical_k4"][:, None, :])**2
    k6 = (data["k6"] - data["physical_k6"][:, None, :])**2
    n = len(data["centers"])
    draws = cfg["statistics"]["bootstrap_centers"]
    rng = np.random.default_rng(cfg["design"]["streams"]["intervals"])
    # Bootstrap entire centers and count multiplicities. This avoids importing
    # the reporting implementation, which gathers the samples explicitly.
    multiplicity = np.zeros((draws, n))
    samples = rng.integers(0, n, size=(draws, n))
    np.add.at(multiplicity, (np.repeat(np.arange(draws), n), samples.ravel()), 1/n)
    alpha = (1-cfg["statistics"]["confidence"])/2
    quantile = [alpha, 1-alpha]

    def stats_pair(loss, dense):
        diff = loss - dense
        return [np.mean(loss), *np.quantile(multiplicity @ loss, quantile),
                np.mean(diff), *np.quantile(multiplicity @ diff, quantile)]

    by_model = {}
    for model_index, name in enumerate(data["models"]):
        expected = {
            "diag_k4_mse": np.mean(dev[:, :, DIAG[0], DIAG[1]]**2, axis=-1),
            "mixed_k4_mse": np.mean(dev[:, :, MIXED[0], MIXED[1]]**2, axis=-1),
            "unseen_k4_mse": np.mean(k4[:, :, unseen], axis=-1),
            "unseen_k6_mse": np.mean(k6[:, :, unseen], axis=-1),
            "tensor_error_sq": data["tensor_error_sq"],
        }
        if model_index >= 3:
            indices = data["own_indices"][model_index-3]
            expected.update(own_k4_mse=k4[:, :, indices].mean(axis=-1),
                            own_k6_mse=k6[:, :, indices].mean(axis=-1))
        for j, column in enumerate(cfg["design"]["tail_statistics"]):
            expected[column + "_mae"] = np.abs(
                data["tails"][:, :, :, j] - data["physical_tail"][:, None, :, j]
            ).mean(axis=-1)
        for column, values in expected.items():
            loss, base = values[:, model_index], values[:, 0]
            by_model[str(name), column] = loss, base
    check(len(records) == len(by_model), "Summary entry count")
    for row in records:
        key = (row["model"], row["metric"])
        check(key in by_model, f"Unknown or repeated summary key: {key}")
        loss, dense = by_model.pop(key)
        check(int(row["n_centers"]) == n, f"Center counts for {key}")
        # Absolute tolerance below even the expected weakest sixth-order error
        # to detect normalized reporting errors in tiny moment scales.
        close([float(row[k]) for k in SUMMARY_FIELDS[3:9]], stats_pair(loss, dense),
              f"Center paired bootstrap for {key}", rtol=1e-8, atol=1e-26)
        check(int(row["better"]) == int(np.sum(loss < dense)) and
              int(row["worse"]) == int(np.sum(loss > dense)), f"Paired count check: {key}")
        if row["metric"].endswith(("_mse", "_sq")):
            close(float(row["rmse_ratio_vs_D"]), np.sqrt(loss.mean()/dense.mean()),
                  f"RMSE ratio for {key}", rtol=1e-8, atol=1e-14)
        else:
            check(not row["rmse_ratio_vs_D"], "MAE summaries use original units")
    check(not by_model, "Missing bootstrap rows")

def check_receipt(archive, cfg, record, data):
    check(record["panel_sha256"] == digest(archive / "panel.npz"), "Panel digest")
    check(record["summary_sha256"] == digest(archive / "summary.csv"), "Summary digest")
    fit_path = archive / "fit.npz"
    check(record["fit_sha256"] == digest(fit_path), "Pre-holdout fit digest")
    with np.load(fit_path, allow_pickle=False) as previous:
        check(set(previous.files) == {"axes", "strengths", "eigenvalues", "train_curves",
                                      "train_K", "train_rotation_k4"}, "Frozen fit arrays")
        for name in previous.files:
            np.testing.assert_array_equal(data[name], previous[name])
    source = record["source_closure"]
    for key, limit in (("source_sum", cfg["engineering"]["source_sum_rel"]),
                       ("band_gram", cfg["engineering"]["band_gram_rel"])):
        check(0 <= source[key] <= limit, f"Source gate: {key}")
    check(source["source_count"] == cfg["observation"]["source_count"], "Source support")

    admission = dict(step026_complete=True, step027_development=True, formal_step03=False)
    check(record["disposition"] == admission, "Handoff scope")
    numerical, resource, gate = record["numerical"], record["resources"], cfg["engineering"]
    tail_index = cfg["design"]["tail_direction_indices"]

    maxima = {
        "max_E_K4_error": data["E_K4_error"].max(),
        "max_K_archive_error": float(np.max(np.abs(data["train_K"] - historical_arrays()["physical_dev"]))),
        "max_E_tensor_residual": data["E_tensor_residual"].max(),
        "max_E_H_error": data["E_H_error"].max(),
        "max_projection_variance_error": float(np.abs(data["projection_variance"] - 1).max()),
        "max_phase_k4_error": float(np.abs(data["phase_k4"] - data["physical_k4"][:, tail_index]).max()),
        "max_phase_k6_error": float(np.abs(data["phase_k6"] - data["physical_k6"][:, tail_index]).max()),
        "max_tail_refinement": np.max(np.abs(data["physical_tail"] - data["physical_coarse"]), axis=(0, 1)),
        "max_tail_cdf_bound": np.max(data["tail_cdf_bound"], axis=(0,1)),
    }
    for name, limit in (
        ("max_K_archive_error", gate["fourth_closure_abs"]),
        ("max_E_K4_error", gate["fourth_closure_abs"]),
        ("max_E_tensor_residual", gate["fourth_closure_abs"]),
        ("max_E_H_error", gate["fourth_closure_abs"]),
        ("max_projection_variance_error", gate["white_and_projection_cov_abs"]),
        ("max_phase_k4_error", gate["fourth_closure_abs"]),
        ("max_phase_k6_error", gate["sixth_closure_abs"]),
        ("max_tail_refinement", gate["tail_refinement_abs"]),
        ("max_tail_cdf_bound", gate["tail_refinement_abs"][-1]),
    ):
        x = np.array(numerical[name])
        check(np.isfinite(x) & (x >= 0) & (x <= limit), f"Numerical gate: {name}")
        if name in maxima:
            close(x, maxima[name], f"Receipt statistic: {name}", rtol=1e-8, atol=1e-15)
    check(0 < resource["source_seconds"] < resource["wall_seconds"] <= gate["max_wall_seconds"],
          "Runtime budget")
    close(resource["source_seconds"], source["seconds"], "Source runtime receipt")
    check(0 < resource["peak_rss_bytes"] <= gate["max_rss_gib"]*1024**3, "Peak memory budget")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-dir", type=Path, required=True)
    archive = parser.parse_args().verify_dir
    cfg = load(CONFIG)
    record = load(archive / "verification.json")
    bind(cfg, record)
    with np.load(archive / "panel.npz", allow_pickle=False) as file:
        data = dict(file)
    previous, between_history, between_new = check_panel_geometry(data, cfg)
    overlap = record["overlap"]
    check(overlap["historical_unique_parameters"] == previous, "Archived point count")
    close(overlap["min_to_history"], between_history, "Historical overlap distance")
    close(overlap["min_between_new"], between_new, "Holdout spacing")
    check_legacy(data, cfg)
    print("PASS registration, archived LOO, panel geometry, independent fitting and NNLS KKT")
    check_fourth_sixth(data, cfg)
    check_tails(data, cfg)
    check_intervals(archive / "summary.csv", data, cfg)
    check_receipt(archive, cfg, record, data)
    print("PASS paired fourth/sixth cumulants, full tensor identities and independent tail replay")
    print("PASS paired center bootstrap, execution budgets, 02.7 development and sampling pauses")


if __name__ == "__main__":
    main()
