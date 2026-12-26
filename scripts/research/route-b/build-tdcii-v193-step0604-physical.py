#!/usr/bin/env python3
"""Physical dense LC5.4 reference regeneration on the exact archived G cohort."""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import runpy
import sys
from time import perf_counter

import numpy as np
from scipy.linalg import cholesky, cho_solve, lu_factor, lu_solve, solve_triangular

from sgwb_diffusion.likelihoods.tdcii_stationary_spectrum import stationary_component_psds
from sgwb_diffusion.physics.foreground import target_band_power


R = Path("results/research/route-b")
S = Path("scripts/research/route-b")
C = Path("configs/research/route-b")
HISTORY = R / "p66-tdcii-lc54"
SPECTRA = R / "v193-step0603/spectral-tables.npz"
OLD_ACTIONS = R / "v193-step0602/population-forward/streamed-actions.npz"
KERNEL = R / "p66-tdcii-lc57/kernel/kernel.npz"
CONFIG = C / "v193-step0602/protocol.json"
RAW_ANS = HISTORY / "known-answer.npz"
STABLE_ANS = HISTORY / "curvature.npz"


def digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def require(condition, name):
    if not condition:
        raise ValueError(name)


def rel(got, want):
    return float(np.linalg.norm(got - want) / np.linalg.norm(want))


def save_matrix(path, value):
    temp = path.with_suffix(".writing.npy")
    np.save(temp, value)
    temp.rename(path)


def layout_setup():
    scope = read(CONFIG)
    population = runpy.run_path(str(S / "audit-tdcii-v193-step0602-population.py"))
    context, old, kernel, dim, small, bins, positions, ids = population["build_context"](scope)
    require(dim == 4740 and small == 60 and len(ids) == 218547, "Frozen catalogue/layout")
    layout = scope["observational_layout"]
    size = layout["raw_samples_per_day"]
    windows = layout["fft_samples"]
    dt = layout["cadence_s"]
    require(layout["days"] == 2 and dt == 5.0 and size == 17280 and windows == 17214, "Frozen FFT window")
    require(np.array_equal(bins, np.arange(87, 482)) and np.array_equal(bins[positions], layout["projection_fft_bins"]),
            "Frozen frequency indices")
    reference = runpy.run_path(str(S / "verify-tdcii-v193-step0603-reference.py"))
    return context, old, kernel, dim, bins, positions, ids, layout, reference


def coherent_moments(context, old, kernel, dim, positions, ids):
    """Rebuild the complete low-band Gram, including off-day and pseudo terms."""
    band_count = len(kernel["populated_band_indices"])
    moments = np.zeros((band_count, dim, dim))
    small_indices = np.arange(dim).reshape(2, -1, 6)[:, positions].ravel()
    source_visits = np.zeros(len(ids), dtype=int)
    old["coefficient_batches"].__globals__["DIM"] = dim
    feed = old["coefficient_batches"](context, kernel, np.arange(dim // 12))
    # Recompute independent full-band actions on prior stage's three frozen probes.
    prior = load(OLD_ACTIONS)
    probes = prior["probes"]
    direct = np.zeros((band_count, len(probes), dim))
    for band, take, cols, pos, neg in feed:
        source_visits[take] += 1
        cosine, sine = (old["pack"](signal).reshape(len(take), -1)
                        for signal in (pos + neg, 1j * (pos - neg)))
        moments[band][np.ix_(cols, cols)] += (cosine.T @ cosine + sine.T @ sine) / 2
        vec = probes[:, cols]
        direct[band][:, cols] += ((vec @ cosine.T) @ cosine + (vec @ sine.T) @ sine) / 2
    require(np.all(source_visits == 1), "Physical source roster duplicate or omitted")
    corner = moments[:, small_indices[:, None], small_indices]
    checked = dict(
        small_projected_moments_relative=rel(corner, kernel["band_covariance"]),
        full_dense_vs_canonical_direct_actions_relative=rel(moments @ probes.T, direct.transpose(0,2,1)),
        full_direct_vs_prior_operator_relative=rel(direct, prior["moments_by_band"]),
    )
    require(max(checked.values()) <= 1e-10, f"Unexpected coherent response mismatch: {checked}")
    return moments, small_indices, checked


def relative_density(delta, y0, independent=True):
    """Evaluate exact Gaussian center ratios via precision-change resolvent."""
    delta = (delta + delta.T) / 2
    mat = delta.copy()
    mat.flat[::len(mat) + 1] += 1.
    chol = cholesky(mat, lower=True, check_finite=False)
    move = delta @ y0
    value = -np.log(chol.diagonal()).sum() + 0.5*np.sum(move * cho_solve((chol, True), y0), axis=0)
    if independent:
        lu, perm = lu_factor(mat, check_finite=False)
        diag = lu.diagonal()
        require((np.count_nonzero(diag < 0) + np.count_nonzero(perm != np.arange(len(mat)))) % 2 == 0,
                "Nonpositive LU determinant")
        alt = -0.5*np.log(np.abs(diag)).sum() + 0.5*np.sum(move * lu_solve((lu, perm), y0), axis=0)
    else:
        alt = value
    return value, alt


def diagonal_factor(matrix):
    diagonal = np.diag(matrix)
    require(np.all(diagonal > 0), "Nonpositive diagonal")
    scales = np.sqrt(diagonal)
    norm = matrix / scales[:,None] / scales[None,:]
    return cholesky((norm+norm.T)/2, lower=True, check_finite=False), scales


def center_chart(covariance, observations, xyz_repeats):
    chol, scale = diagonal_factor(covariance)
    y0 = solve_triangular(chol, observations.T / scale[:,None], lower=True, check_finite=False)
    xyz_jacobian = xyz_repeats*np.log(6.)
    quadratic = np.sum(y0**2, axis=0)
    logdet = 2*np.log(scale).sum() + 2*np.log(chol.diagonal()).sum()
    density = xyz_jacobian - 0.5*(len(covariance)*np.log(2*np.pi) + logdet + quadratic)
    return chol, scale, y0, density, quadratic, logdet, xyz_jacobian


def congruence(change, chol, scale):
    delta = change / scale[:,None] / scale[None,:]
    half = solve_triangular(chol, delta, lower=True, check_finite=False)
    return solve_triangular(chol, half.T, lower=True, check_finite=False)


def references(out, theta, obs, mini):
    d = obs.shape[-1]
    obs_small = obs[:, mini]
    center = np.load(out/"cov-0.npy", allow_pickle=False)
    small_center = center[np.ix_(mini, mini)]
    chart = center_chart(center, obs, d//3)
    small_chart = center_chart(small_center, obs_small, len(mini)//3)
    full, full_lu, small, small_lu, absolute = [], [], [], [], []
    full0, small0 = chart[3], small_chart[3]
    for row in range(len(theta)):
        c = np.load(out / f"cov-{row}.npy", allow_pickle=False)
        dc = c - center
        r, lu = relative_density(congruence(dc, *chart[:2]), chart[2])
        rs, lus = relative_density(congruence(dc[np.ix_(mini, mini)], *small_chart[:2]), small_chart[2])
        full.append(r)
        full_lu.append(lu)
        small.append(rs)
        small_lu.append(lus)
        absolute.append(center_chart(c, obs, d//3)[3])
        print(f"raw reference {row+1}/{len(theta)}", flush=True)
    full = np.array(full)
    full_lu = np.array(full_lu)
    small = np.array(small)
    small_lu = np.array(small_lu)
    full_new = full+full0
    small_new = small+small0
    stable = load(STABLE_ANS)
    stable_full = stable["full_stable_reference"]
    stable_small = stable["marginal_stable_reference"]
    a,b = np.triu_indices(len(theta), 1)
    independent_pair = float(np.max(np.abs((full-full_lu)[a] - (full-full_lu)[b])))
    older_full_pair = float(np.max(np.ptp(full_new - stable_full, axis=0)))
    older_small_pair = float(np.max(np.ptp(small_new - stable_small, axis=0)))
    small_double = float(np.max(np.ptp(small-small_lu, axis=0)))
    require(independent_pair<=.01 and older_full_pair<=.01 and older_small_pair<=1e-7 and small_double<=1e-7,
            "Raw reference or historical overlap exceeds registered accuracy")
    np.savez_compressed(
        out/"raw-reference.npz", theta=theta, small_indices=mini, pair_indices=np.stack((a,b),axis=1),
        full_center_density=full0, full_centered_cholesky=full, full_centered_lu=full_lu,
        full_absolute_direct=np.array(absolute), full_stable_reference=full_new,
        small_center_density=small0, small_centered_cholesky=small, small_centered_lu=small_lu,
        small_stable_reference=small_new, G_observations_60=obs_small,
        full_center_quadratic=chart[4], small_center_quadratic=small_chart[4],
        full_center_logdet=chart[5], small_center_logdet=small_chart[5],
    )
    return dict(max_cholesky_lu_pair_nat=independent_pair, max_small_cholesky_lu_pair_nat=small_double,
                max_historical_pair_nat=older_full_pair, max_historical_small_pair_nat=older_small_pair,
                max_historical_absolute_nat=float(np.max(np.abs(full_new-stable_full))),
                max_historical_small_absolute_nat=float(np.max(np.abs(small_new-stable_small))),
                max_absolute_vs_center_relative_nat=float(np.max(np.abs(np.array(absolute)-full_new))),
                full_xyz_raw_density_jacobian_nat=float(chart[6]), small_xyz_raw_density_jacobian_nat=float(small_chart[6]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--matrices-only", action="store_true")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    context, old, kernel, dim, bins, positions, ids, layout, ref = layout_setup()
    spectra = load(SPECTRA)
    archive = load(RAW_ANS)
    theta = archive["theta"]
    obs = archive["G_observations"]
    hist = read(HISTORY / "generator.json")
    require(theta.shape == (26,10) and obs.shape == (64,4740)
            and np.isfinite(obs).all() and np.isfinite(theta).all(), "Frozen LC5.4 matrix/observations")
    require([hashlib.sha256(x.tobytes()).hexdigest() for x in obs] == hist["realization_value_hashes"][:len(obs)],
            "Wrong or reordered historical LC5.4 observations")
    moments, mini, source_checks = coherent_moments(context, old, kernel, dim, positions, ids)
    h = spectra["hubble_si"].item()
    anchor = spectra["theta"][0]
    require(not any(np.array_equal(anchor, v) for v in theta), "Historical anchor unexpectedly in evaluation nodes")
    nodes = np.vstack((anchor, theta))
    ratios = target_band_power(kernel["band_edges_hz"], nodes[:,2:6], h,
                               kernel["reference_frequency_hz"].item(),
                               order=kernel["quadrature_order"].item())[:,kernel["populated_band_indices"]]
    ratios /= kernel["uncut_catalogue_power"]
    print(f"coherent source moments {perf_counter()-start:.2f}s", flush=True)
    nraw,nfft,dt = (layout[k] for k in ("raw_samples_per_day","fft_samples","cadence_s"))
    covariance_builder = ref["dense_band_periodic"]
    core_paths, records = [], []
    for node, (p, ratio) in enumerate(zip(nodes, ratios, strict=True)):
        before = perf_counter()
        components = stationary_component_psds(spectra, p, h)
        stationary = sum(components.values())
        c = covariance_builder(stationary.conj()/(2*dt),nraw,nfft,bins)
        c += np.einsum("b,bij->ij", ratio, moments)
        c = (c + c.T) / 2
        require(np.isfinite(c).all() and np.all(np.diag(c)>0), f"Nonfinite/nonpositive covariance at {node}")
        path = out/("anchor.npy" if node == 0 else f"cov-{node-1}.npy")
        save_matrix(path, c)
        core_paths.append(path)
        records.append(dict(file=path.name, theta=p.tolist(), sha256=digest(path), elapsed_s=perf_counter()-before))
        print(f"built {path.name} {perf_counter()-before:.2f}s", flush=True)
    del moments
    pinned = [RAW_ANS, STABLE_ANS, SPECTRA, OLD_ACTIONS, CONFIG, KERNEL]
    report = dict(
        passed=True, source_count=len(ids), source_ids_sha256=hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),
        reference_scope="Exact dense periodic two-day equal-arm TDC II covariance on old Triangle source renderer",
        layout="C order [day,frequency,part,channel], Re(U XYZ) then -Im(U XYZ) per bin",
        source_checks=source_checks, pinned_input_sha256={str(p):digest(p) for p in pinned},
        matrices=records, full_dimension=dim, small_dimension=len(mini), n_observations=len(obs),
        n_theta=len(theta), near_pair_count=171, far_pair_count=154,
        independent_physical_confirmation_opened=False,
        legacy_sampling={"LC5.9_formal_paused":True,"P6.6.6_original_paused":True},
        script_sha256=digest(__file__),
    )
    if not args.matrices_only:
        report["density"] = references(out,theta,obs,mini)
        report["raw_reference_sha256"] = digest(out/"raw-reference.npz")
    report["wall_s"] = perf_counter()-start
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report["peak_rss_bytes"] = rss*(1 if sys.platform == "darwin" else 1024)
    (out/"physical-reference.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
