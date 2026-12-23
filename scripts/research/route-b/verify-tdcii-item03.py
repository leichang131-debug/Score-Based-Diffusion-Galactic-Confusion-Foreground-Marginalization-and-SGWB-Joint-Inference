#!/usr/bin/env python3
"""Independently verify the frozen v1.9.1 Item 03 extrapolation panel."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import resource
import runpy
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.spatial import cKDTree
from scipy.special import expit
from scipy.stats import t

S = Path("scripts/research/route-b")
C = Path("configs/research/route-b")
R = Path("results/research/route-b")
CONFIG = C / "tdcii-v191-item03.json"
REDO = R / "v191-step028-redo"
ORACLE_FILE = R / "p66-tdcii-lc57/kernel/kernel.npz"
PARENT = R / "v191-step027/panel.npz"
PRESSURE_PRIOR = S / "verify-tdcii-pressure-0210.py"
DIM = 60
SEEDS = [2612692931, 2612692932]
ITEM03 = 2612691904
SEALED04 = 2612691905
PAUSED = {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True}
LOG10 = np.log(10.)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def array(path, *fields):
    with np.load(path, allow_pickle=False) as f:
        return {field: f[field] for field in fields or f.files}


def numeric_hash(row, dtype="<f8"):
    return hashlib.sha256(np.ascontiguousarray(row, dtype=dtype).tobytes()).hexdigest()


def require(condition, message):
    if not np.all(condition):
        raise ValueError(message)


def compare(actual, expected, tolerance, name):
    a = np.asarray(actual)
    b = np.asarray(expected)
    require(a.shape == b.shape, f"Shape mismatch in {name}: {a.shape} / {b.shape}")
    np.testing.assert_allclose(a, b, atol=tolerance, rtol=0., err_msg=name)
    return float(np.max(np.abs(a-b))) if a.size else 0.


def git(*args):
    return subprocess.check_output(["git", *args])


def ancestor(old, new):
    require(subprocess.run(["git", "merge-base", "--is-ancestor", old, new],
                           check=False).returncode == 0, "Missing preregistration ancestry")


def symmetric(x):
    return 0.5*(x+x.swapaxes(-1, -2))


class IndependentKernel:
    """Integrate the Galactic spectrum and project sky derivatives independently."""

    def __init__(self, kernel, scale):
        self.k = kernel
        self.scale = np.asarray(scale)
        self.divisor = scale[:, None]*scale
        self.frequency = kernel["freq"]
        self.log_f_over_pivot = np.log(self.frequency/.001)
        self.bands = kernel["populated_band_indices"]
        x, w = np.polynomial.legendre.leggauss(int(kernel["quadrature_order"]))
        edges = np.log(kernel["band_edges_hz"])
        width = (edges[1:]-edges[:-1])[self.bands]
        logfreq = edges[self.bands, None] + .5*width[:, None]*(1+x)
        self.logx = logfreq-np.log(kernel["reference_frequency_hz"])
        self.integration = (.5*width[:, None]*w*3*kernel["hubble_si"]**2
                            / (4*np.pi**2)*np.exp(-2*logfreq))
        self.transfer_h = kernel["transfer"].conj()
        self.transfer_t = np.ascontiguousarray(kernel["transfer"].T)
        self.cw = kernel["gw"].conj()
        self.prefactor = 1/(float(kernel["n"])*float(kernel["dt"]))

    def project(self, spectrum):
        # Evaluate all ordered channel pairs, without the production triangular loop.
        weighted = spectrum[:, None, None]*self.cw
        matrix = np.einsum("af,fij,fb->aibj", self.transfer_h, weighted, self.transfer_t,
                           optimize=True).real.reshape(DIM, DIM)*self.prefactor
        return symmetric(matrix)

    def evaluate(self, theta, vectors=None):
        k = self.k
        knee = LOG10*theta[4] + theta[5]*self.logx
        integrand = self.integration*np.exp(
            LOG10*theta[2]+theta[3]*self.logx-np.logaddexp(0., knee))
        power = integrand.sum(axis=1)
        ratio = power/k["uncut_catalogue_power"]
        foreground = np.tensordot(ratio, k["band_covariance"], axes=1)
        ast = 10.**theta[6]*np.exp(theta[7]*self.log_f_over_pivot)
        x = self.frequency/10.**theta[9]
        sound = 10.**theta[8]*x**3*(7/(4+3*x*x))**3.5
        covariance = (theta[0]**2*k["acc"]+theta[1]**2*k["oms"]
                      +foreground+self.project(ast+sound))
        cov = symmetric(covariance)/self.divisor
        fg = symmetric(foreground)/self.divisor
        if vectors is None:
            return cov, fg, np.sqrt(ratio), None, None, None
        sigmoid = expit(knee)
        gal_derivative = np.stack((
            LOG10*power,
            (integrand*self.logx).sum(axis=1),
            (-LOG10*integrand*sigmoid).sum(axis=1),
            (-integrand*sigmoid*self.logx).sum(axis=1),
        ))
        dp = vectors[:, 2:6] @ gal_derivative
        fg_dot = np.tensordot(dp/k["uncut_catalogue_power"], k["band_covariance"], axes=1)
        sky = np.stack((self.project(LOG10*ast),
                        self.project(ast*self.log_f_over_pivot),
                        self.project(LOG10*sound),
                        self.project(LOG10*sound*(-3 + 21*x*x/(4+3*x*x)))))
        d_cov = (fg_dot + np.tensordot(vectors[:, 6:10], sky, axes=1)
                 + (2*theta[0]*vectors[:, 0])[:, None, None]*k["acc"]
                 + (2*theta[1]*vectors[:, 1])[:, None, None]*k["oms"])
        return (cov, fg, np.sqrt(ratio), symmetric(d_cov)/self.divisor,
                symmetric(fg_dot)/self.divisor, dp/(2*power))


class IndependentDensity:
    """Read the frozen B states and evaluate signed-normal terms directly."""

    def __init__(self, parent, prior):
        self.parent = parent
        self.prior = prior
        self.kernel = IndependentKernel(array(ORACLE_FILE), parent["scale"])
        self.oracle = runpy.run_path(str(S/"verify-tdcii-risk-development.py"))
        self.old_oracle = runpy.run_path(str(S/"verify-tdcii-v191-step028.py"))
        self.fourth_oracle = runpy.run_path(str(S/"verify-tdcii-v191-step028-redo.py"))
        self.mass = prior["dictionary"]["lambda_value"]
        self.options = dict(cap=prior["dictionary"]["delta_limit"],
                            residual_logit_limit=prior["post_screen"]["residual_logit_limit"])
        self.states = [array(REDO/f"weights/physical-B-{seed}.npz") for seed in SEEDS]
        self.anchor = array(REDO/"weights/physical-anchor.npz")
        self.scales = read(REDO/"fit-scales.json")["screening"]
        self.bounds = np.asarray(prior["design"]["bounds"])
        self.width = np.ptp(self.bounds, axis=1)
        self.raw = parent["raw_basis"]
        self.basis = parent["basis"]
        self.constant = DIM*np.log(2*np.pi)/2 + np.log(parent["scale"]).sum()

    def features(self, theta):
        return 2*(theta-self.bounds[:, 0])/self.width-1

    def at(self, theta, obs):
        cov, *_ = self.kernel.evaluate(theta)
        lower = np.linalg.cholesky(cov)
        z0 = solve_triangular(lower, obs.T, lower=True).T
        ell = -.5*(z0*z0).sum(axis=1)-np.log(lower.diagonal()).sum()-self.constant
        axes = solve_triangular(lower, self.raw.T, lower=True).T @ self.basis
        axes /= np.linalg.norm(axes, axis=1)[:, None]
        z = z0 @ self.basis
        out = [ell]
        for state in self.states:
            shape = self.oracle["frozen_shape"](self.features(theta), np.zeros(10),
                                                self.anchor, state, self.options)
            ratio, *_ = self.oracle["direct_positive"](
                z, np.zeros_like(z), axes, np.zeros_like(axes), shape, self.mass)
            out.append(ell+ratio)
        return np.column_stack(out)

    @staticmethod
    def reference_score(observation, covariance, directions):
        lower = np.linalg.cholesky(covariance)
        precision = cho_solve((lower, True), np.eye(DIM))
        weighted = observation @ precision
        trace = np.einsum("ij,kij->k", precision, directions)
        return .5*(np.einsum("ri,kij,rj->rk", weighted, directions, weighted,
                             optimize=True)-trace)

    def center(self, theta, observations, directions):
        cov, fg, amp, tangent, fg_tangent, log_amp = self.kernel.evaluate(theta, directions)
        base_score = self.reference_score(observations, cov, tangent)
        lo = np.linalg.cholesky(cov)
        z0 = solve_triangular(lo, observations.T, lower=True).T
        ell = -.5*(z0*z0).sum(axis=1)-np.log(lo.diagonal()).sum()-self.constant
        values = np.vstack((observations, self.raw))
        chart, chart_dot = self.old_oracle["whiten_fixed_observation"](cov, tangent, values, self.basis)
        z, raw_axes = chart[:len(observations)], chart[len(observations):]
        z_dot, raw_axes_dot = chart_dot[:len(observations)], chart_dot[len(observations):]
        norm = np.linalg.norm(raw_axes, axis=1)
        axes = raw_axes/norm[:, None]
        radial = np.einsum("ikd,id->ik", raw_axes_dot, axes)
        axes_dot = (raw_axes_dot-radial[..., None]*axes[:, None])/norm[:, None, None]
        feature = self.features(theta)
        by_state, densities, strength, displacement = [], [], [], []
        for state in self.states:
            selected = []
            for k, vector in enumerate(directions):
                shape = self.oracle["frozen_shape"](feature, 2*vector/self.width,
                                                    self.anchor, state, self.options)
                out = self.oracle["direct_positive"](z, z_dot[:, k], axes, axes_dot[:, k],
                                                     shape, self.mass)
                ratio, residual, weight = out
                selected.append(base_score[:, k]+residual)
                if k == 0:
                    densities.append(ell+ratio)
                    strength.append(weight)
                    displacement.append(shape[0])
            by_state.append(np.stack(selected, axis=-1))
        return dict(cov=cov, fg=fg, amp=amp, tangent=tangent, fg_tangent=fg_tangent, log_amp=log_amp,
                    ell=ell, base_score=base_score, axes=axes, strength=np.stack(strength),
                    displacement=np.asarray(displacement),
                    scores=np.stack(by_state, axis=1), densities=np.stack(densities, axis=-1))


def center_table(cfg):
    all_theta, pair_namespaces = [], []
    for layer, spec in enumerate(cfg["strata"]):
        region = np.asarray(spec["physical_bounds"])
        require(region.shape == (10, 2) and (np.ptp(region, axis=1) >= 0).all(),
                "Malformed pressure/extrapolation box")
        rng = np.random.Generator(np.random.PCG64([ITEM03, layer, 1]))
        draws = rng.random((spec["centers"], 10))
        all_theta.append(region[:, 0]+np.ptp(region, axis=1)*draws)
        key = np.random.SeedSequence([ITEM03, layer, 2]).generate_state(1, dtype=np.uint64)[0]
        require(spec["center_namespace"] == [ITEM03, layer, 1]
                and spec["pair_namespace"] == int(key)
                and spec["inference_namespace"] == [ITEM03, layer, 3],
                "Substream is outside Item 03 namespace")
        pair_namespaces.append(key)
    return all_theta, np.asarray(pair_namespaces, dtype=np.uint64)


def validate_header(root, config_path):
    cfg = read(config_path)
    digest = sha(config_path)
    commit = git("log", "-1", "--format=%H", "--", str(config_path)).decode().strip()
    require(commit and git("show", f"{commit}:{config_path}") == config_path.read_bytes(),
            "Item 03 requires byte-identical committed config")
    rec = read(root/"registration.json")
    require(rec["protocol_sha256"] == digest and rec["protocol_commit"] == commit,
            "Output belongs to another protocol")
    registered = rec["remote_registration_ancestor"]
    ancestor(commit, registered)
    ancestor(registered, "refs/remotes/origin/main")
    if "base_revision" in cfg:
        ancestor(cfg["base_revision"], commit)
    require(cfg["streams"]["item_03"] == ITEM03,
            "Historical v1.9.1 Item 03 namespace changed")
    before = read(C/"tdcii-v19-step01.json")
    known_roots = before["randomness"]["namespaces"]
    require(known_roots["step_03_domain_checks_reserved"] == ITEM03
            and known_roots["later_confirmation_reserved"] == SEALED04
            and cfg["sealed_streams"]["item_04_and_later"] == [SEALED04]
            and cfg["streams"]["audit_projection"] == [ITEM03, len(cfg["strata"]), 4],
            "Original item 01 random namespaces changed")
    phase = cfg["phase_policy"]
    require(phase["allow_generation"] == ["step_03_extrapolation"]
            and phase["active_stream"] == rec["active_stream"] == "step_03_extrapolation"
            and not phase["item_04_opened"] and not rec["item_04_opened"]
            and phase["sampling"] == rec["sampling"] == PAUSED, "Phase 04 and long-chain seals changed")
    pressure_result = read(Path(cfg["pressure_reference"])/"decision.json")
    require(pressure_result["eligible_for_item_03_execution"]
            and pressure_result["step_02_10_handoff_passed"] and not pressure_result["item_03_opened"]
            and pressure_result["sampling"] == PAUSED, "Item 02.10 handoff must already pass")
    require(pressure_result["verified_file_sha256"]["physical.npz"] == cfg["pressure_payload_sha256"],
            "Item 02.10 pressure archive identity")
    formal = read(C/"tdcii-v191-step029-formal.json")
    require(cfg["physical"] == formal["physical"]
            and list(cfg["physical"]["seed_order"]) == SEEDS,
            "Item 03 must preserve 02.9 physical tolerances and model pair")
    for name, expected in cfg["pinned_sha256"].items():
        require(sha(name) == expected, f"Changed frozen dependency: {name}")
    for name, expected in formal["sample_lock"]["pinned_inputs_sha256"].items():
        require(sha(name) == expected, f"Changed frozen model or development scale: {name}")
    return cfg, rec


def basic_panel(data, cfg, prior):
    counts = [s["centers"] for s in cfg["strata"]]
    offsets = np.r_[0, np.cumsum(counts)]
    n, r = int(offsets[-1]), cfg["design"]["repeats"]
    shapes = {
        "theta": (n, 10), "stratum_index": (n,), "center_index": (n,),
        "obs": (n, r, 2, DIM), "stationary": (n, r, DIM),
        "base_loglike": (n, r, 2), "candidate_loglike": (n, r, 2, 2),
        "teacher": (n, r, 2), "base_score": (n, r, 2), "candidate_score": (n, r, 2, 2),
        "direction_teacher": (n, r, 2, 13), "direction_base_score": (n, r, 2, 13),
        "direction_candidate_score": (n, r, 2, 2, 13), "directions": (13, 10),
        "physical": (n, r, 2, 3), "fourth": (n, 2, 4),
        "draw_hashes": (n, r, 6), "covariance": (n, DIM, DIM),
        "covariance_tangent": (n, DIM, DIM), "foreground_covariance": (n, DIM, DIM),
        "physical_K": (n, DIM, DIM), "physical_b": (n, 64), "physical_k4": (n, 24),
        "projection_directions": (24, DIM), "tensor_norm_sq": (n,),
    }
    for key, shape in shapes.items():
        require(data[key].shape == shape, f"Wrong archived denominator: {key}")
    for name, values in data.items():
        if values.dtype.kind in "fc":
            require(np.isfinite(values).all(), f"Nonfinite archive values in {name}")
    for narrow, panel in (("teacher", "direction_teacher"), ("base_score", "direction_base_score"),
                          ("candidate_score", "direction_candidate_score")):
        np.testing.assert_array_equal(data[narrow], data[panel][..., 1])
    np.testing.assert_array_equal(data["stratum_index"], np.repeat(np.arange(len(counts)), counts))
    np.testing.assert_array_equal(data["center_index"], np.concatenate([np.arange(c) for c in counts]))
    targets, pair_namespaces = center_table(cfg)
    np.testing.assert_array_equal(data["theta"], np.vstack(targets))
    np.testing.assert_array_equal(data["seeds"], SEEDS)
    np.testing.assert_array_equal(data["pair_labels"], ["G", "P"])
    np.testing.assert_array_equal(data["stratum_names"], [s["name"] for s in cfg["strata"]])
    np.testing.assert_array_equal(data["pair_namespaces"], pair_namespaces)
    parent = array(REDO/"physical.npz", "scale", "basis", "raw_basis", "directions", "source_ids", "theta", "partition")
    np.testing.assert_array_equal(data["directions"], parent["directions"])
    np.testing.assert_array_equal(data["direction"], parent["directions"][1:2])
    for key in ("scale", "basis", "source_ids"):
        np.testing.assert_array_equal(data[key], parent[key])
    require(len(np.unique(data["source_ids"])) == cfg["physical"]["source_count"],
            "Source ID count or identity changed")
    options = cfg["physical"]
    checks = {
        "covariance_closure": options["covariance_tolerance"],
        "tensor_closure": prior["numeric"]["normalized_moment_abs"],
        "teacher_replay_error": options["numerical_replay_tolerance"],
    }
    for key, tol in checks.items():
        require(np.max(data[key]) <= tol, f"Frozen numerical tolerance: {key}")
    require(data["minimum_conditional_eigenvalue"] > 0, "P stationary covariance is not positive")
    gmax = compare(data["direction_teacher"][:, :, 0], data["direction_base_score"][:, :, 0],
                   options["numerical_replay_tolerance"], "All-direction exact G score")
    g = data["direction_base_score"][:, :, 1, 1, None]
    b = data["direction_candidate_score"][:, :, 1, :, 1]
    true = data["direction_teacher"][:, :, 1, 1, None]
    nll = (data["base_loglike"][..., None]-data["candidate_loglike"])/DIM
    risk = np.stack(((b-true)**2-(g-true)**2, nll[:, :, 1], nll[:, :, 0]), axis=-1)
    riskmax = compare(risk, data["physical"], 2e-10, "Raw paired risk")
    return parent, offsets, risk, dict(
        n_centers=n, pairs=n*r, same_scale_source_ids=numeric_hash(data["source_ids"], "<i8"),
        exact_g_teacher_max_abs=gmax, physical_risk_max_abs=riskmax,
        covariance_closure=float(data["covariance_closure"].max()),
        minimum_P_conditional_eigenvalue=float(data["minimum_conditional_eigenvalue"].min()))


def historical_panels(cfg, pressure_path):
    base = [
        R/"v191-step028-redo/physical.npz", R/"v191-step028/physical.npz", PARENT,
        R/"v191-step024/pilot.npz", R/"v191-step028-risk-calibration/physical.npz",
        R/"v191-step028-risk-calibration/special-target.npz",
        R/"v191-step028-risk-calibration/special-neighbors.npz",
        R/"v191-step028-risk-development-b/physical.npz",
        R/"v191-step029-formal/physical.npz",
        R/"v191-step0210-pressure-development/physical.npz", pressure_path
    ]
    return base


def audit_dedup(data, cfg, prior, pressure_path):
    flags = ["draw_hashes", "observation_hashes", "observation_scaled_hashes",
             "foreground_hashes", "stationary_hashes"]
    history_sets = {key: set() for key in flags[1:]}
    previous = [set() for _ in range(6)]
    historical_theta = []
    historical = historical_panels(cfg, pressure_path)
    for path in historical:
        with np.load(path, allow_pickle=False) as source:
            historical_theta.append(source["theta"])
            if "draw_hashes" in source.files:
                hashes = source["draw_hashes"]
                if hashes.ndim == 2 and hashes.shape[0] == 6:
                    hashes = hashes.T
                require(hashes.shape[-1] == 6, f"Archived latent namespace changed: {path}")
                for i in range(6):
                    previous[i].update(hashes[..., i].ravel().tolist())
            if "stationary_scaled_hashes" in source:
                previous[5].update(source["stationary_scaled_hashes"].ravel().tolist())
            for key in history_sets:
                if key in source.files:
                    history_sets[key].update(source[key].ravel().tolist())

    current = data["theta"]
    unit = np.ptp(prior["design"]["bounds"], axis=1)
    scaled = current/unit
    eps = cfg["physical"]["near_duplicate_prior_fraction"]
    nearest_historical = cKDTree(np.vstack(historical_theta)/unit).query(scaled, p=np.inf)[0]
    closest_self = cKDTree(scaled).query(scaled, k=2, p=np.inf)[0][:, 1]
    require(min(nearest_historical.min(), closest_self.min()) > eps,
            "Center reused from Item 03 or earlier training and screening")
    # Functional check considers all earlier registered parameter histories the
    # production chart already audits, in addition to explicit panel joins above.
    history = runpy.run_path(str(S/"run-tdcii-v191-step027.py"))
    _, _, standard = history["parameter_history"](read(C/"tdcii-v191-step027.json"), current)
    positions = data["draw_hashes"]
    all_new = []
    for k in range(6):
        seen = set(positions[..., k].ravel().tolist())
        require(len(seen) == positions[..., k].size and not seen & previous[k],
                f"Duplicate realization in latent role {k}")
        all_new.append(len(seen))
    require(len(set(positions[..., :3].ravel())) == positions[..., :3].size,
            "Instrument/background draw collide across roles")
    for key, past in history_sets.items():
        raw = data[key].ravel()
        new = set(raw.tolist())
        require(len(new) == raw.size and not new & past, f"Overlap with {key}")
    y = data["obs"].reshape(-1, DIM)
    noise = data["stationary"].reshape(-1, DIM)
    for values, key in ((y, "observation_scaled_hashes"), (y*data["scale"], "observation_hashes"),
                        (noise*data["scale"], "stationary_hashes")):
        np.testing.assert_array_equal([numeric_hash(row) for row in values], data[key].ravel())
    np.testing.assert_array_equal([numeric_hash(row) for row in noise], positions[..., 5].ravel())
    return dict(history_panels=[str(path) for path in historical],
                comparable_historical_centers=int(sum(map(len, historical_theta))),
                minimum_nearest_history_scaled_Linf=float(nearest_historical.min()),
                minimum_internal_scaled_Linf=float(closest_self.min()), standard_history=standard,
                all_current_latent_unique=all_new, recomputed_observation_hashes=2*len(y),
                recomputed_noise_hashes=2*len(noise))


def replay_latents(data, offsets, cfg, repeat_sample=(0, -1)):
    tags = cfg["physical"]["source_and_component_tags"]
    keys = ("acc", "oms", "sgwb", "P_phase", "G_coeff")
    r, source_count = data["obs"].shape[1], len(data["source_ids"])
    namespaces = data["pair_namespaces"]
    count = np.zeros(5, dtype=int)
    reps = {idx%r for idx in repeat_sample}
    for layer, (first, end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        root = int(namespaces[layer])
        for i in range(first, end):
            for repeat in range(r):
                for j, key in enumerate(keys):
                    if j >= 3 and repeat not in reps:
                        continue
                    rng = np.random.Generator(np.random.PCG64([root, i-first, repeat, tags[key]]))
                    if j < 3:
                        value = rng.standard_normal(DIM)
                    elif j == 3:
                        value = rng.uniform(0, 2*np.pi, source_count)
                    else:
                        value = rng.standard_normal((source_count, 2))/np.sqrt(2)
                    require(numeric_hash(value) == data["draw_hashes"][i, repeat, j],
                            f"Latent replay mismatch {i}, replicate {repeat}, {key}")
                    count[j] += 1
    return dict(replayed_by_latent_role=dict(zip(keys, count.tolist(), strict=True)),
                source_phase_repeat_indices=sorted(reps))


def independent_moments(diag, data, feature, i, model):
    a = feature["axes"]
    strength = feature["strength"]
    all_axes = np.vstack((data["projection_directions"], a, diag["tail_directions"]))
    projected = a @ all_axes.T
    candidate4 = -(strength @ projected**4)
    candidate6 = 8*feature["displacement"][:, None]**2*(strength @ projected**6)
    exact = diag["physical_k4_all"][i]
    gram = (a@a.T)**4
    fitted = np.einsum("si,ij,sj->s", strength, gram, strength)
    diagonal = np.einsum("si,si->s", strength, strength)
    inner = strength @ data["physical_b"][i]
    fields = dict(own_directions=a, candidate_k4=candidate4, candidate_k6=candidate6,
                  candidate_strength=strength, candidate_displacement=feature["displacement"],
                  gram_quadratic=fitted, gram_diag=diagonal, gram_cross=fitted-diagonal,
                  reference_inner_products=inner)
    for key, values in fields.items():
        compare(values, diag[key][i], 5e-11, f"Projected fourth/sixth and Gram replay: {key}")
    compare(exact[:24], data["physical_k4"][i], 5e-11, "Source fourth in new projections")
    compare(exact[24:24+64], -data["physical_b"][i], 5e-11, "Source fourth along nonorthogonal axes")
    scales = [model.scales[k] for k in ("diag", "mixed", "projection", "tensor")]
    excess = np.stack([model.fourth_oracle["fourth_metrics"](
        a, weight, data["physical_K"][i], data["physical_k4"][i], data["projection_directions"],
        data["physical_b"][i], data["tensor_norm_sq"][i], scales)[0] for weight in strength])
    return compare(excess, data["fourth"][i], 5e-10, "Full fourth losses for both states")


def audit_all_models(root, data, parent, prior, cfg):
    model = IndependentDensity(parent, prior)
    diag = array(root/"moment-diagnostics.npz")
    compare(diag["theta"], data["theta"], 0., "Moment panel order")
    compare(diag["projection_directions"], data["projection_directions"], 0., "Moment panel axes")
    historical = array(PARENT, "white_directions", "tail_roles")
    compare(diag["tail_directions"], historical["white_directions"][historical["tail_roles"]],
            0., "Frozen diagnostic tail axes")
    projection = np.random.Generator(np.random.PCG64(cfg["streams"]["audit_projection"])).standard_normal((24, DIM))
    proposal = projection/np.linalg.norm(projection, axis=1)[:, None]
    compare(proposal, data["projection_directions"], 2e-15, "Fresh Item 03 projection root")
    projection_previous = (
        (R/"v191-step028-redo/screen-data.npz","directions"),
        (R/"v191-step028-redo/physical.npz","white_directions"),
        (R/"v191-step029-formal/physical.npz","projection_directions"),
        (PARENT,"white_directions"),
    )
    for path, field in projection_previous:
        previous = array(path, field)[field]
        require(np.max(abs(proposal @ previous.T)) < 1-1e-10,
                f"Audit directions repeat an earlier fourth-order projection: {path}")
    n, r = data["obs"].shape[:2]
    for field in ("physical_k4_all", "physical_k6", "candidate_k4", "candidate_k6"):
        shape = (n, 96) if field.startswith("physical") else (n, 2, 96)
        require(diag[field].shape == shape and np.isfinite(diag[field]).all(), f"Incomplete {field}")

    maxdiff = {}
    tol = cfg["physical"]["numerical_replay_tolerance"]
    directions = data["directions"]
    sentinels = {}
    footer = [0, *np.cumsum([spec["centers"] for spec in cfg["strata"]]).tolist()]
    idx = {i for a, b in zip(footer[:-1], footer[1:], strict=True) for i in (a, a+(b-a)//2, b-1)}
    start = perf_counter()
    for i, (theta, y) in enumerate(zip(data["theta"], data["obs"], strict=True)):
        sent = model.center(theta, y.reshape(2*r, DIM), directions)
        if i in idx:
            sentinels[i] = sent
        goals = {
            "cov": ("covariance", sent["cov"], tol),
            "fg": ("foreground_covariance", sent["fg"], tol),
            "dC_ACC_AST": ("covariance_tangent", sent["tangent"][1], tol),
            "D_ell": ("base_loglike", sent["ell"].reshape(r,2), tol),
            "D_score": ("direction_base_score", sent["base_score"].reshape(r,2,13), tol),
            "B_ell": ("candidate_loglike", sent["densities"].reshape(r,2,2), tol),
            "B_score": ("direction_candidate_score", sent["scores"].reshape(r,2,2,13), tol),
        }
        for label, (key, goal, tolerance) in goals.items():
            gap = compare(goal, data[key][i], tolerance, f"Independent all-direction {key}")
            maxdiff[label] = max(maxdiff.get(label, 0.), gap)
        gap = independent_moments(diag, data, sent, i, model)
        maxdiff["fourth"] = max(maxdiff.get("fourth", 0.), gap)
        if (i+1) % 64 == 0:
            print(f"Item 03 independent density and all 13 scores {i+1}/{n}", file=sys.stderr, flush=True)
    return model, diag, sentinels, dict(all_center_max_abs_errors=maxdiff, all_centers=n, derivatives_per_point=13,
                                        wall_seconds=perf_counter()-start)


def reconstruct_sentinels(data, diag, model, prior, cfg, offsets, sentinels):
    """Rebuild the band response sum, full teacher and sixth cumulants at fixed rows."""
    from tdcii_budget_data import library

    source = array(PARENT,"anchor_selection","source_ids")
    batches, gram, ids, _, basis, controls, *_ = library(
        {"observation":prior["observations"]}, model.parent["scale"],source["anchor_selection"])
    np.testing.assert_array_equal(ids, data["source_ids"])
    np.testing.assert_array_equal(basis, model.basis)
    order = np.argsort(ids, kind="stable")
    tags = cfg["physical"]["source_and_component_tags"]
    r = data["obs"].shape[1]
    tolerance = cfg["physical"]["numerical_replay_tolerance"]
    max_y = max_teacher = max_k4 = max_k6 = max_noise = max_cov = 0.
    checked = []
    for i, h in sentinels.items():
        lineage = int(data["stratum_index"][i])
        local = int(data["center_index"][i])
        namespace = int(data["pair_namespaces"][lineage])
        theta = data["theta"][i]
        fixed = data["covariance"][i]
        fixed_fg = data["foreground_covariance"][i]
        src_fg = np.einsum("b,bij->ij", h["amp"]**2, gram)
        max_cov = max(max_cov, compare(src_fg, fixed_fg, cfg["physical"]["covariance_tolerance"],
                                      "Independent source summed covariance"))
        shared_cov = symmetric(fixed-fixed_fg)
        acc = theta[0]**2*controls[0]
        oms = theta[1]**2*controls[1]
        sgwb = shared_cov-acc-oms
        parts = []
        for term in (acc,oms,sgwb):
            term = symmetric(term)
            try:
                root = np.linalg.cholesky(term)
            except np.linalg.LinAlgError:
                values, u = np.linalg.eigh(term)
                roundoff = 128*np.finfo(float).eps*max(np.max(abs(shared_cov)), np.max(abs(values)))
                require(values[0] >= -roundoff, "Stationary component is not PSD")
                root = u*np.sqrt(np.clip(values, 0., None))
            parts.append(root)
        roots = np.stack(parts)
        directions = np.vstack((data["projection_directions"], h["axes"], diag["tail_directions"]))
        unrotate = solve_triangular(np.linalg.cholesky(fixed).T, model.basis, lower=False)
        pulled = unrotate @ directions.T
        shift_g = np.zeros((r, DIM))
        shift_p = np.zeros_like(shift_g)
        delta_p = np.zeros((r, 13, DIM))
        k4 = np.zeros(len(directions))
        k6 = np.zeros_like(k4)
        noise = np.empty((r, DIM))
        for j in range(r):
            make = lambda role: np.random.Generator(np.random.PCG64([namespace, local, j, tags[role]]))
            controls_drawn = np.stack([make(term).normal(size=DIM) for term in ("acc","oms","sgwb")])
            phi = make("P_phase").uniform(0,2*np.pi,len(ids))
            coefficient = make("G_coeff").normal(size=(len(ids),2))/np.sqrt(2)
            history = (*controls_drawn, phi, coefficient)
            for k, drawn in enumerate(history):
                require(numeric_hash(drawn) == data["draw_hashes"][i,j,k],
                        "Direct response sentinel recycled a stream")
            noise[j] = np.einsum("cij,cj->ci",roots,controls_drawn).sum(axis=0)
            phase = np.empty(len(ids), dtype=np.complex128)
            phase[order] = np.cos(phi)+1j*np.sin(phi)
            rg = np.empty_like(coefficient)
            rg[order] = coefficient
            start = 0
            for band, support, a, b in batches:
                end = start+len(a)
                pulse = phase[start:end]
                cm = rg[start:end]
                # Use the signed delayed-response cosine/sine columns independently.
                p_source = h["amp"][band]*(pulse.real @ a + pulse.imag @ b)
                g_source = h["amp"][band]*(cm[:,0] @ a + cm[:,1] @ b)
                shift_g[j,support] += g_source
                shift_p[j,support] += p_source
                delta_p[j][:,support] += h["log_amp"][:,band,None]*p_source
                if j == 0:
                    v = h["amp"][band]*pulled[support]
                    projected_variance = np.hypot(a@v,b@v)**2/2
                    k4 -= 1.5*(projected_variance**2).sum(axis=0)
                    k6 += 10*(projected_variance**3).sum(axis=0)
                start = end
        max_k4 = max(max_k4, compare(k4,diag["physical_k4_all"][i],5e-11,"Direct source contractions κ4"))
        max_k6 = max(max_k6, compare(k6,diag["physical_k6"][i],5e-11,"Direct source contractions κ6"))
        max_noise = max(max_noise, compare(noise,data["stationary"][i],tolerance,"Fixed covariance stationary"))
        rebuilt = noise[:,None]+np.stack((shift_g,shift_p),axis=1)
        max_y = max(max_y,compare(rebuilt,data["obs"][i],tolerance,"Source G/P recomposition"))
        tangent_noise = h["tangent"]-h["fg_tangent"]
        lower = np.linalg.cholesky(shared_cov)
        residual = data["stationary"][i]
        precision_residual = cho_solve((lower,True), residual.T).T
        teacher_p = (model.reference_score(residual,shared_cov,tangent_noise)
                     +np.einsum("rkd,rd->rk",delta_p,precision_residual))
        max_teacher = max(max_teacher,compare(teacher_p,data["direction_teacher"][i,:,1],
                                              1e-8,"Independent P joint score by direct source response"))
        checked.append(i)
    return dict(checked_center_indices=checked, original_pairs_per_sentinel=r,
                exact_stream_hashes=len(checked)*r*5,
                max_G_P_reconstruction_abs=max_y, max_stationary_reconstruction_abs=max_noise,
                max_joint_P_teacher_abs=max_teacher, max_source_covariance_abs=max_cov,
                max_direct_kappa4_abs=max_k4, max_direct_kappa6_abs=max_k6)


def fixed_y_checks(data, cfg, model, offsets):
    """Verify all fixed observations, prior-face stencils and G likelihood differences."""
    fp = cfg["statistics"]["numeric"]
    expected = np.asarray([i for a,b in zip(offsets[:-1], offsets[1:], strict=True)
                           for i in (a,a+(b-a)//2,b-1)])
    np.testing.assert_array_equal(data["fd_center_index"], expected)
    np.testing.assert_array_equal(data["fd_steps"], fp["fd_steps"])
    np.testing.assert_array_equal(data["contrast_requested_offsets"], fp["contrast_offsets"])
    r, ds = data["obs"].shape[1], data["directions"]
    shapes = {
        "fd_score": (len(expected),2,r,2,3,13), "fd_stencil": (len(expected),2,13),
        "contrast_offsets": (len(expected),4,13), "contrast_valid": (len(expected),4,13),
        "G_loglike_contrasts": (len(expected),4,r,3,13),
    }
    for key, shape in shapes.items():
        require(data[key].shape == shape,f"Missing fixed observation checks: {key}")
    bounds = model.bounds
    styles = (([-1,1],[-.5,.5]),([0,1,2],[-1.5,2,-.5]),([0,-1,-2],[1.5,-2,.5]))
    slack = 8*np.finfo(float).eps*np.max(np.column_stack((np.ones(10), abs(bounds))),axis=1)
    max_fd_comp = max_score = max_pair = max_analytic_G = 0.
    n_g = np.zeros(2,dtype=int)
    ssq_g = np.zeros((len(cfg["strata"]),2,2))
    counts = np.zeros((len(cfg["strata"]),2),dtype=int)
    stencil_use = np.zeros((len(cfg["strata"]),3),int)
    for j,i in enumerate(expected):
        layer = int(data["stratum_index"][i])
        theta, y = data["theta"][i], data["obs"][i].reshape(2*r,DIM)
        at_center = model.at(theta,y)
        analytic = np.concatenate((data["direction_base_score"][i,:,:,None],
                                   data["direction_candidate_score"][i]),axis=2)
        required = cfg["strata"][layer]["active_direction_indices"]
        for k,v in enumerate(ds):
            for si,h in enumerate(fp["fd_steps"]):
                chosen = -1
                for code,(u,w) in enumerate(styles):
                    points = theta + h*np.asarray(u)[:,None]*v
                    if (points >= bounds[:,0]-slack).all() and (points <= bounds[:,1]+slack).all():
                        chosen = code
                        break
                require(data["fd_stencil"][j,si,k] == chosen,
                        "Frozen derivative stencil differs in independent reconstruction")
                if chosen < 0:
                    require(k not in required, "Missing primary extrapolation derivative")
                    continue
                stencil_use[layer,chosen] += 1
                # Direct evaluation on every node keeps the observation fixed.
                values = np.stack([model.at(p,y)-at_center for p in points])
                correct = (np.asarray(w) @ values.reshape(len(w),-1)/h).reshape(r,2,3)
                archived = data["fd_score"][j,si,...,k]
                max_fd_comp = max(max_fd_comp,compare(correct,archived,fp["derivative_abs"],
                                                  "Independent second-order stencil"))
                gap = np.max(abs(archived-analytic[...,k]))
                max_score = max(max_score,float(gap))
            for si,offset in enumerate(fp["contrast_offsets"]):
                found = None
                for t_offset in (offset,-offset):
                    point = theta + t_offset*v
                    if ((point-bounds[:,0])/model.width >= -1e-13).all() and (
                            (point-bounds[:,1])/model.width <= 1e-13).all():
                        found = t_offset
                        break
                require(bool(data["contrast_valid"][j,si,k])==(found is not None),
                        "Prior-contained G contrast availability")
                if found is None:
                    require(k not in required, "Missing primary G contrast")
                    continue
                require(data["contrast_offsets"][j,si,k] == found,
                        "Frozen G contrast source direction changed")
                expected_delta = model.at(point,y[::2])-at_center[::2]
                recorded = data["G_loglike_contrasts"][j,si,...,k]
                max_pair = max(max_pair,compare(expected_delta,recorded,fp["strict_replay_max"],
                                               "Strict near/far fixed-y replay"))
                max_analytic_G = max(max_analytic_G,float(abs(expected_delta[:,0]-recorded[:,0]).max()))
                if k in required:
                    near_far = 0 if abs(offset) < max(map(abs,fp["contrast_offsets"])) else 1
                    counts[layer,near_far] += r
                    ssq_g[layer,near_far] += ((recorded[:,1:]-expected_delta[:,:1])**2).sum(axis=0)
                    n_g[near_far] += r
    require(max_score <= fp["derivative_abs"] and max_analytic_G <= fp["pair_model_replay_abs"]
            and 2*max_pair <= fp["likelihood_range_max"],
            "Frozen score or exact G contrast tolerance")
    compare(np.asarray(max_score),data["fd_max_abs"],2e-11,"Maximum numerical fixed-y derivative")
    measured = np.sqrt(ssq_g/counts[...,None])
    return dict(deterministic_rows=expected.tolist(), stencil_counts_by_layer=stencil_use.tolist(),
                maximum_fd_archive_independent_gap=max_fd_comp, maximum_numeric_derivative_gap=max_score,
                maximum_fixed_y_contrast_replay_gap=max_pair, maximum_D_to_exact_G_contrast_gap=max_analytic_G,
                G_D_exact_gap_passed=max_analytic_G <= fp["pair_model_replay_abs"],
                candidate_G_near_far_rmse_by_layer_and_seed=measured.tolist(),
                candidate_G_combined_rmse_by_layer_and_seed=np.sqrt(
                    ssq_g.sum(axis=1)/counts.sum(axis=1)[:,None]).tolist(),
                G_candidate_near_far_pairs_by_layer=counts.tolist(),
                G_candidate_rmse_gate=bool((np.sqrt(ssq_g.sum(axis=1)/counts.sum(axis=1)[:,None])
                                            <= fp["physical_G_candidate_rmse_max"]).all()))


def side_quantile(values, alpha):
    ordered = np.sort(values, axis=0)
    where = (len(values)-1)*(1-alpha)
    k = int(where)
    return ordered[k]+(where-k)*(ordered[k+1]-ordered[k])


def replay_statistics(root, cfg, data, diag, physical_risk, offsets):
    stats = cfg["statistics"]
    dopt = stats["direction"]
    n_layers = len(cfg["strata"])
    formal = array(root/"screening-statistics.npz")
    stored = read(root/"screening.json")
    effect = data["direction_candidate_score"]-data["direction_base_score"][...,None,:]
    score = effect.mean(axis=1)
    risk = physical_risk.mean(axis=1)
    fourth = data["fourth"]
    compare(score,formal["score_center"],2e-11,"All score center means from paired observations")
    compare(risk,formal["risk_center_by_seed"],2e-11,"Raw physical risk center means")
    compare(fourth,formal["fourth_center"],2e-11,"Raw fourth center means")
    masks = np.zeros((n_layers,13),dtype=bool)
    for j,row in enumerate(cfg["strata"]):
        masks[j,row["active_direction_indices"]] = True
    np.testing.assert_array_equal(formal["score_active"],masks)
    family = 4*int(masks.sum())
    require(family == dopt["family_size"] and dopt["alpha"] == .05 and dopt["equivalence"] == .5
            and dopt["halfwidth"] == .25 and dopt["power_min"] == .8 and dopt["numeric_buffer"] == .002
            and stats["risk_alpha"] == .05/max(24,3*n_layers)
            and stats["fourth_alpha"] == .05/(8*n_layers)
            and stats["original_fourth_alpha"] == .05/(4*n_layers) and stats["bootstrap_draws"] == 16000,
            "Frozen design confidence or equivalence changes")
    score_means,lo,hi = [],[],[]
    fourth_u,fourth_original,risk_u,risk_seed = [],[],[],[]
    banks_sha = []
    score_gates = []
    raw_b_and_teacher = []
    six = {}
    for j,(left,right,spec) in enumerate(zip(offsets[:-1],offsets[1:],cfg["strata"],strict=True)):
        ix= slice(left,right)
        n = right-left
        average = score[ix].mean(axis=0)
        width = t.ppf(1.-dopt["alpha"]/(2*family),n-1)*score[ix].std(axis=0,ddof=1)/np.sqrt(n)
        width += dopt["numeric_buffer"]
        score_means.append(average)
        lo.append(average-width)
        hi.append(average+width)
        qualifies = ((average-width >= -dopt["equivalence"]) &
                     (average+width <= dopt["equivalence"]) & (width <= dopt["halfwidth"]))
        score_gates.append(np.where(masks[j][None,None],qualifies,True))
        raw_b_and_teacher.append(dict(
            candidate_g_p=data["direction_candidate_score"][ix].mean(axis=(0,1)).tolist(),
            dense_g_p=data["direction_base_score"][ix].mean(axis=(0,1)).tolist(),
            teacher_g_p=data["direction_teacher"][ix].mean(axis=(0,1)).tolist(),
            candidate_minus_P_joint_teacher=(data["direction_candidate_score"][ix,:,1]
                -data["direction_teacher"][ix,:,1,None]).mean(axis=(0,1)).tolist()))
        fourth_frame = fourth[ix].reshape(n,8)
        risk_frame = risk[ix].reshape(n,6)
        pooled = risk[ix].mean(axis=1)
        frame = np.column_stack((fourth_frame,pooled,risk_frame))
        key = f"bootstrap_indices_{j}"
        bank = formal[key]
        require(bank.shape == (stats["bootstrap_draws"],n) and bank.dtype == np.dtype("<u2"),
                "Incomplete whole-center indices")
        rng = np.random.Generator(np.random.PCG64(spec["inference_namespace"]))
        np.testing.assert_array_equal(bank,rng.integers(n,size=bank.shape,dtype=np.uint16))
        banks_sha.append(numeric_hash(bank,"<u2"))
        trial = np.vstack([frame[block].mean(axis=1) for block in np.array_split(bank,125)])
        fourth_u.append(side_quantile(trial[:,:8],stats["fourth_alpha"]).reshape(2,4)
                        + stats["fourth_allowance"])
        fourth_original.append(side_quantile(trial[:,[0,1,4,5]],stats["original_fourth_alpha"]).reshape(2,2)
                               + np.asarray(stats["fourth_allowance"])[:2])
        limits = side_quantile(trial[:,8:],stats["risk_alpha"]).reshape(3,3) + stats["risk_allowance"]
        risk_u.append(limits[0])
        risk_seed.append(limits[1:])
        exact6 = diag["physical_k6"][ix]
        fit6 = diag["candidate_k6"][ix]
        six[spec["name"]] = {}
        for label,v in (("independent_24",slice(0,24)),("dictionary_64",slice(24,88)),
                        ("fixed_tails_8",slice(88,96))):
            exact = exact6[:,v]
            score_d = float(np.sqrt(np.mean(exact**2)))
            score_b = np.sqrt(np.mean((fit6[:,:,v]-exact[:,None])**2,axis=(0,2)))
            six[spec["name"]][label] = dict(D_rmse=score_d, B_by_seed_rmse=score_b.tolist(),
                                          B_over_D=(score_b/score_d).tolist())
    checked = dict(scores_mean=score_means, scores_lower=lo, scores_upper=hi, fourth_upper=fourth_u,
                   fourth_original_upper=fourth_original, risk_upper=risk_u,risk_upper_by_seed=risk_seed)
    gaps = {}
    for name, actual in checked.items():
        gaps[name] = compare(np.asarray(actual),formal[name],2e-11,f"Independent {name}")
        if name in stored:
            compare(np.asarray(actual),stored[name],2e-11,f"Receipt verification {name}")
    original_gate = bool(np.asarray(fourth_original).max() <= 0)
    expanded_gate = bool(np.asarray(fourth_u).max() <= 0 and (np.asarray(fourth_u)[...,-1] < 0.).all())
    risk_gate = bool(np.all(np.asarray(risk_u) <= stats["risk_margins"]))
    scores_gate = bool(np.all(score_gates))
    np.testing.assert_array_equal(stored["score_gates"],score_gates)
    return dict(**{k:np.asarray(v).tolist() for k,v in checked.items()}, score_gates=np.asarray(score_gates).tolist(),
                recomputed_statistical_gates=dict(fourth_original=original_gate,fourth_expanded=expanded_gate,
                                                  physical_risk=risk_gate,direction=scores_gate),
                resamples_per_stratum=stats["bootstrap_draws"], exact_indices_replayed=int(offsets[-1])*stats["bootstrap_draws"],
                bootstrap_sha256_by_stratum=banks_sha, method="Independent sorted linear percentile, Student t",
                maximum_independent_statistic_gaps=gaps, sixth_cumulant_diagnostics=six,
                raw_G_P_direction_means_by_layer=raw_b_and_teacher)


def audit_preplanned_power(cfg):
    """Verify frozen planned t criticals and independently reconstruct the conservative bound."""
    from scipy.stats import chi2, norm
    receipt = read(cfg["design_power_path"])
    require(sha(cfg["design_power_path"]) == cfg["design_power_sha256"]
            and not receipt["new_rng_opened"], "Power plan did not precede the formal phase")
    for path, checksum in receipt["input_sha256"].items():
        require(sha(path) == checksum, f"Power inputs changed: {path}")
    dp = cfg["statistics"]["direction"]
    family = 4*sum(len(x["active_direction_indices"]) for x in cfg["strata"])
    margin = dp["equivalence"]
    half = dp["halfwidth"]
    buffer = dp["numeric_buffer"]
    targets = dp["alternative_absolute_means"]
    failure = np.zeros(len(targets))
    largest = 0.
    for spec, row in zip(cfg["strata"],receipt["strata"],strict=True):
        n = spec["centers"]
        stat = t.isf(dp["alpha"]/(2*family),n-1)
        compare(np.asarray(stat),np.asarray(row["simultaneous_critical_t"]),1e-12,
                "Frozen design critical")
        devel = np.asarray(row["model_center_sd_bound_by_law_seed_direction"])
        require(spec["name"] == row["name"] and n == row["centers"]
                and devel.shape == (2,2,len(spec["active_direction_indices"]))
                and np.isfinite(devel).all() and (devel>0).all(), "Incomplete forecast scale")
        maxwidth = (stat*devel/np.sqrt(n)+buffer).max()
        largest = max(largest,float(maxwidth))
        limits = (n-1)*((half-buffer)*np.sqrt(n)/(stat*devel))**2
        for j,absolute_mean in enumerate(targets):
            boundary = margin-half
            failure[j] += (chi2.sf(limits,n-1)
                           + norm.sf((boundary-absolute_mean)*np.sqrt(n)/devel)
                           + norm.cdf((-boundary-absolute_mean)*np.sqrt(n)/devel)).sum()
    power = np.maximum(0.,1.-failure)
    compare(power,receipt["estimated_joint_equivalence_power_lower"],1e-12,
            "Joint normal-planning probability")
    compare(np.asarray(largest),np.asarray(receipt["projected_buffered_halfwidth_max"]),1e-12,
            "Worst projected width")
    passed = bool((power >= dp["power_min"]).all() and largest <= half)
    require(passed == receipt["design_power_passed"],"Design decision differs")
    return dict(checked_alpha=dp["alpha"], family=family, min_bound=float(power.min()),
                variance_envelope_source="Frozen historical scale envelope, no new random stream in the design",
                maximum_projected_buffered_halfwidth=largest, passed=passed)


def verify_manifest(root,cfg,reg,data,pressure_payload):
    p = read(root/"physical-receipt.json")
    s = read(root/"screening.json")
    require(p["protocol_commit"] == reg["protocol_commit"] and
            p["protocol_sha256"] == reg["protocol_sha256"] == s["protocol_sha256"]
            and p["sampling"] == s["sampling"] == reg["sampling"] == PAUSED
            and p["item_03_opened"] and not p["item_04_opened"] and not s["item_04_opened"],
            "Output receipts crossed phase boundaries")
    assert_level = (p["pressure_payload_sha256"] == sha(pressure_payload) == cfg["pressure_payload_sha256"]
                    and p["code_sha256"] == cfg["item03_code_sha256"]["tdcii_item03_physical.py"]
                    and s["script_sha256"] == cfg["item03_code_sha256"]["run-tdcii-item03.py"])
    require(assert_level,"Pressure payload or execution code ancestry differs")
    staged = Path(__file__).parent
    for name,digest in cfg["item03_code_sha256"].items():
        here = staged/name if (staged/name).is_file() else S/name
        require(sha(here) == digest,f"Frozen execution module mismatch: {name}")
    n = len(data["theta"])
    require(sum(p["center_counts"]) == n and p["center_counts"] == [row["centers"] for row in cfg["strata"]]
            and p["pairs_per_center"] == cfg["design"]["repeats"]
            and p["source_count"] == len(data["source_ids"])
            and p["ordered_source_sha256"] == numeric_hash(data["source_ids"],"<i8"),
            "Physical receipt dimensions and source identity")
    require(len(p["duplicate_checks"]) >= 9 and all(int(v["overlap"])==0 for v in p["duplicate_checks"].values()),
            "Archived duplicate check failed")
    requires = {"physical.npz","physical-chunk-receipt.json","moment-diagnostics.npz"}
    require(set(p["artifacts_sha256"]) == requires, "Physical manifest incomplete")
    for key, checksum in p["artifacts_sha256"].items():
        require(sha(root/key)==checksum,f"Physical archive or checkpoint list changed: {key}")
    require(sha(root/"screening-statistics.npz") == s["statistics_sha256"]
            and p["panel_sha256"] == s["physical_sha256"] == sha(root/"physical.npz"),
            "Screening file is linked to another panel")
    chunks = read(root/"physical-chunk-receipt.json")
    for k in ("protocol_commit","protocol_sha256","code_sha256","pressure_payload_sha256"):
        require(chunks[k] == p[k],f"Physical chunk identity differs: {k}")
    require(len(chunks["chunks"]) == n and len({row["sha256"] for row in chunks["chunks"]}) == n,
            "Incorrect count/unique physical durable chunks")
    loc = root/".physical-chunks"
    for i,row in enumerate(chunks["chunks"]):
        j = int(data["stratum_index"][i])
        k = int(data["center_index"][i])
        spec = cfg["strata"][j]
        verify = ((row["index"],row["stratum_index"],row["center_index"],row["stratum"],row["seed"],row["pairs"])
                  == (i,j,k,spec["name"],int(data["pair_namespaces"][j]),p["pairs_per_center"]))
        require(verify and math.isfinite(row["seconds"]) and row["seconds"] > 0,
                "Durable physical chunk index, RNG or duration")
        if loc.is_dir():
            cache = loc/f"{spec['name']}-{k:04d}.npz"
            require(sha(cache)==row["sha256"] and read(cache.with_suffix(".json"))==row,
                    "Durable physical checkpoint SHA-256")
    compare(np.asarray(math.fsum(row["seconds"] for row in chunks["chunks"])),
            np.asarray(p["center_compute_seconds"]),2e-10,"Durable center wall-clock summary")
    return dict(durable_chunk_records=n,durable_chunk_bytes_verified=n if loc.is_dir() else 0,
                artifact_sha256=p["artifacts_sha256"])


def audit_distances(data,parent,cfg,prior,offsets):
    prior_coord=np.asarray(prior["design"]["bounds"])
    width=np.ptp(prior_coord,axis=1)
    center=data["theta"]
    fitting=parent["theta"][parent["partition"]==0]
    np.testing.assert_array_equal(fitting,data["training_theta"])
    distribution=cKDTree((fitting-prior_coord[:,0])/width)
    nearest=distribution.query((center-prior_coord[:,0])/width)[0]
    outside=(center<fitting.min(axis=0))|(center>fitting.max(axis=0))
    compare(nearest,data["nearest_training_distance"],2e-14,"Nearest training center distance")
    np.testing.assert_array_equal(outside,data["outside_training_box"])
    holdout=parent["theta"][parent["partition"]==2]
    past=distribution.query((holdout-prior_coord[:,0])/width)[0]
    cuts=np.quantile(past,cfg["design"]["distance_quantiles"])
    compare(cuts,np.asarray(cfg["design"]["distance_cutpoints"]), 2e-14, "Development distance quantiles")
    return [dict(name=spec["name"], count_outside_fit_box=int(outside[a:b].any(axis=1).sum()),
                 min_max_distance=[float(nearest[a:b].min()),float(nearest[a:b].max())],
                 distance_bins=np.bincount(np.digitize(nearest[a:b],cuts),minlength=5).tolist())
            for a,b,spec in zip(offsets[:-1],offsets[1:],cfg["strata"],strict=True)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config",type=Path,default=CONFIG)
    ap.add_argument("--out","--verify-dir",type=Path,required=True)
    ap.add_argument("--pressure-payload",type=Path,required=True)
    ap.add_argument("--write-receipt",type=Path)
    args = ap.parse_args()
    start = perf_counter()
    cfg, reg = validate_header(args.out, args.config)
    prior = read(cfg["previous_config"])
    data = array(args.out/"physical.npz")
    parent, offsets, risk, info=basic_panel(data,cfg,prior)
    manifest=verify_manifest(args.out,cfg,reg,data,args.pressure_payload)
    distances=audit_distances(data,parent,cfg,prior,offsets)
    power=audit_preplanned_power(cfg)
    dedup=audit_dedup(data,cfg,prior,args.pressure_payload)
    compact = len(data["theta"])
    print(f"Item 03 independent replay for {compact} archived centers",file=sys.stderr,flush=True)
    model,diag,sentinel_sources,numerical=audit_all_models(args.out,data,parent,prior,cfg)
    sentinels=reconstruct_sentinels(data,diag,model,prior,cfg,offsets,sentinel_sources)
    fixed=fixed_y_checks(data,cfg,model,offsets)
    statistics=replay_statistics(args.out,cfg,data,diag,risk,offsets)
    latents=replay_latents(data,offsets,cfg)
    gates=dict(statistics["recomputed_statistical_gates"],
               directional_design_power=power["passed"],
               fixed_y=bool(fixed["maximum_numeric_derivative_gap"]
                            <= cfg["statistics"]["numeric"]["derivative_abs"]),
               physical_g_contrasts=fixed["G_candidate_rmse_gate"])
    primary=read(args.out/"screening.json")
    compare(np.asarray(fixed["candidate_G_combined_rmse_by_layer_and_seed"]),
            np.asarray(primary["G_contrast_candidate_rmse"]),2e-10,
            "Layer-by-seed G contrasts relative to independent exact Gaussian")
    require(gates==primary["gates"] and primary["passed_statistical_screen"]==all(gates.values()),
            f"Independent and primary gate decisions differ: {gates}/{primary['gates']}")
    names=["registration.json","physical.npz","physical-receipt.json","physical-chunk-receipt.json",
           "moment-diagnostics.npz","screening.json","screening-statistics.npz"]
    payload=dict(passed=True,independent_admission=all(gates.values()),gates=gates,
                 protocol_commit=reg["protocol_commit"],protocol_sha256=reg["protocol_sha256"],
                 verifier_sha256=sha(Path(__file__)),verified_file_sha256={name:sha(args.out/name) for name in names},
                 item_03_opened=True,item_04_opened=False,sampling=PAUSED,
                 pressure_parent_payload_sha256=sha(args.pressure_payload),panel=info,
                 model=numerical,source_sentinels=sentinels,deduplication=dedup,
                 distance_layers=distances,durable_manifest=manifest,latent_replay=latents,
                 fixed_y_and_G_contrasts=fixed,design_power=power,statistics=statistics,
                 elapsed_seconds=perf_counter()-start,
                 peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/
                             (2**30 if sys.platform=="darwin" else 2**20))
    transform=json.dumps(payload,ensure_ascii=False,allow_nan=False,indent=2)+"\n"
    if args.write_receipt:
        temporary=args.write_receipt.with_name("."+args.write_receipt.name+".tmp")
        temporary.write_text(transform)
        temporary.replace(args.write_receipt)
    print(transform,end="")


if __name__=="__main__":
    main()
