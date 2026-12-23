"""Independent synthetic and physical-G controls for v1.9.1 item 04."""

from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from scipy.linalg import solve
from scipy.spatial import cKDTree

from tdcii_budget_data import DIM, R, S, archive, mixture_data, read, require, sha
from tdcii_dictionary_fit import evaluate
from tdcii_dictionary_training import training_config
from tdcii_explicit_density import ExplicitDensity
from tdcii_risk_physical import atomic_json, atomic_npz

ROLES = ("risk_mixture", "lc2_mixture")
HISTORICAL_MIXTURES = (
    R / "v191-step028/mixture.npz",
    R / "v191-step028-redo/mixture.npz",
    R / "v191-step028-risk-development-b/mixture.npz",
    R / "v191-step029-formal/mixture.npz",
)
LEGACY_LC2 = R / "p66-tdcii-lc58-lc2/lc2/lc2-values.npz"
COLUMNS = ("D oracle", "D production", "zero correction", "A-matched", "B seed 1", "B seed 2")


def _array(path, *keys):
    with np.load(path, allow_pickle=False) as source:
        return {key: source[key] for key in keys}


def _root(out, digest):
    root = Path(out)
    receipt = read(root / "registration.json")
    require(receipt["protocol_sha256"] == digest and receipt["item_04_opened"], "Control registration")
    if (root / "lc1-receipt.json").exists():
        lc1 = read(root / "lc1-receipt.json")
        require(lc1["protocol_sha256"] == digest, "Changed LC1 predecessor")
    return root


def _paths(root, role):
    require(role in ROLES, "Unknown synthetic role")
    basename = role.replace("_", "-")
    return root / (basename + ".npz"), root / (basename + "-receipt.json")


def _mix_cfg(cfg, role):
    require(role in ROLES, "Unknown synthetic role")
    prior = read(cfg["previous_config"])
    settings = cfg["mixture"]
    plan = prior["post_screen"]["mixture_definition"]
    for field in ("repeats", "q_interval", "offsets", "axes_indices", "lambda_value", "delta_cap"):
        require(settings[field] == plan[field], f"Frozen same-moment law changed: {field}")
    require(settings["counts"] == [64] and settings["repeats"] == 16, "Same-moment denominator")
    require(cfg["physical"]["seed_order"] == prior["streams"]["initialization"], "Frozen synthetic seeds")
    namespaces = [cfg["streams"][r + "_" + tag] for r in ROLES for tag in ("centers", "realizations")]
    require(len(set(namespaces)) == len(namespaces), "Synthetic role namespace collision")
    redo = Path(cfg["previous_redo"])
    paths = [redo / "weights" / "mixture-anchor.npz"]
    paths += [redo / "weights" / f"mixture-B-{seed}.npz" for seed in cfg["physical"]["seed_order"]]
    mapping = dict(bounds=prior["design"]["bounds"], experiments={"mixture": settings},
                   streams={f"mixture_{part}": [cfg["streams"][f"{role}_{part}"]]
                            for part in ("centers", "realizations")})
    return prior, settings, redo, mapping, paths


def _mix_dedup(root, role, q, z, hashes, numeric_hash):
    fresh = set(hashes.tolist())
    white = {numeric_hash(row) for row in z.reshape(-1, DIM)}
    require(len(fresh) == len(white) == z.shape[0] * z.shape[1], "Repeated synthetic observation")
    distances = {"within_cohort": float(cKDTree(q).query(q, k=2, p=np.inf)[0][:, 1].min())}
    past = list(HISTORICAL_MIXTURES)
    if role == "lc2_mixture":
        past.append(_paths(root, "risk_mixture")[0])
    for path in past:
        old = archive(path)
        require(not fresh & set(old["observation_hashes"].tolist())
                and not white & {numeric_hash(row) for row in old["z"].reshape(-1, DIM)},
                f"Reused synthetic observation from {path}")
        distances[str(path.name if path.parent == root else path)] = float(
            cKDTree(old["q"]).query(q, p=np.inf)[0].min())
    old = _array(LEGACY_LC2, "mixture/q", "mixture/y")
    distances[str(LEGACY_LC2)] = float(cKDTree(old["mixture/q"]).query(q, p=np.inf)[0].min())
    require(not fresh & {numeric_hash(row) for row in old["mixture/y"]}, "Reused LC5.8 synthetic observation")
    require(min(distances.values()) > 1e-10, "Repeated synthetic parameter center")
    return distances


def _mixture_summary(z, candidate, exact, settings):
    err = (candidate - exact[None]) ** 2
    e0 = float(np.sqrt(np.mean(exact**2)))
    require(e0 > 0. and np.isfinite(err).all(), "Undefined same-moment RMSE")
    rmse = np.sqrt(err.mean(axis=(1, 2, 3, 4)))
    offsets = np.abs(settings["offsets"])
    threshold = min(.1, .7 * e0)
    return dict(centers=len(z), repeats=z.shape[1], rmse_nat=rmse.tolist(), zero_rmse_nat=e0,
                limit_nat=threshold, near_rmse_nat=np.sqrt(err[..., offsets < .1].mean(axis=(1, 2, 3, 4))).tolist(),
                far_rmse_nat=np.sqrt(err[..., offsets > .1].mean(axis=(1, 2, 3, 4))).tolist(),
                passed=bool((rmse <= threshold).all()))


def mixture(out, cfg, protocol_sha256, role):
    """Run one registered same-moment control with its domain-specific frozen heads."""
    start = perf_counter()
    root = _root(out, protocol_sha256)
    path, receipt_path = _paths(root, role)
    if receipt_path.is_file():
        report = read(receipt_path)
        require(report["panel_sha256"] == sha(path)
                and report["protocol_sha256"] == protocol_sha256 and report["role"] == role,
                "Stored synthetic control differs from registration")
        return report
    prior, settings, _, mapping, weights = _mix_cfg(cfg, role)
    stage = root / f".{role}"
    stage.mkdir(exist_ok=True)
    if role == "lc2_mixture":
        require(read(root / "lc1-receipt.json")["passed"], "LC1 must pass before LC2")
        original, rec = _paths(root, "risk_mixture")
        prev = read(rec)
        require(prev["passed"] and prev["panel_sha256"] == sha(original)
                and prev["protocol_sha256"] == protocol_sha256, "Risk mixture receipt required")
    mixture_data(stage, mapping)
    panel = archive(stage / "mixture.npz")
    q, z, points = panel["q"], panel["z"], panel["pair_q"]
    n, r, dim = z.shape
    require((n, r, dim) == (64, 16, DIM), "Same-moment cohort shape")
    oracle = runpy.run_path(str(S / "verify-tdcii-risk-b.py"))
    distances = _mix_dedup(root, role, q, z, panel["observation_hashes"], oracle["numeric_hash"])
    options = training_config(prior, "mixture")
    axes = np.eye(DIM)[settings["axes_indices"]]
    anchor = archive(weights[0])
    by_seed, anchor_ratios = [], []
    for file in weights[1:]:
        state = archive(file)

        def ratio(features):
            return evaluate(state, anchor, options, z.reshape(-1, DIM), axes,
                            np.repeat(features, r, axis=0))[0].reshape(n, r)

        at_center = ratio(q)
        contrasts = np.empty_like(panel["exact_pair"])
        for k, j in np.ndindex(contrasts.shape[-2:]):
            contrasts[..., k, j] = ratio(points[:, k, j]) - at_center
        by_seed.append(contrasts)
        anchor_ratios.append(at_center)
    predicted = np.stack(by_seed)
    atomic_npz(path, **panel, candidate_pair=predicted, candidate_ratio=np.stack(anchor_ratios),
               seeds=cfg["physical"]["seed_order"])
    report = _mixture_summary(z, predicted, panel["exact_pair"], settings)
    report.update(protocol_sha256=protocol_sha256, panel_sha256=sha(path), role=role,
                  streams=mapping["streams"], min_Linf_prior_chart_distance=distances,
                  generator=read(stage / "mixture-receipt.json"), seconds=perf_counter() - start,
                  frozen_weight_sha256={str(p): sha(p) for p in weights})
    atomic_json(receipt_path, report)
    return report


def verify_mixture(out, cfg, protocol_sha256, role):
    """Replay draws and evaluate the signed Gaussian factors independently."""
    root = _root(out, protocol_sha256)
    path, receipt_path = _paths(root, role)
    panel, receipt = archive(path), read(receipt_path)
    prior, settings, redo, design, weights = _mix_cfg(cfg, role)
    require(sha(path) == receipt["panel_sha256"] and receipt["role"] == role
            and receipt["protocol_sha256"] == protocol_sha256 and receipt["streams"] == design["streams"]
            and receipt["frozen_weight_sha256"] == {str(p): sha(p) for p in weights},
            "Independent synthetic control binding")
    tolerance = cfg["lc2"]["replay_tolerance"]
    oracle = runpy.run_path(str(S / "verify-tdcii-risk-b.py"))
    shape = (64, settings["repeats"], DIM)
    q = np.random.Generator(np.random.PCG64(design["streams"]["mixture_centers"][0])).uniform(
        *settings["q_interval"], (shape[0], 10))
    rng = np.random.Generator(np.random.PCG64(design["streams"]["mixture_realizations"][0]))
    z = rng.standard_normal(shape)
    sign = 2 * rng.integers(0, 2, size=shape[:2]) - 1
    model = _array(redo / "physical.npz", "basis", "directions")
    widths = np.ptp(prior["design"]["bounds"], axis=1)
    tangent = 2 * model["directions"][:len(panel["q_tangent"])] / widths
    axis = tangent[1] / np.linalg.norm(tangent[1])
    dq = np.asarray(settings["offsets"])[None, None, :, None] * tangent[None, :3, None, :]
    q_ends = q[:, None, None, :] + dq
    center_mu = .72 + .24 * np.tanh(2 * q @ axis)
    z[:, :, 0] = center_mu[:, None] * sign + np.sqrt(1 - center_mu[:, None] ** 2) * z[:, :, 0]
    np.testing.assert_array_equal(q, panel["q"])
    np.testing.assert_array_equal(sign, panel["sign"])
    np.testing.assert_allclose(z, panel["z"], atol=1e-14, rtol=0)
    # The primary generator uses the historical transform here. Verify the
    # shared observation hashes on the actual archived IEEE-754 rows.
    hashes = np.array([oracle["numeric_hash"](row) for row in (panel["z"] @ model["basis"].T).reshape(-1, DIM)])
    np.testing.assert_array_equal(hashes, panel["observation_hashes"])
    distances = _mix_dedup(root, role, q, panel["z"], hashes, oracle["numeric_hash"])
    require(distances == receipt["min_Linf_prior_chart_distance"], "Mixture distances changed")
    mu_ends = .72 + .24 * np.tanh(2 * (q_ends @ axis))
    center_ratio = oracle["true_log_ratio"](z[:, :, 0], center_mu[:, None])
    exact = oracle["true_log_ratio"](z[:, :, 0, None, None], mu_ends[:, None])
    exact -= center_ratio[:, :, None, None]
    anchor = archive(weights[0])
    opts = dict(cap=settings["delta_cap"], axes=settings["axes_indices"],
                mass=settings["lambda_value"], residual_logit_limit=prior["post_screen"]["residual_logit_limit"])
    candidates, centers = [], []
    for weight in weights[1:]:
        state = archive(weight)
        value = oracle["mix_log_ratio"](z, q, anchor, state, opts)
        predicted = np.empty_like(exact)
        for j, k in np.ndindex(exact.shape[-2:]):
            predicted[..., j, k] = oracle["mix_log_ratio"](z, q_ends[:, j, k], anchor, state, opts) - value
        candidates.append(predicted)
        centers.append(value)
    candidates = np.asarray(candidates)
    gaps = dict(parameter_nodes=np.max(abs(q_ends - panel["pair_q"])),
                directions=np.max(abs(tangent - panel["q_tangent"])),
                exact_density=np.max(abs(center_ratio - (panel["exact"] - panel["dense"]))),
                exact_differences=np.max(abs(exact - panel["exact_pair"])),
                candidate_density=np.max(abs(np.stack(centers) - panel["candidate_ratio"])),
                candidate_differences=np.max(abs(candidates - panel["candidate_pair"])))
    require(max(gaps.values()) <= tolerance, "Independent known mixture replay exceeded tolerance")
    result = _mixture_summary(z, candidates, exact, settings)
    for name in ("rmse_nat", "zero_rmse_nat", "limit_nat", "near_rmse_nat", "far_rmse_nat"):
        np.testing.assert_allclose(result[name], receipt[name], rtol=0, atol=tolerance)
    require(result["passed"] == receipt["passed"], "Independent synthetic decision differs")
    result.update(independent=True, protocol_sha256=protocol_sha256, panel_sha256=sha(path),
                  role=role, maximum_replay_errors={k: float(v) for k, v in gaps.items()}, unique_hashes=len(hashes))
    return result


def _gaussian(cov, y, fixed_log_scale):
    """General symmetric solve and determinant, retaining the raw-data Jacobian."""
    scale = np.sqrt(np.diag(cov))
    q = y / scale
    c = cov / scale[:, None] / scale[None]
    sign, logdet = np.linalg.slogdet(c)
    require(sign == 1., "Independent dense Gaussian determinant")
    metric = np.einsum("ni,in->n", q, solve(c, q.T, assume_a="sym", check_finite=True))
    return -.5 * (len(scale) * np.log(2*np.pi) + logdet + metric) - np.log(scale).sum() - fixed_log_scale


def _lc2_nodes(theta, directions, offsets):
    moved = theta[:, None, None] + directions[None, :, None] * offsets[None, None, :, None]
    return np.concatenate((theta[:, None], moved.reshape(len(theta), -1, 10)), axis=1)


def _lc2_summary(data, cfg):
    settings = cfg["lc2"]
    density, pairs = data["density"], data["pair_indices"]
    delta = density[:, pairs[:, 1]] - density[:, pairs[:, 0]]
    identity = np.max(np.abs(density[..., :1] - density[..., 1:3]), axis=(0, 1, 2))
    score_rmse = float(np.sqrt(np.mean((data["zero_state_score"] - data["reference_state_score"])**2)))
    e0 = float(np.sqrt(np.mean((delta[..., 3] - delta[..., 0])**2)))
    limit = (min(settings["gaussian_absolute_max_nat"], settings["gaussian_ratio_max"] * e0)
             if e0 > 0. else settings["identity_limit"])
    rmse = np.sqrt(np.mean((delta[..., 4:] - delta[..., :1])**2, axis=(0, 1, 2)))
    gates = dict(dense_and_zero_correction=bool(max(identity) <= settings["identity_limit"]),
                 zero_state_score=bool(score_rmse <= settings["zero_score_rmse_max"]),
                 gaussian_known_answer=bool((rmse <= limit).all()))
    return dict(gates=gates, passed=all(gates.values()), E0_nat=e0, threshold_nat=limit,
                relative_gate_applies=e0 > 0., rmse_nat=rmse.tolist(), density_absolute_identity_nat=identity.tolist(),
                score_rmse=score_rmse, score_time=settings["zero_score_time"],
                pair_denominator=int(np.prod(delta.shape[:3])), columns=COLUMNS)


def projected_matched_blocks(positions):
    """Evaluate the frozen A-matched covariance on the five common bins."""
    from sgwb_diffusion.data.route_b_features import fft_real_covariance
    from sgwb_diffusion.likelihoods.gaussian import spectrum_components
    from sgwb_diffusion.likelihoods.tdcii_null_basis import channel_congruence
    from sgwb_diffusion.likelihoods.tdcii_route_b_reference import _verify_files
    from sgwb_diffusion.physics.foreground import target_band_power

    plan = read("configs/research/route-b/tdcii-p6-matrix.json")
    handoff = read(R / "p4-tdcii-b2-handoff/p5-interface.json")
    paths = handoff["observation"]["paths"]
    fixture, cache = (Path(paths[key]) for key in ("engineering_fixture", "band_cache"))
    hashes = plan["reference_context_sha256"]
    _verify_files(((fixture, hashes["expected_fixture_sha256"]), (cache, hashes["expected_cache_sha256"])))
    with np.load(fixture, allow_pickle=False) as f, np.load(cache, allow_pickle=False) as c:
        positions = np.asarray(positions)
        frequency = f["frequency"][positions]
        factor = f["fft_psd_factor"].item()
        response, acc, oms = (channel_congruence(f[f"table_{key}"][positions])
                              for key in ("response", "acc_transfer", "oms_transfer"))
        band_csd = channel_congruence(c["band_csd_fft"][:, :, positions]) / factor
        h0, f0 = c["hubble_si"].item(), c["reference_frequency_hz"].item()
        edges, bands = c["band_edges_hz"], c["populated_band_indices"]
        power, order = c["uncut_catalogue_power"], c["quadrature_order"].item()
    conversion = 3 * h0**2 / (4 * np.pi**2 * frequency**3)

    def matched(theta):
        ratio = target_band_power(edges, theta[2:6], h0, f0, order)[bands] / power
        galactic = np.einsum("b,bdfij->dfij", ratio, band_csd)
        astro_sw = np.sum(spectrum_components(frequency, theta)[1:], axis=0)
        shared = (conversion * astro_sw)[:, None, None] * response
        shared += (theta[0] * 1e-15)**2 * acc + (theta[1] * 1e-12)**2 * oms
        cov = galactic + shared
        return fft_real_covariance((cov + cov.conj().swapaxes(-1, -2)) / 2, factor).reshape(-1, 6, 6)

    return matched


def matched_log_density(y, blocks):
    """Normalized block density in the same conditioned XYZ measure as D."""
    y = np.asarray(y).reshape(-1, len(blocks), 6)
    scale = np.sqrt(blocks.diagonal(axis1=-2, axis2=-1))
    lower = np.linalg.cholesky(blocks / scale[..., None] / scale[:, None, :])
    white = np.linalg.solve(lower[None], (y / scale)[..., None])[..., 0]
    logdet = np.log(lower.diagonal(axis1=-2, axis2=-1) * scale).sum()
    return -.5 * np.sum(white**2 + np.log(2*np.pi), axis=(1, 2)) - logdet

def lc2_physical(out, cfg, protocol_sha256, theta, observations, directions, production_model):
    """Compare each B seed to exact D on LC1's physical-G observations."""
    root = _root(out, protocol_sha256)
    require(read(root / "lc1-receipt.json")["passed"], "LC1 must pass before LC2")
    start = perf_counter()
    bounds = np.asarray(production_model.cfg["design"]["bounds"])
    settings = cfg["lc2"]
    offsets = np.asarray(settings["pair_offsets"])
    directions = np.asarray(directions)[:3]
    theta, observations = np.asarray(theta), np.asarray(observations)
    require(theta.shape == (4, 10) and observations.ndim == 3 and observations.shape[0] == 4
            and observations.shape[-1] == DIM and observations.shape[1] > 0, "Physical G LC2 panel")
    require(directions.shape == (3, 10) and np.isfinite(observations).all(), "Finite physical LC2 inputs")
    points = _lc2_nodes(theta, directions, offsets)
    require((points >= bounds[:, 0]).all() and (points <= bounds[:, 1]).all(), "Physical LC2 nodes outside prior")
    matched = projected_matched_blocks(cfg["grid"]["positions"])
    scale = production_model.scale
    output, ref_scores, zero_scores = [], [], []
    for y, nodes in zip(observations, points, strict=True):
        values = []
        for node in nodes:
            cov, amp, _, _ = production_model.kernel.evaluate(node)
            exact = _gaussian(cov, y, production_model.log_scale)
            prod = production_model.clean_log_likelihood(y, node)
            null = ExplicitDensity(cov, None, (), amp, None, production_model.log_scale,
                                   production_model.fit_opt["lambda_value"], production_model.fit_opt["delta_cap"])
            no_correction = null.evaluate(y)[0]
            a_matched = matched_log_density(y * scale, matched(node))
            values.append(np.column_stack((exact, prod[:, 0], no_correction, a_matched, prod[:, 1:])))
        output.append(np.stack(values))
        cov = production_model.kernel.evaluate(nodes[0])[0]
        white = np.linalg.solve(np.linalg.cholesky(cov), y.T).T @ production_model.basis
        # At every VP time, forward-evolved standard Gaussian remains N(0,I).
        # Compare the explicit control score to an independent gradient.
        h = 2e-5
        steps = h * np.eye(DIM)
        plus = -.5 * np.sum((white[:, None] + steps)**2, axis=-1)
        minus = -.5 * np.sum((white[:, None] - steps)**2, axis=-1)
        zero_scores.append(-white)
        ref_scores.append((plus - minus) / (2*h))
    arrays = dict(theta=theta, observations=observations, nodes=points, directions=directions,
                  density=np.stack(output), zero_state_score=np.stack(zero_scores),
                  reference_state_score=np.stack(ref_scores), offsets=offsets,
                  pair_indices=np.asarray(np.triu_indices(points.shape[1], 1)).T)
    require(all(np.isfinite(x).all() for x in arrays.values()), "Nonfinite LC2 control")
    path = root / "lc2-physical.npz"
    atomic_npz(path, **arrays)
    result = _lc2_summary(arrays, cfg)
    result.update(protocol_sha256=protocol_sha256, panel_sha256=sha(path),
                  seeds=cfg["physical"]["seed_order"], seconds=perf_counter() - start)
    atomic_json(root / "lc2-physical-receipt.json", result)
    return result


def verify_lc2_physical(out, cfg, protocol_sha256, theta, observations, directions, oracle):
    """Replay LC2 against the separate Fourier and signed-normal implementation."""
    root = _root(out, protocol_sha256)
    path = root / "lc2-physical.npz"
    data, receipt = archive(path), read(root / "lc2-physical-receipt.json")
    require(receipt["protocol_sha256"] == protocol_sha256 and receipt["panel_sha256"] == sha(path),
            "Independent physical LC2 panel binding")
    tolerance = cfg["lc2"]["replay_tolerance"]
    np.testing.assert_array_equal(data["theta"], theta)
    np.testing.assert_array_equal(data["observations"], observations)
    np.testing.assert_array_equal(data["directions"], np.asarray(directions)[:3])
    offsets = np.asarray(cfg["lc2"]["pair_offsets"])
    np.testing.assert_array_equal(data["offsets"], offsets)
    pairs = np.asarray(np.triu_indices(data["nodes"].shape[1], 1)).T
    np.testing.assert_array_equal(data["nodes"], _lc2_nodes(theta, data["directions"], offsets))
    np.testing.assert_array_equal(data["pair_indices"], pairs)
    matched = projected_matched_blocks(cfg["grid"]["positions"])
    scale = oracle.parent["scale"]
    scale_log = np.log(scale).sum()
    independent_rows, analytic_score = [], []
    for y, nodes in zip(data["observations"], data["nodes"], strict=True):
        rows = []
        for node in nodes:
            b = oracle.at(node, y)
            c = oracle.kernel.evaluate(node)[0]
            exact = _gaussian(c, y, scale_log)
            blocks = matched(node)
            flat = (y * scale).reshape(len(y), -1, 6)
            a = sum(_gaussian(v, ys, 0.) for v, ys in zip(blocks, flat.transpose(1, 0, 2), strict=True))
            rows.append(np.column_stack((exact, b[:, 0], exact, a, b[:, 1:])))
        independent_rows.append(np.stack(rows))
        c = oracle.kernel.evaluate(nodes[0])[0]
        analytic_score.append(-np.linalg.solve(np.linalg.cholesky(c), y.T).T @ oracle.basis)
    independent_rows, analytic_score = np.stack(independent_rows), np.stack(analytic_score)
    density_error = float(np.max(abs(independent_rows - data["density"])))
    score_error = float(np.max(abs(analytic_score - data["zero_state_score"])))
    require(max(density_error, score_error) <= tolerance, "Independent physical LC2 density/score replay")
    result = _lc2_summary({**data, "density": independent_rows, "zero_state_score": analytic_score}, cfg)
    for name in ("E0_nat", "threshold_nat", "rmse_nat", "score_rmse"):
        np.testing.assert_allclose(result[name], receipt[name], rtol=0, atol=tolerance)
    require(result["gates"] == receipt["gates"] and result["passed"] == receipt["passed"],
            "Independent physical LC2 decision differs")
    result.update(independent=True, panel_sha256=sha(path), protocol_sha256=protocol_sha256,
                  maximum_density_replay_nat=density_error, maximum_zero_score_replay=score_error)
    return result
