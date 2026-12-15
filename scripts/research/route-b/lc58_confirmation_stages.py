"""Numerical and known-answer gates and fixed-observation grids for LC5.8."""

import runpy

import numpy as np
from scipy.linalg import solve

P = runpy.run_path("scripts/research/route-b/run-tdcii-p66-lc58-prep.py")
READ, ARRAY, DIGEST, CHECK = (P[k] for k in ("read", "arrays", "digest", "check"))
MODELS, KERNEL = P["models"], P["kernel"]
FROZEN = P["EVIDENCE"]


def registered_probes():
    receipt = READ(FROZEN / "confirmation-probes.json")
    path = FROZEN / "confirmation-probes.npz"
    CHECK(DIGEST(path) == receipt["archive_sha256"], "Frozen LC1 and LC4 probes")
    return receipt, ARRAY(path)


def save_arrays(out, name, arrays):
    path = out / name
    np.savez_compressed(path, **arrays)
    return {"path": name, "sha256": DIGEST(path)}


def normalized_flow(s, ops, weights, z, q):
    from sgwb_diffusion.likelihoods.probability_flow import (
        FlowSettings,
        integrate_probability_flow,
        standard_normal_logpdf,
    )
    from sgwb_diffusion.models.residual_score import ScoreEvaluation
    from sgwb_diffusion.models.vp import VPSchedule

    optimizer = s["model_cfg"]["optimizer"]
    numerical = s["model_cfg"]["numerical"]
    schedule = VPSchedule(optimizer["beta_start"], optimizer["beta_end"])

    def log(x, time):
        return float(ops["single_log"](weights, x, q, time))

    def field(x, time):
        score, divergence = ops["single_field"](weights, x, q, time)
        return ScoreEvaluation(np.asarray(score), float(divergence))

    strict, tight = [
        integrate_probability_flow(
            z, field, schedule, log, FlowSettings(
                rtol=numerical[f"{level}_rtol"], state_atol=numerical[f"{level}_atol"],
                integral_atol=numerical[f"{level}_atol"],
            ),
        )
        for level in ("strict", "tighter")
    ]
    terminal_diff = standard_normal_logpdf(tight.terminal_state, 1.) - tight.terminal_logpdf
    return log(z, 0.), strict.model_logpdf, tight.model_logpdf, terminal_diff, strict.nfe, tight.nfe


def lc1(out, s, observations, rehearsal=False):
    from sgwb_diffusion.likelihoods.probability_flow import FlowError

    layout, probes = registered_probes()
    ops, weights = MODELS(s)
    covariance = KERNEL()
    thresholds = s["cfg"]
    rows, evidence = [], {}
    for key in layout["observation_keys"]:
        center, law, replicate = (key[k] for k in ("center", "law", "replicate"))
        points = probes[f"center-{center}/lc1"]
        indices = np.arange(len(points))
        y = observations[center, law][replicate:replicate + 1]
        CHECK(y.shape == (1, P["D"]) and np.isfinite(y).all(), "Registered LC1 observation")
        for seed, weight in zip(s["cfg"]["seeds"], weights, strict=True):
            values, failures = [], []
            for index in indices:
                theta = points[index]
                try:
                    z, q, det = P["state"](covariance(theta), y, theta, s)
                    terms = np.asarray(normalized_flow(s, ops, weight, z[0], q[0]))
                    terms[:3] += det
                    CHECK(np.isfinite(terms).all(), "Finite LC1 values")
                except (FlowError, ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                    failures.append({"probe": int(index), "status": getattr(exc, "status", type(exc).__name__),
                                     "message": str(exc), "nfe": getattr(exc, "nfe", None)})
                    terms = np.full(6, np.nan)
                values.append(terms)
            a = np.asarray(values)
            prefix = f"center-{center}/{law}/seed-{seed}"
            evidence[f"{prefix}/index"] = indices
            evidence[f"{prefix}/theta"] = points[indices]
            evidence[f"{prefix}/values"] = a
            finite = a[np.isfinite(a).all(axis=1)]
            if len(finite):
                error = float(np.ptp(finite[:, 0] - finite[:, 1]))
                refinement = float(np.max(np.abs(finite[:, 1] - finite[:, 2])))
                terminal = float(np.max(np.abs(finite[:, 3])))
                passed = (not failures and len(finite) == len(indices)
                          and error <= thresholds["lc1_pair_range"]
                          and max(refinement, terminal) < thresholds["lc1_refine_terminal"])
            else:
                error = refinement = terminal = None
                passed = False
            rows.append(dict(center=center, law=law, replicate=replicate, seed=seed,
                             probes=len(indices), frozen_probes=len(points),
                             numerical_failures=failures, pair_error_range_nat=error,
                             strict_refinement_max_nat=refinement, terminal_sensitivity_max_nat=terminal,
                             passed=passed))
    return dict(passed=all(row["passed"] for row in rows), rows=rows,
                columns=["analytic_nat", "strict_pf_nat", "tighter_pf_nat",
                         "gaussian_minus_analytic_terminal_nat", "strict_nfe", "tighter_nfe"],
                archive=save_arrays(out, "lc1-values.npz", evidence))


def dense_gaussian(covariance, y):
    """Direct normalized raw density by a determinant and a symmetric solve."""
    scale = np.sqrt(np.diag(covariance))
    correlation = covariance / (scale[:, None] * scale[None, :])
    sign, logdet = np.linalg.slogdet(correlation)
    CHECK(sign == 1 and np.isfinite(logdet), "Independent positive Gaussian determinant")
    scaled = y / scale
    metric = np.einsum("ni,in->n", scaled, solve(correlation, scaled.T, assume_a="pos"))
    return (y.shape[1] / 3 * np.log(6) - np.log(scale).sum()
            - .5 * (metric + logdet + y.shape[1] * np.log(2 * np.pi)))


def parameter_pairs(theta, directions, offsets):
    return theta[..., None, None, :] + directions[:, None, :] * offsets[:, None]


def mixture_observations(s, namespace, config):
    """Create new observations from the registered same-moment conditional law."""
    # Split the registered control namespace into deterministic independent streams.
    design, draw = np.random.SeedSequence(namespace).spawn(2)
    design_seed = int(design.generate_state(1)[0])
    S, H, R = P["S"], P["H"], P["R"]
    parent = S["settings"]()[1]
    broad, repeats = 32, 16
    theta, stress = H["centers"](
        parent, {"broad_centers": broad, "design_seed": design_seed},
        s["dirs"], s["bounds"], "screen",
    )
    scale = np.diff(s["bounds"], axis=1).ravel()
    q = 2 * (theta - s["bounds"][:, 0]) / scale - 1
    # Compare only historical development cohorts. The unopened namespace and
    # its observation payload have no role in the rehearsal.
    original = ARRAY(H["OLD"] / "synthetic/mixture.npz")
    repair = ARRAY(S["REPAIR"] / "screen/mixture.npz")
    screen = ARRAY(P["SCREEN"] / "synthetic.npz")
    historical = np.unique(np.vstack([original[f"{split}/q"] for split in
                                     ("train", "dev", "direction_test", "ten_test")]), axis=0)
    repair_centers = 2 * (repair["test_centers"] - s["bounds"][:, 0]) / scale - 1
    prior_q = np.vstack((historical, repair_centers, np.unique(screen["q"], axis=0)))
    CHECK(np.min(np.linalg.norm(q[:, None] - prior_q[None], axis=-1)) > 1e-12,
          "Independent LC2 mixture conditions")
    q = np.repeat(q, repeats, axis=0)
    dq = 2 * s["dirs"] / scale
    law_direction = dq[1] / np.linalg.norm(dq[1])
    rng = np.random.default_rng(draw)
    white = rng.standard_normal((len(q), P["D"]))
    mean = R["mu_at"](q, law_direction)
    white[:, 0] = rng.choice([-1., 1.], len(q)) * mean + np.sqrt(1 - mean**2) * white[:, 0]
    y = white @ R["bases"]().T
    prior_y = [original[f"{split}/z"] for split in ("train", "dev", "direction_test", "ten_test")]
    prior_y += [repair["observation"], screen["y"]]
    row_hash = H["J"].row_hash
    history = {row_hash(row) for row in np.vstack(prior_y)}
    current = {row_hash(row) for row in y}
    CHECK(len(current) == len(y) and not current & history, "Independent LC2 mixture realizations")
    pair_q = parameter_pairs(q, dq, np.asarray(config["pair_offsets"]))
    CHECK(np.all(np.abs(pair_q) < 1), "Frozen mixture pairs inside prior")
    exact = R["mix_log"](y, q, law_direction)
    pair_exact = R["mix_log"](y[:, None, None], pair_q, law_direction) - exact[:, None, None]
    return dict(theta=theta, stress=stress, center=np.repeat(np.arange(len(theta)), repeats),
                y=y, q=q, pair_q=pair_q, exact_log=exact, exact_delta=pair_exact)


def lc2(out, s, observations, mixture_namespace, rehearsal=False):
    expected_namespace = s["cfg"]["future_namespace"]["mixture"]
    CHECK((rehearsal and mixture_namespace != expected_namespace
           and mixture_namespace != s["cfg"]["historical_sealed_namespace"])
          or (not rehearsal and mixture_namespace == expected_namespace),
          "LC2 mixture stream authority")
    layout, _ = registered_probes()
    config = layout["LC2"]
    ops, weights = MODELS(s)
    calibration = P["S"]["model"](s["model_cfg"], 0.)
    online, blocks = KERNEL(), P["R"]["matched_blocks"]()
    positions = s["cfg"]["positions"]
    identity_limit = 1e-7
    arrays = {}
    all_gaussian_pairs = []
    control_errors = []
    null_score_errors = []
    gaussian_rows = []
    offsets = np.asarray(config["pair_offsets"])
    for center, theta in enumerate(s["centers"][:4]):
        y = observations[center, "G"]
        CHECK(y.ndim == 2 and len(y) and y.shape[1] == P["D"] and np.isfinite(y).all(),
              "LC2 physical Gaussian observations")
        points = np.vstack((theta, parameter_pairs(theta, s["dirs"], offsets).reshape(-1, 10)))
        CHECK(np.all((points > s["bounds"][:, 0]) & (points < s["bounds"][:, 1])),
              "Frozen Gaussian pairs inside prior")
        bundle = []
        epsilon = []
        for node in points:
            cov = online(node)
            z, q, det = P["state"](cov, y, node, s)
            exact = dense_gaussian(cov, y)
            density = P["density"](ops, weights, z, q, det)
            null = np.asarray(calibration["log"](weights[0], z, q, np.zeros(len(z)))) + det
            matched = P["R"]["matched_density"](y, blocks(node)[:, positions].reshape(-1, 6, 6))
            bundle.append(np.column_stack((exact, density[:, 0], null, matched, density[:, 1:])))
            epsilon.append(np.maximum(np.abs(exact - density[:, 0]), np.abs(exact - null)))
        value = np.asarray(bundle)
        delta = value[1:] - value[0]
        control_errors.append(np.max(epsilon))
        pairs = np.triu_indices(len(points), 1)
        pair_delta = value[pairs[1]] - value[pairs[0]]
        all_gaussian_pairs.append(pair_delta.reshape(-1, value.shape[-1]))
        arrays[f"physical/{center}/theta"] = points
        arrays[f"physical/{center}/log"] = value
        arrays[f"physical/{center}/anchor_delta"] = delta
        arrays[f"physical/{center}/pair_indices"] = np.asarray(pairs).T
        arrays[f"physical/{center}/pair_delta"] = pair_delta
        arrays[f"physical/{center}/replicate"] = np.arange(len(y))
        z, q, _ = P["state"](online(theta), y, theta, s)
        time = 0.01
        for zi, qi in zip(z, q, strict=True):
            null_score = np.asarray(calibration["single_field"](weights[0], zi, qi, time)[0])
            null_score_errors.extend(null_score + zi)
    gaussian_delta = np.concatenate(all_gaussian_pairs)
    reference_error = float(np.sqrt(np.mean((gaussian_delta[:, 3] - gaussian_delta[:, 0])**2)))
    gaussian_threshold = min(config["gaussian_absolute_max_nat"],
                             config["gaussian_ratio_max"] * reference_error)
    for index, seed in enumerate(s["cfg"]["seeds"]):
        rmse = float(np.sqrt(np.mean((gaussian_delta[:, 4 + index] - gaussian_delta[:, 0])**2)))
        applies = bool(reference_error > 0.0)
        gaussian_rows.append(dict(seed=seed, rmse_nat=rmse, threshold_nat=gaussian_threshold,
                                  relative_gate_applicable=applies,
                                  passed=bool(rmse <= (gaussian_threshold if applies else identity_limit))))
    synthetic = mixture_observations(s, mixture_namespace, config)
    mixture_reference = float(np.sqrt(np.mean(synthetic["exact_delta"]**2)))
    mixture_relative_gate = mixture_reference > 0.0
    mixture_threshold = (min(config["same_moment_absolute_max_nat"],
                             config["same_moment_ratio_max"] * mixture_reference)
                         if mixture_relative_gate else identity_limit)
    mixture_rows = []
    for key in ("theta", "stress", "center", "y", "q", "pair_q", "exact_log", "exact_delta"):
        arrays[f"mixture/{key}"] = synthetic[key]
    for seed in s["cfg"]["seeds"]:
        weights_m = P["S"]["fit_weight"](s["shrink"], "mixture", seed)
        prediction = P["S"]["mixture_prediction"](synthetic, ops, weights_m)
        residual = prediction["delta"] - synthetic["exact_delta"]
        rmse = float(np.sqrt(np.mean(residual**2)))
        subset = synthetic["stress"][synthetic["center"]]
        mixture_rows.append(dict(seed=seed, rmse_nat=rmse, threshold_nat=mixture_threshold,
                                 relative_gate_applicable=mixture_relative_gate,
                                 broad_rmse_nat=float(np.sqrt(np.mean(residual[~subset]**2))),
                                 stress_rmse_nat=float(np.sqrt(np.mean(residual[subset]**2))),
                                 density_rmse_nat=float(np.sqrt(np.mean(
                                     (prediction["log"] - synthetic["exact_log"])**2))),
                                 passed=rmse <= mixture_threshold))
        for key, value in prediction.items():
            arrays[f"mixture/seed-{seed}/{key}"] = value
    identity_error = float(max(control_errors))
    null_score_rmse = float(np.sqrt(np.mean(np.square(null_score_errors))))
    gates = dict(exact_zero_correction=identity_error <= identity_limit,
                 zero_correction_score_identity=null_score_rmse <= identity_limit,
                 physical_gaussian=all(x["passed"] for x in gaussian_rows),
                 same_moment_mixture=all(x["passed"] for x in mixture_rows))
    executed = bool(gates["exact_zero_correction"] and gates["zero_correction_score_identity"]
                    and all(np.isfinite(a).all() for a in arrays.values()))
    return dict(passed=executed and all(gates.values()), execution_passed=executed,
                gates=gates, identity_error_nat=identity_error,
                identity_threshold_nat=identity_limit, analytic_null_score_rmse=null_score_rmse,
                physical_G_E0_nat=float(reference_error), physical_gaussian=gaussian_rows,
                physical_gaussian_pair_policy="all unordered pairs among anchor and direction nodes",
                physical_gaussian_total_pairs=len(gaussian_delta),
                physical_columns=["A-correlated-dense independent oracle", "A-correlated-dense Cholesky",
                                  "analytic zero-correction", "A-matched", "B-seed-1", "B-seed-2"],
                mixture_E0_nat=mixture_reference, same_moment_mixture=mixture_rows,
                mixture_centers=len(synthetic["theta"]), mixture_observations=len(synthetic["y"]),
                mixture_namespace=mixture_namespace, offsets_u=offsets.tolist(),
                archive=save_arrays(out, "lc2-values.npz", arrays))


def summarize_cut(geometry, relative, model_names):
    coords = [np.asarray(v) for v in geometry["coordinates"]]
    ids = np.asarray(geometry["ids"])
    field = relative[ids]
    anchor = np.argwhere(ids == 0)
    CHECK(anchor.shape == (1, len(coords)), "Grid contains the anchor exactly once")
    i0 = tuple(int(x) for x in anchor[0])
    result = {"axes": geometry["axes"], "mode": geometry["mode"], "models": {}}
    for model, name in enumerate(model_names):
        values = field[..., model]
        imax = np.unravel_index(np.argmax(values), values.shape)
        maximum = float(values[imax])
        entry = {"peak": [float(coord[i]) for coord, i in zip(coords, imax, strict=True)],
                 "peak_delta_nat": maximum,
                 "peak_on_edge": [i in (0, len(coord) - 1)
                                  for coord, i in zip(coords, imax, strict=True)],
                 "ties_at_peak": int(np.sum(values == maximum)),
                 "curvature_at_anchor": []}
        for axis, (coord, index) in enumerate(zip(coords, i0, strict=True)):
            if index in (0, len(coord) - 1):
                entry["curvature_at_anchor"].append(None)
                continue
            samples = list(i0)
            samples[axis] = slice(index - 1, index + 2)
            lo, mid, hi = values[tuple(samples)]
            left, right = np.diff(coord[index - 1:index + 2])
            curvature = 2 * ((hi - mid) / right - (mid - lo) / left) / (left + right)
            entry["curvature_at_anchor"].append(float(curvature))
        if len(coords) == 2:
            ridge_indices = np.argmax(values, axis=1)
            entry["ridge_second_axis"] = coords[1][ridge_indices].tolist()
            entry["ridge_delta_nat"] = np.max(values, axis=1).tolist()
            entry["ridge_on_second_axis_edge"] = ((ridge_indices == 0)
                                                 | (ridge_indices == len(coords[1]) - 1)).tolist()
            i, j = i0
            mixed = None
            if 0 < i < len(coords[0]) - 1 and 0 < j < len(coords[1]) - 1:
                dx = coords[0][i + 1] - coords[0][i - 1]
                dy = coords[1][j + 1] - coords[1][j - 1]
                mixed = float((values[i + 1, j + 1] - values[i + 1, j - 1]
                               - values[i - 1, j + 1] + values[i - 1, j - 1]) / (dx * dy))
            entry["mixed_curvature_near_anchor"] = mixed
        result["models"][name] = entry
    return result


def lc4(out, s, observations, rehearsal=False):
    layout, probes = registered_probes()
    ops, weights = MODELS(s)
    online = KERNEL()
    matched = P["R"]["matched_blocks"]()
    positions = s["cfg"]["positions"]
    names = ["A-matched", "A-correlated-dense"] + [f"B-{seed}" for seed in s["cfg"]["seeds"]]
    rows, evidence = [], {}
    center_nodes = {}
    for key in layout["observation_keys"]:
        center, law, replicate = (key[k] for k in ("center", "law", "replicate"))
        anchor = s["centers"][center]
        metadata = layout["layout"][f"center-{center}"]
        points, geometry = probes[f"center-{center}/grid"], metadata["geometry"]
        CHECK(len(points) == metadata["grid_coordinates"], "Complete registered LC4 grid")
        CHECK(np.array_equal(points[0], anchor), "Registered LC4 anchor")
        prefix = f"center-{center}/{law}"
        y = observations[center, law][replicate:replicate + 1]
        CHECK(y.shape == (1, P["D"]) and np.isfinite(y).all(), "Registered LC4 observation")
        evidence[f"{prefix}/theta"] = points
        try:
            if center not in center_nodes:
                center_nodes[center] = [(online(theta), matched(theta)[:, positions].reshape(-1, 6, 6))
                                        for theta in points]
            transformed = [P["state"](dense, y, theta, s)
                           for (dense, _), theta in zip(center_nodes[center], points, strict=True)]
            z, q, det = zip(*transformed, strict=True)
            values = P["density"](ops, weights, np.concatenate(z), np.concatenate(q), np.asarray(det))
            gaussian = np.asarray([P["R"]["matched_density"](y, blocks)[0]
                                   for _, blocks in center_nodes[center]])
            raw = np.column_stack((gaussian, values))
            CHECK(np.isfinite(raw).all(), "Finite LC4 Gaussian and learned grid")
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            rows.append(dict(center=center, law=law, replicate=replicate, nodes=len(points),
                             numerical_status="numerical_failure", error=str(exc),
                             interpretation="insufficient_evidence"))
            continue
        delta = raw - raw[0]
        # Use the exact dense Gaussian as the normalized base. Also record
        # total changes relative to the historical A-matched comparator.
        correction = delta[:, 2:] - delta[:, 1, None]
        covariance_change = delta[:, 1] - delta[:, 0]
        total_change = delta[:, 2:] - delta[:, 0, None]
        reconstruction = float(np.max(np.abs(covariance_change[:, None] + correction - total_change)))
        evidence.update({f"{prefix}/raw": raw,
                         f"{prefix}/delta": delta, f"{prefix}/delta_B_minus_dense": correction,
                         f"{prefix}/delta_dense_minus_matched": covariance_change,
                         f"{prefix}/delta_B_minus_matched": total_change})
        rows.append(dict(center=center, law=law, replicate=replicate, nodes=len(points),
                         frozen_nodes=metadata["grid_coordinates"], decomposition_error_nat=reconstruction,
                         max_absolute_learned_shift_nat=np.max(np.abs(correction), axis=0).tolist(),
                         max_absolute_covariance_shift_nat=float(np.max(np.abs(covariance_change))),
                         cuts=[summarize_cut(cut, delta, names) for cut in geometry],
                         numerical_status="pass" if reconstruction < 1e-10 else "numerical_failure",
                         interpretation="fixed-observation shifts reported without a coverage claim"))
    return dict(passed=all(row["numerical_status"] == "pass" for row in rows), rows=rows, columns=names,
                archive=save_arrays(out, "lc4-grids.npz", evidence))
