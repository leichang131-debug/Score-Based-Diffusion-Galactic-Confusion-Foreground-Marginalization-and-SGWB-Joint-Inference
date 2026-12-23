"""Run the registered single-cohort percentile screen for formal item 02.9."""

from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from tdcii_budget_data import read, require
from tdcii_risk_design import ORIGINAL_MOMENTS, FULL_TENSORS, _read_npz, _rss, _sha
from tdcii_risk_physical import atomic_json, atomic_npz


INPUTS = ("physical.npz", "mixture.npz", "moment-tail-diagnostics.npz")
STATISTICS_FILE = "screening-statistics.npz"
DIAGNOSTIC_FILE = "risk-and-tail-diagnostics.json"


def _locked_design(cfg):
    lock, rule = cfg["sample_lock"], cfg["statistics"]
    physical_size = lock["physical_centers"], lock["physical_pairs_per_center"]
    mixture_size = lock["mixture_centers"], lock["mixture_repeats"]
    require(physical_size == (512, 32) and mixture_size == (64, 16),
            "Wrong denominator for the registered formal screen")
    require(cfg["phase_policy"]["allow_generation"] == ["formal_02_9"]
            and not cfg["phase_policy"]["item_02_10_started"] and all(lock["sampling"].values()),
            "Only the formal 02.9 phase is enabled")
    require(rule["centers"] == [physical_size[0]] and rule["repeats"] == [physical_size[1]]
            and rule["methods"] == [lock["risk_interval"]] == ["percentile"]
            and rule["bootstrap_draws"] == lock["bootstrap_resamples"] == 16000
            and rule["bootstrap_chunk_size"] == 256
            and rule["strict_both_complete_tensor"] and lock["require_strict_complete_tensor_upper_both_seeds"],
            "Wrong percentile design for the sample-size lock")
    mapping = {"risk_alpha": "physical_risk_endpoint_alpha",
               "fourth_original_alpha": "original_fourth_endpoint_alpha",
               "fourth_expanded_alpha": "expanded_fourth_endpoint_alpha",
               "risk_margins": "physical_risk_margins",
               "risk_allowance": "physical_risk_numerical_allowance",
               "fourth_allowance": "fourth_numerical_allowance"}
    require(all(rule[key] == lock[label] for key, label in mapping.items()),
            "Statistical options differ from the formal sample lock")
    mix = rule["mixture_rule"]
    require(mix["repeats"] == mixture_size[1] and mix["abs_rmse"] == lock["mixture_rmse_max"]
            and mix["ratio"] == lock["mixture_rmse_relative_max"], "Wrong known-mixture rule")
    require(cfg["streams"] == lock["formal_streams"] and cfg["streams"]["inference"] not in {
        cfg["sealed_streams"]["unused_formal_stress"], *cfg["sealed_streams"]["item_03_and_later"]},
            "Bootstrap stream differs from the formal lock")
    return lock, rule


def _development_prerequisite(cfg, lock):
    """Check the published power and coverage evidence without resimulating it."""
    b = Path(cfg["development_b"])
    frozen = b / "formal-029-sample-lock.json"
    require(_sha(frozen) == cfg["sample_lock_sha256"] and read(frozen) == lock,
            "Published sample lock differs from this registration")
    for name, digest in lock["prerequisite_file_sha256"].items():
        require(_sha(b / name) == digest, f"Development B prerequisite changed: {name}")
    b_state = read(b / "decision.json")
    b_verifier = read(b / "independent-verification.json")
    b_result = read(b / "calibration.json")
    upper, lower = np.asarray(b_result["null_upper"]), np.asarray(b_result["joint_lower"])
    require(upper.shape == (4, 3) and lower.shape == (2,)
            and np.isfinite(upper).all() and np.isfinite(lower).all(),
            "Development B power and coverage denominators")
    require(b_state["development_B_passed"] and b_state["eligible_for_formal_02_9"]
            and b_state["formal_sample_size_lock"] == lock
            and b_verifier["passed"] and b_verifier["independent_admission"]
            and b_result["passed_statistical_validation"] and np.all(upper <= .05) and np.all(lower >= .80),
            "Development B did not clear prerequisite calibration")
    return dict(sample_lock_sha256=_sha(frozen),
                calibration_sha256=_sha(b / "calibration.json"),
                independent_verification_sha256=_sha(b / "independent-verification.json"),
                maximum_family_false_pass_upper=float(np.max(upper)),
                alternative_joint_power_lowers=lower.tolist(),
                no_formal_recalibration=True)


def _bootstrap(frame, iterations, chunk_size, seed):
    """Return complete-center indices and all paired resample statistics."""
    n = len(frame)
    generator = np.random.Generator(np.random.PCG64(seed))
    indices = np.empty((iterations, n), dtype="<u2")
    means = np.empty((iterations, frame.shape[1]))
    labels = np.arange(chunk_size, dtype=np.int32)[:, None] * n
    for start in range(0, iterations, chunk_size):
        k = min(chunk_size, iterations-start)
        ids = generator.integers(n, size=(k, n), dtype=np.uint16)
        counts = np.bincount((ids + labels[:k]).ravel(), minlength=k*n).reshape(k, n)
        indices[start:start+k] = ids
        means[start:start+k] = (counts @ frame) / n
    return indices, means


def _upper(samples, alpha):
    return np.quantile(samples, 1-alpha, axis=0, method="linear")


def _bounds(means, rule):
    pad = np.tile(rule["fourth_allowance"], 2)
    orig = _upper(means[:, ORIGINAL_MOMENTS], rule["fourth_original_alpha"]) + pad[ORIGINAL_MOMENTS]
    expanded = _upper(means[:, :8], rule["fourth_expanded_alpha"]) + pad
    # The two single-seed risk triples share the same reweightings. They are descriptive.
    risk = _upper(means[:, 8:], rule["risk_alpha"]).reshape(3, 3) + np.asarray(rule["risk_allowance"])
    return orig.reshape(2, 2), expanded.reshape(2, 4), risk[0], risk[1:]


def _mixture(n, r, mix, cfg, rule):
    candidate, exact = mix["candidate_pair"], mix["exact_pair"]
    require(candidate.shape == (2, n, r, 3, 4) and exact.shape == (n, r, 3, 4),
            "Missing registered known-mixture directions or realizations")
    errors = np.square(candidate-exact[None, ...])
    squared = errors.mean(axis=(-2, -1)).transpose(1, 2, 0)
    zero = np.square(exact).mean(axis=(-2, -1))
    require(np.isfinite(errors).all() and np.isfinite(zero).all()
            and np.allclose(squared, mix["mixture"], rtol=0, atol=1e-14)
            and np.allclose(zero, mix["zero"], rtol=0, atol=1e-14),
            "Known-mixture paired squared errors differ from the archive")
    rmse = np.sqrt(squared.mean(axis=(0, 1)))
    baseline = float(np.sqrt(zero.mean()))
    require(baseline > 0.0, "Known-mixture baseline RMSE is degenerate")
    opts = rule["mixture_rule"]
    limit = min(opts["abs_rmse"], opts["ratio"]*baseline)
    offsets = np.asarray(cfg["mixture"]["offsets"])
    near = np.sqrt(errors[..., abs(offsets)<.1].mean(axis=(1, 2, 3, 4)))
    far = np.sqrt(errors[..., abs(offsets)>.1].mean(axis=(1, 2, 3, 4)))
    return dict(centers=n, repeats=r, direction_count=3, offsets=offsets.tolist(),
                rmse_by_seed=rmse.tolist(), zero_rmse=baseline, limit=limit,
                near_rmse_by_seed=near.tolist(), far_rmse_by_seed=far.tolist(),
                passed_by_seed=(rmse <= limit).tolist(), passed=bool(np.all(rmse <= limit)))


def _influence(values):
    """Describe leverage without reweighting, dropping, or replacing any center."""
    n = len(values)
    mid = values.mean(axis=0)
    scatter = (values-mid)**2
    total = scatter.sum(axis=0)
    frac = np.divide(scatter.max(axis=0), total, out=np.zeros_like(total), where=total > 0)
    leave = (mid*n-values)/(n-1)
    return dict(center_mean=mid.tolist(), center_sample_sd=values.std(axis=0,ddof=1).tolist(),
                center_mean_range=np.stack((values.min(axis=0),values.max(axis=0))).tolist(),
                largest_variance_fraction=frac.tolist(), most_influential_center=scatter.argmax(axis=0).tolist(),
                leave_one_mean_range=np.stack((leave.min(axis=0),leave.max(axis=0))).tolist())


def _moment_and_tail_report(physical, diagnostic, cfg, n, r):
    """Keep complete-tensor contractions, directional moments, and tail labels distinct."""
    settings = cfg["diagnostics"]
    independent, own, tail = (settings[k] for k in ("independent_axes", "own_axes", "fixed_tail_roles"))
    length = independent+own+tail
    limits = {
        "theta": (n, 10), "projection_directions": (independent, 60), "tail_directions": (tail, 60),
        "own_directions": (n, own, 60), "physical_k4": (n, length), "physical_k6": (n, length),
        "candidate_k4": (n, 2, length), "candidate_k6": (n, 2, length),
        "candidate_strength": (n, 2, own), "candidate_displacement": (n, 2),
        "gram_cross": (n, 2), "gram_quadratic": (n, 2), "gram_diag": (n, 2),
        "reference_inner_products": (n, 2), "physical_tail": (n, tail, 3),
        "candidate_tail": (n, 2, tail, 3), "dense_tail": (tail, 3),
        "tail_refinement_abs": (n, tail, 3), "tail_cf_bound": (n, tail, 2),
        "tail_gaussian_variance": (n, tail), "empirical_tail_exceedances": (n, 2, tail),
    }
    for name, shape in limits.items():
        v = diagnostic[name]
        require(v.shape == shape and np.isfinite(v).all(), f"Diagnostic shape or finiteness: {name}")
    require(np.array_equal(diagnostic["theta"], physical["theta"])
            and np.array_equal(diagnostic["projection_directions"],physical["projection_directions"]),
            "High-order diagnostics do not match the registered physical centers and projections")
    require(np.all((diagnostic["empirical_tail_exceedances"] >= 0)
                   & (diagnostic["empirical_tail_exceedances"] <= r)),
            "Impossible number of observed |z|>3 exceedances")

    entries = {}
    channels = (("independent_24", slice(0, independent)),
                ("own_64", slice(independent, independent+own)),
                ("fixed_tail_8", slice(independent+own, length)))
    for label, where in channels:
        entries[label] = {}
        for q in (4, 6):
            truth = diagnostic[f"physical_k{q}"][:, where]
            cand = diagnostic[f"candidate_k{q}"][:, :, where]
            entries[label][f"kappa{q}"] = dict(
                D_rmse_to_P=float(np.sqrt(np.mean(np.square(truth)))),
                B_rmse_to_P_by_seed=np.sqrt(np.square(cand-truth[:, None, :]).mean(axis=(0, 2))).tolist())
    true4 = diagnostic["physical_k4"][:,independent:independent+own]
    chosen = abs(true4).argmax(axis=1)
    anchors = np.arange(n)
    entries["strongest_own_axis"] = dict(
        strongest_indices=chosen.tolist(),
        strongest_physical_kappa4=true4[anchors, chosen].tolist(),
        B_at_strongest_physical_axis=diagnostic["candidate_k4"][anchors, :, independent+chosen].tolist())

    quadratic = diagnostic["gram_quadratic"]
    cross = diagnostic["gram_cross"]
    diag = diagnostic["gram_diag"]
    ref = diagnostic["reference_inner_products"]
    # Agent physical archives the two terms q and q-q_diag under explicit names.
    result = dict(projection_moments=entries, tensor_products=dict(
        gram_quadratic_mean_by_seed=quadratic.mean(axis=0).tolist(),
        gram_diagonal_mean_by_seed=diag.mean(axis=0).tolist(),
        gram_cross_mean_by_seed=cross.mean(axis=0).tolist(),
        physical_inner_product_mean_by_seed=ref.mean(axis=0).tolist()),
        folded_tails=dict(
            coordinates=settings["analytic_tail_coordinates"],
            D_MAE_to_P_by_role=np.abs(diagnostic["dense_tail"]-diagnostic["physical_tail"]).mean(axis=0).tolist(),
            B_MAE_to_P_by_seed_and_role=np.abs(diagnostic["candidate_tail"]
                -diagnostic["physical_tail"][:, None]).mean(axis=0).tolist(),
            largest_numerical_refinement_by_metric=diagnostic["tail_refinement_abs"].max(axis=(0,1)).tolist(),
            observed_exceedances_by_law_and_role=diagnostic["empirical_tail_exceedances"].sum(axis=0).tolist(),
            observed_exceedance_rates_by_law_and_role=(diagnostic["empirical_tail_exceedances"].mean(axis=0)/r).tolist(),
            law_order=["G", "P"], observations_per_law=n*r))
    return result


def _profiles(physical, centers, cfg):
    theta = physical["theta"]
    t = cfg["diagnostics"]["profile_thresholds"]
    low = theta[:,0] <= t["low_acc"]
    shallow = (theta[:,6] >= t["high_ast_log_amplitude"]) & (theta[:,7] <= t["shallow_ast_slope"])
    groups = (("low_acc_only", low & ~shallow), ("high_shallow_ast_only", ~low & shallow),
              ("overlap", low & shallow), ("all_other_broad_centers", ~low & ~shallow))
    result = {}
    for name, selected in groups:
        n = int(selected.sum())
        result[name] = dict(centers=n, center_indices=np.flatnonzero(selected).tolist(),
                            mean_risk=centers[selected].mean(axis=0).tolist() if n else None)
    return result


def screen(root, cfg, protocol_sha256):
    """Evaluate one formal cohort. Stage entry and immutable ancestry are checked by the caller."""
    start = perf_counter()
    root = Path(root)
    lock, rule = _locked_design(cfg)
    prior = _development_prerequisite(cfg, lock)
    n, r = lock["physical_centers"], lock["physical_pairs_per_center"]
    num_mix, mix_repeats = lock["mixture_centers"], lock["mixture_repeats"]
    record = read(root / "registration.json")
    require(record["protocol_sha256"] == protocol_sha256
            and record["active_stream"] == "formal_02_9", "Wrong formal registration")
    paths = {name: root / name for name in INPUTS}
    fingerprints = {name: _sha(p) for name, p in paths.items()}
    for key in ("physical", "mixture"):
        receipt = read(root / f"{key}-receipt.json")
        require(receipt["protocol_sha256"] == protocol_sha256
                and receipt["panel_sha256"] == fingerprints[f"{key}.npz"],
                f"Formal {key} receipt differs from observations")
    receipt = read(root / "physical-receipt.json")
    require(receipt["artifacts_sha256"].get("moment-tail-diagnostics.npz") == fingerprints["moment-tail-diagnostics.npz"],
            "Formal high-order diagnostics differ from receipt")
    result_path = root / "screening.json"
    code_sha = _sha(Path(__file__))
    if result_path.exists():
        prior_result = read(result_path)
        require(prior_result["protocol_sha256"] == protocol_sha256
                and prior_result["cohort_sha256"] == fingerprints
                and prior_result["script_sha256"] == code_sha,
                "Formal screen already exists with different protocol, inputs or code")
        for key, digest in prior_result["artifact_sha256"].items():
            require(_sha(root / key) == digest, f"Saved formal screen artifact differs: {key}")
        return prior_result

    p = _read_npz(paths["physical.npz"], ("fourth", "physical", "seeds", "theta", "projection_directions"))
    m = _read_npz(paths["mixture.npz"], ("candidate_pair", "exact_pair", "mixture", "zero", "seeds"))
    d = _read_npz(paths["moment-tail-diagnostics.npz"])
    seed_order = cfg["physical"]["seed_order"]
    require(np.array_equal(p["seeds"], seed_order) and np.array_equal(m["seeds"], seed_order),
            "Frozen seed order differs from the cohorts")
    fourth, physical = p["fourth"], p["physical"]
    require(fourth.shape == (n, 2, 4) and physical.shape == (n, r, 2, 3)
            and m["mixture"].shape == (num_mix, mix_repeats, 2) and m["zero"].shape == (num_mix, mix_repeats)
            and np.isfinite(fourth).all() and np.isfinite(physical).all(),
            "Incomplete or nonfinite formal observations")
    mix = _mixture(num_mix, mix_repeats, m, cfg, rule)
    per_seed = physical.mean(axis=1)
    risk = per_seed.mean(axis=1)
    frame = np.column_stack((fourth.reshape(n, 8), risk, per_seed.reshape(n, 6)))
    detail = _moment_and_tail_report(p, d, cfg, n, r)
    realized_risk = physical[:, :, :, 0].mean(axis=2)
    detail.update(
        broad_pressure_profiles=_profiles(p, risk, cfg),
        broad_pressure_profiles_are_descriptive=True,
        fourth_leverage=_influence(frame[:, :8]),
        pooled_risk_leverage=_influence(risk),
        realized_ACC_AST=dict(minimum=float(realized_risk.min()), maximum=float(realized_risk.max()),
                              count_ge_plus_1=int(np.count_nonzero(realized_risk >= 1)),
                              count_le_minus_1=int(np.count_nonzero(realized_risk <= -1)),
                              absolute_quantile_99=float(np.quantile(abs(realized_risk), .99, method="linear"))))
    indices, means = _bootstrap(frame, rule["bootstrap_draws"], rule["bootstrap_chunk_size"], cfg["streams"]["inference"])
    orig, expanded, upper, upper_by_seed = _bounds(means, rule)
    gates = dict(
        fourth_original=bool(np.all(orig <= 0.)),
        fourth_expanded=bool(np.all(expanded <= 0.) and np.all(expanded.reshape(-1)[FULL_TENSORS] < 0.)),
        physical_risk=bool(np.all(upper <= rule["risk_margins"])),
        mixture_two_seeds=mix["passed"],
    )
    atomic_npz(root / STATISTICS_FILE, bootstrap_indices=indices, bootstrap_means=means, center_fourth=fourth,
               center_risk_pooled=risk, center_risk_by_seed=per_seed, fourth_original_upper=orig,
               fourth_expanded_upper=expanded, risk_upper_pooled=upper, risk_upper_by_seed=upper_by_seed)
    atomic_json(root / DIAGNOSTIC_FILE, detail)
    result = dict(
        stage="formal_02_9", protocol_sha256=protocol_sha256, cohort_sha256=fingerprints,
        script_sha256=code_sha, seeds=seed_order, gates=gates, passed_statistical_screen=all(gates.values()),
        design=cfg["design"], number_of_G_P_pairs=int(n*r), bootstrap_resamples=rule["bootstrap_draws"],
        bootstrap_index_sha256=sha256(indices.astype("<u2",copy=False).tobytes()).hexdigest(),
        quantile="ordinary linear percentile", fourth_order=rule["fourth_order"], risk_order=rule["risk_order"],
        fourth_original_means=fourth[:, :, :2].mean(axis=0).tolist(),
        fourth_expanded_means=fourth.mean(axis=0).tolist(),
        fourth_original_upper=orig.tolist(), fourth_expanded_upper=expanded.tolist(),
        complete_tensor_positive_center_counts=(fourth[:, :, 3] > 0).sum(axis=0).tolist(),
        risk_mean_pooled=risk.mean(axis=0).tolist(), risk_mean_by_seed=per_seed.mean(axis=0).tolist(),
        risk_upper_pooled=upper.tolist(), risk_upper_by_seed=upper_by_seed.tolist(),
        per_seed_risk_upper_is_descriptive=True, risk_margins=rule["risk_margins"],
        fourth_numerical_allowance=rule["fourth_allowance"], risk_numerical_allowance=rule["risk_allowance"],
        mixture=mix, development_B_calibration=prior,
        artifact_sha256={name:_sha(root / name) for name in (STATISTICS_FILE, DIAGNOSTIC_FILE)},
        wall_seconds=perf_counter()-start, peak_rss_gib=_rss(), item_02_10_started=False, item_03_opened=False,
        sampling=cfg["phase_policy"]["sampling"],
    )
    atomic_json(result_path, result)
    return result
