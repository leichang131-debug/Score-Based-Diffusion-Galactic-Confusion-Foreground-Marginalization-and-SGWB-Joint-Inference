"""Replay the single registered Development B percentile design."""

from hashlib import sha256
from pathlib import Path
import sys
import time

import numpy as np

import tdcii_risk_design as stage_a
from tdcii_budget_data import read, require
from tdcii_risk_physical import atomic_json, atomic_npz

N = 512
R = 32
MIX_N = 64
MIX_R = 16
BLOCKS = 32
TRIALS_PER_BLOCK = 256
BOOTSTRAPS = 16000
SUPPORT_COLUMNS = ("diag", "mixed", "projection", "tensor")
RISK_COLUMNS = ("P_ACC_AST", "P_NLL_per_dim", "G_NLL_per_dim")


def _inputs(root, cfg, protocol_sha256):
    rule = cfg["statistics"]
    design = cfg["design"]
    require((design["n"], design["r"], design["method"], design["mixture_centers"])
            == (N, R, "percentile", MIX_N), "B runs exactly the single nominated design")
    require(rule["outer_draws"] == BLOCKS * TRIALS_PER_BLOCK
            and rule["trial_block_size"] == TRIALS_PER_BLOCK
            and rule["bootstrap_draws"] == BOOTSTRAPS
            and rule["mixture_rule"]["repeats"] == MIX_R,
            "Incorrect Development B Monte Carlo or mixture denominator")
    require(tuple(rule["null_scenarios"]) == stage_a.NULL_SCENARIOS and rule["mc_claims"] == 14
            and rule["direct_screen"] is True,
            "Frozen Development B inference and error allocation")
    require(tuple(rule["centers"]) == (N,) and tuple(rule["repeats"]) == (R,)
            and tuple(rule["methods"]) == ("percentile",), "No post-selection design comparison in B")
    require(len(protocol_sha256) == 64, "Expected a frozen registration")
    cohort_paths = (root / "physical.npz", root / "mixture.npz")
    panel = stage_a._read_npz(cohort_paths[0], ("fourth", "physical"))
    paired = stage_a._read_npz(cohort_paths[1], ("mixture", "zero"))
    fourth, physical = panel["fourth"], panel["physical"]
    mse, zero = paired["mixture"], paired["zero"]
    require(fourth.shape == (N, 2, 4) and physical.shape == (N, R, 2, 3)
            and mse.shape == (MIX_N, MIX_R, 2) and zero.shape == (MIX_N, MIX_R),
            "B must include all 512 physical centers and all 64 known-mixture centers")
    require(all(np.isfinite(row).all() for row in (fourth, physical, mse, zero)) and
            np.min(mse) >= 0. and np.min(zero) >= 0., "Invalid calibration inputs")
    identity = dict(protocol_sha256=protocol_sha256,
                    cohort_sha256={p.name: stage_a._sha(p) for p in cohort_paths},
                    script_sha256=stage_a._sha(Path(__file__)),
                    shared_math_sha256=stage_a._sha(Path(stage_a.__file__)),
                    block_size=TRIALS_PER_BLOCK, n_blocks=BLOCKS,
                    bootstrap_draws=BOOTSTRAPS, stage="development_B")
    return fourth.reshape(N, 8), physical.mean(axis=(1, 2)), mse, zero, identity


def _bound(sampling, rule):
    """Return original, expanded and four scenario risk bounds."""
    original = stage_a.ORIGINAL_MOMENTS
    allowance = np.asarray(rule["fourth_allowance"], dtype=float)
    fourth_pad = np.tile(allowance, 2)
    original_4 = np.quantile(sampling[:, original], 1-rule["fourth_original_alpha"], axis=0,
                            method="linear") + fourth_pad[original]
    expanded_8 = np.quantile(sampling[:, :8], 1-rule["fourth_expanded_alpha"], axis=0,
                            method="linear") + fourth_pad
    risk_6 = np.quantile(sampling[:, 8:], 1-rule["risk_alpha"], axis=0, method="linear")
    risk = np.column_stack((risk_6[:4], np.broadcast_to(risk_6[4:], (4, 2))))
    risk += np.asarray(rule["risk_allowance"], dtype=float)
    return original_4, expanded_8, risk


def _observed_gate(f4, f8, risk, rule):
    margin = np.asarray(rule["risk_margins"])
    return bool(np.all(f4 <= 0.) and np.all(f8 <= 0.)
                and np.all(f8[stage_a.FULL_TENSORS] < 0.)
                and np.all(risk <= margin))


def _block(fourth, risks, contrasts, cfg, block):
    """Use shared whole-center bootstrap and mixture indices for all endpoints."""
    start = time.perf_counter()
    rule = cfg["statistics"]
    n0, n1 = cfg["streams"]["confirmation"], cfg["streams"]["stress"]
    c_rng = np.random.default_rng([n0, block, 1])
    i_rng = np.random.default_rng([n0, block, 2])
    m_rng = np.random.default_rng([n0, block, 3])
    s_rng = np.random.default_rng([n1, block, 1])
    center_hash, inner_hash, mixture_hash, stress_hash = [sha256() for _ in range(4)]
    null = np.empty((TRIALS_PER_BLOCK, 4, 3), dtype=bool)
    endpoints = np.empty_like(null)
    joint = np.empty((TRIALS_PER_BLOCK, 2), dtype=bool)
    truth4, truthrisk, truthmix = fourth.mean(axis=0), risks.mean(axis=0), contrasts.mean(axis=(0, 1))
    stress = rule["stress_parameters"]
    weak = 1.-rule["weak_alt_gap_fraction"]
    additive_weak_risk = weak*(np.asarray(rule["risk_margins"]) - truthrisk)
    original = stage_a.ORIGINAL_MOMENTS
    for k in range(TRIALS_PER_BLOCK):
        ids = c_rng.integers(N, size=N, dtype=np.uint16)
        stage_a._digest(center_hash, ids)
        mix_ids = m_rng.integers(MIX_N, size=MIX_N, dtype=np.uint16)
        mix_r = m_rng.integers(MIX_R, size=(MIX_N, MIX_R), dtype=np.uint16)
        stage_a._digest(mixture_hash, mix_ids)
        stage_a._digest(mixture_hash, mix_r)
        mix = contrasts[mix_ids[:, None], mix_r].mean(axis=(0, 1))
        rare_center = s_rng.random(N) < stress["center_probability"]
        rare_real = s_rng.random((N, R))
        stress_hash.update(rare_center.tobytes())
        stress_hash.update(rare_real.astype("<f8", copy=False).tobytes())
        shocks = stage_a._stress_shifts(N, R, stress, rare_center, rare_real)
        row = risks[ids]
        values = np.column_stack((fourth[ids], row[:, :1]+shocks, row[:, 1:]))
        samples = stage_a._inner_draws(i_rng, inner_hash, values, BOOTSTRAPS)
        orig, expanded, risk = _bound(samples, rule)
        hit4 = orig <= truth4[original]
        hit8 = expanded <= truth4
        hit8[stage_a.FULL_TENSORS] = expanded[stage_a.FULL_TENSORS] < truth4[stage_a.FULL_TENSORS]
        endpoints[k] = risk <= truthrisk
        null[k] = np.column_stack((np.full(4, hit4.any()), np.full(4, hit8.any()),
                                   endpoints[k].any(axis=1)))
        joint[k, 0] = _observed_gate(orig, expanded, risk[0], rule) and np.all(mix <= 0.)
        joint[k, 1] = (_observed_gate(orig-weak*truth4[original], expanded-weak*truth4,
                                      risk[0]+additive_weak_risk, rule)
                       and np.all(mix-weak*truthmix <= 0.))

    info = dict(block=block, outer_trials=TRIALS_PER_BLOCK,
                center_index_sha256=center_hash.hexdigest(), common_bootstrap_index_sha256=inner_hash.hexdigest(),
                mixture_index_sha256=mixture_hash.hexdigest(), stress_draw_sha256=stress_hash.hexdigest(),
                seconds=time.perf_counter()-start, peak_rss_gib=stage_a._rss())
    return dict(null_events=null, risk_endpoint_events=endpoints, joint_power=joint), info


def _direct_screen(fourth, risks, mse, zero, cfg):
    """Evaluate direct, same-coordinate bounds on the complete independent B sample."""
    rule = cfg["statistics"]
    rng = np.random.default_rng([cfg["streams"]["confirmation"], BLOCKS, 2])
    digest = sha256()
    values = np.column_stack((fourth, np.repeat(risks[:, :1], 4, axis=1), risks[:, 1:]))
    draws = stage_a._inner_draws(rng, digest, values, BOOTSTRAPS)
    original, expanded, physical = _bound(draws, rule)
    rmse = np.sqrt(mse.mean(axis=(0, 1)))
    d_rmse = float(np.sqrt(zero.mean()))
    mix = rule["mixture_rule"]
    ceiling = min(mix["abs_rmse"], mix["ratio"]*d_rmse)
    gates = dict(
        fourth_original=bool(np.all(original <= 0.)),
        fourth_expanded=bool(np.all(expanded <= 0.) and np.all(expanded[stage_a.FULL_TENSORS] < 0.)),
        physical_risk=bool(np.all(physical[0] <= rule["risk_margins"])),
        mixture_two_seeds=bool(np.all(rmse <= ceiling)),
    )
    detail = dict(passed=all(gates.values()), gates=gates, original_fourth_upper=original.tolist(),
                  expanded_fourth_upper=expanded.tolist(), physical_risk_upper=physical[0].tolist(),
                  mean_fourth=fourth.mean(axis=0).reshape(2, 4).tolist(), mean_physical_risk=risks.mean(axis=0).tolist(),
                  mixture_rmse_by_seed=rmse.tolist(), mixture_zero_rmse=d_rmse,
                  mixture_rmse_ceiling=ceiling, common_bootstrap_index_sha256=digest.hexdigest())
    return detail, dict(direct_fourth_original_upper=original, direct_fourth_expanded_upper=expanded,
                        direct_risk_upper=physical[0])


def calibrate(root, cfg, protocol_sha256):
    """Run B without drawing from any formal 02.9 or item 03 namespace."""
    root = Path(root)
    start = time.perf_counter()
    fourth, risks, mse, zero, identity = _inputs(root, cfg, protocol_sha256)
    rule = cfg["statistics"]
    contrasts = stage_a._mix_contrasts(mse, zero, rule["mixture_rule"])
    stage_dir = root / ".calibration-blocks"
    stage_dir.mkdir(exist_ok=True)
    records, chunks = [], []
    elapsed = 0.
    for block in range(BLOCKS):
        result = stage_dir / f"block-{block:02d}.npz"
        receipt = result.with_suffix(".json")
        if receipt.exists():
            rec = read(receipt)
            require(rec["identity"] == identity and rec["block"] == block and
                    rec["npz_sha256"] == stage_a._sha(result),
                    "Different code, inputs or protocol in Development B checkpoint")
            events = stage_a._read_npz(result)
        else:
            require(elapsed < rule["max_seconds"], "Frozen calibration resource budget exhausted")
            events, rec = _block(fourth, risks, contrasts, cfg, block)
            atomic_npz(result, **events)
            rec.update(npz_sha256=stage_a._sha(result), identity=identity)
            atomic_json(receipt, rec)
            print(f"Development B risk calibration block {block+1}/{BLOCKS} completed in {rec['seconds']:.1f}s.",
                  flush=True)
        require(events["null_events"].shape == (TRIALS_PER_BLOCK, 4, 3)
                and events["risk_endpoint_events"].shape == (TRIALS_PER_BLOCK, 4, 3)
                and events["joint_power"].shape == (TRIALS_PER_BLOCK, 2),
                "Checkpoint must contain each registered trial")
        elapsed += rec["seconds"]
        chunks.append(events)
        records.append(rec)
    full = {field: np.concatenate([a[field] for a in chunks]) for field in chunks[0]}
    size = rule["outer_draws"]
    mc_alpha = rule["mc_alpha"]/rule["mc_claims"]
    null_count = full["null_events"].sum(axis=0)
    joint_count = full["joint_power"].sum(axis=0)
    null_upper = stage_a._upper_count(null_count, size, mc_alpha)
    joint_lower = stage_a._lower_count(joint_count, size, mc_alpha)
    direct, bounds = _direct_screen(fourth, risks, mse, zero, cfg)
    gates = dict(null_false_pass=bool(np.all(null_upper <= rule["family_false_pass_max"])),
                 joint_power=bool(np.all(joint_lower >= rule["joint_power_min"])),
                 direct_screen=direct["passed"], calibration_runtime=bool(elapsed <= rule["max_seconds"]))
    archive = root / "calibration-trials.npz"
    atomic_npz(archive, **full, **bounds, global_trial_index=np.arange(size, dtype=np.int64))
    block_book = root / "calibration-block-receipt.json"
    atomic_json(block_book, dict(identity=identity, blocks=records,
                                event_archive_sha256=stage_a._sha(archive)))
    report = dict(
        stage="development_B", design=cfg["design"], protocol_sha256=protocol_sha256, gates=gates,
        passed_statistical_validation=all(gates.values()),
        null_scenarios=list(stage_a.NULL_SCENARIOS), endpoint_groups=list(stage_a.ENDPOINT_GROUPS),
        alternatives=list(stage_a.ALTERNATIVES), risk_labels=list(RISK_COLUMNS),
        fourth_coordinates=list(SUPPORT_COLUMNS), null_counts=null_count.tolist(),
        risk_endpoint_null_counts=full["risk_endpoint_events"].sum(axis=0).tolist(),
        null_upper=null_upper.tolist(), joint_counts=joint_count.tolist(), joint_lower=joint_lower.tolist(),
        finite_registered_trials=size, bootstrap_repeats=BOOTSTRAPS,
        mc_alpha_each=mc_alpha, simultaneous_mc_claims=rule["mc_claims"],
        direct_screen=direct,
        physical_pool=dict(centers=N, realized_pairs_per_center=R, unique_observations=2*N*R),
        mixture_pool=dict(centers=MIX_N, realized_draws_per_center=MIX_R),
        elapsed_seconds=time.perf_counter()-start, block_compute_seconds=elapsed,
        peak_rss_gib=float(max(stage_a._rss(), *(p["peak_rss_gib"] for p in records))),
        identity=identity, calibration_trials_sha256=stage_a._sha(archive),
        block_receipt_sha256=stage_a._sha(block_book),
        scope=("Predesign coverage and power are conditional on the independent Development B empirical pool "
               "and the four preregistered boundary shapes. No posterior sampling."),
        formal_02_9_stream_opened=False, item_03_stream_opened=False,
    )
    atomic_json(root / "calibration.json", report)
    return report
