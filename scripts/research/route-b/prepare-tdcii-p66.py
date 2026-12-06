#!/usr/bin/env python3
"""Bind registered G/P observations and qualify normalized likelihood targets."""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import runpy

import jax
import numpy as np
from scipy.special import expit

from sgwb_diffusion.data.route_b_features import fft_real_covariance, pack_xyz
from sgwb_diffusion.likelihoods.gaussian import covariance_xyz, make_gaussian_loglike
from sgwb_diffusion.likelihoods.tdcii_correlated import load_tdcii_correlated
from sgwb_diffusion.likelihoods.tdcii_null_basis import channel_congruence

S = runpy.run_path(str(Path(__file__).with_name("run-tdcii-p6-gp-sampler.py")))
ROOT, PLAN, digest = (S[key] for key in ("ROOT", "PLAN", "digest"))
PROTOCOL = PLAN.with_name("tdcii-p66.json")
METHODS = ("A-original", "A-matched", "B-affine-VP", "B-linear", "Hybrid")


def registry():
    config = json.loads(PROTOCOL.read_bytes())
    plan, frequency, _ = S["read_contract"](ROOT, PLAN)
    if digest(PLAN) != config["matrix_sha256"]:
        raise ValueError("Changed P6 matrix")
    config["parameter_order"] = plan["prior"]["parameter_order"]
    return config, plan, frequency, S["build_registry"](plan)


def reference_inputs():
    context = json.loads(S["HANDOFF"].read_bytes())["observation"]["paths"]
    return ROOT / context["engineering_fixture"], ROOT / context["band_cache"]


def bind(folder, observation_id, cell, method, generation_sha, weight_index=0):
    jax.config.update("jax_enable_x64", True)
    config, plan, frequency, reg = registry()
    run, = [r for r in reg["posterior_runs"] if r["id"] == observation_id
            and r["role"] == "gp_development" and r["cell"] == cell and r["method"] == method]
    if (method != "B-linear" and weight_index != 0) or weight_index not in (0, 1):
        raise ValueError("Unregistered weight index")
    path = folder / "generation.json"
    if digest(path) != generation_sha:
        raise ValueError("Generation manifest SHA-256 mismatch")
    manifest = json.loads(path.read_bytes())
    if (manifest["realization_id"] != observation_id or manifest["config_sha256"] != digest(PLAN)
            or manifest["p5_locked_read"] or not manifest["truth_is_separate"]):
        raise ValueError("Generation manifest scope mismatch")
    record, = [r for r in manifest["bundles"] if r["run"] == run]
    name = f"{cell}-{method}.npz"
    if record["archive"] != name:
        raise ValueError("Unexpected observation bundle path")
    obs = S["read_fft_bundle"](folder / name, record["sha256"], run, frequency, plan["observation"]["shape"])
    ref, schedule = S["frozen_reference"](obs, frequency, plan)
    data = np.moveaxis(pack_xyz(obs), 0, -1)
    conditioned = np.einsum("ij,dfj->dfi", S["CHANNEL_BASIS"], data)
    jac = np.prod(obs.shape[:2]) * S["CHANNEL_LOGDET"]
    def gaussian(cov):
        return S["gaussian_logpdf_blocks"](conditioned, cov) + jac

    matched = lambda t: gaussian(ref.conditioned_covariance(t))
    metadata = dict(run=run, archive_sha256=record["sha256"], generation_sha256=generation_sha,
                    matrix_sha256=digest(PLAN), protocol_sha256=digest(PROTOCOL),
                    reference_context=plan["reference_context_sha256"], solver=plan["solver"],
                    prior=plan["prior"], weight_index=weight_index, backend=jax.default_backend(),
                    x64=jax.config.x64_enabled, implementation_sha256=digest(Path(__file__)),
                    fft_values_sha256=S["sha256"](obs.tobytes()).hexdigest())
    if method == "A-original":
        fixture, cache = reference_inputs()
        with np.load(fixture, allow_pickle=False) as f, np.load(cache, allow_pickle=False) as c:
            tables = [channel_congruence(f[f"table_{k}"]) for k in ("response", "acc_transfer", "oms_transfer")]
            h0 = c["hubble_si"].item()
        def original(t):
            cov = covariance_xyz(frequency, t, *tables, h0)
            return gaussian(fft_real_covariance(np.broadcast_to(cov, obs.shape[:2] + (3, 3)), ref.fft_psd_factor))
        case = {"frequency": frequency,
                "data/obs_csd_star": channel_congruence(obs.conj()[..., :, None] * obs[..., None, :])}
        case.update({f"tables/{key}": value for key, value in
                     zip(("response", "acc_transfer", "oms_transfer"), tables, strict=True)})
        complex_density = make_gaussian_loglike(case, ref.fft_psd_factor, h0)
        return metadata, ref, original, lambda t: float(complex_density(t)) + jac, None
    if method == "A-matched":
        def whitened_oracle(t):
            white = S["FixedWhitening"].load(white_path)
            return ref.prepare(t, schedule, whitening=white).raw_logpdf(pack_xyz(obs))
        white_path = S["verify_file"](ROOT, plan["sources"]["p5_whitening"])
        return metadata, ref, matched, whitened_oracle, None
    recorded = plan["models"][method][weight_index]
    weights_path = S["verify_file"](ROOT, recorded)
    white = S["FixedWhitening"].load(S["verify_file"](ROOT, plan["sources"]["p5_whitening"]))
    with np.load(weights_path, allow_pickle=False) as a:
        token = json.loads(a["identity"].item())
    model, weights = S["load_inference"](weights_path, token, whitening=white)
    params = replace(S["ParameterContract"].load(S["verify_file"](ROOT, plan["sources"]["parameters"])),
                     prior_bounds=tuple(map(tuple, plan["prior"]["bounds_code"])))
    target = S["Target"](obs, ref, schedule, white, params, model, weights, plan["solver"])
    if method == "Hybrid":
        target.fast = S["FlowSettings"](**plan["solver"]["strict"])
        target.tight = S["FlowSettings"](rtol=1e-12, state_atol=1e-14, integral_atol=1e-14)
    metadata.update(weights=recorded, whitening_sha256=white.fingerprint,
                    production_flow=vars(target.fast), reference_flow=vars(target.tight))
    return metadata, ref, lambda t: target.evaluate(t, target.fast).log_b, matched, target


def probes(bounds, config):
    low, high = bounds.T
    center = (low + high) / 2
    center[9] = -2.5
    width = (high - low) * config["joint_axis_step_prior_fraction"]
    points = {"center": center, "joint_lower_corner": low, "joint_upper_corner": high}
    for i, df in enumerate(config["peak_steps"]):
        for j, da in enumerate((-1, 0, 1)):
            t = center.copy()
            t[-2:] += [da * width[8], df]
            points[f"SW-grid-{i}-{j}"] = t
    for f in config["tail_frequencies"]:
        t = center.copy()
        t[9] = f
        points[f"tail-{f}"] = t
    for name, increments in {
        "AST": {6: 1, 7: -1}, "GB-AST": {2: 1, 6: -1},
        "GB-ACC": {2: 1, 0: -1}, "GB-OMS": {2: 1, 1: -1},
    }.items():
        v = np.zeros(10)
        for i, sign in increments.items():
            v[i] = sign * width[i]
        for sign in (-1, 1):
            points[f"{name}-{sign}"] = np.clip(center + sign * v, low, high)
    t = center.copy()
    t[:2] = low[:2]
    points["zero-ACC-OMS"] = t
    for axis, label in enumerate(config["parameter_order"]):
        for sign, direction in ((-1, "minus"), (1, "plus")):
            t = center.copy()
            t[axis] += sign * (high[axis] - low[axis]) * config["axis_step_prior_fraction"]
            points[f"axis-{label}-{direction}"] = t
    for axis in (0, 1, 9):
        label = config["parameter_order"][axis]
        for side, edge, sign in (("lower", low, 1), ("upper", high, -1)):
            anchor = center.copy()
            anchor[axis] = edge[axis]
            points[f"boundary-{label}-{side}-anchor"] = anchor
            for fraction in config["boundary_step_prior_fractions"]:
                t = anchor.copy()
                t[axis] += sign * fraction * (high[axis] - low[axis])
                points[f"boundary-{label}-{side}-{fraction}"] = t
    return points


def qualify(args):
    config, plan, _, _ = registry()
    metadata, ref, evaluate, reference, target = bind(args.bundles, args.id, args.cell, args.method,
                                                     args.generation_sha, args.weight_index)
    rows = {}
    unique = {}
    for name, t in probes(ref.prior_bounds, config).items():
        key = tuple(t)
        if key in unique:
            rows[name] = unique[key].copy()
            continue
        row = {"theta": t.tolist(), "reference_log_likelihood": float(reference(t))}
        if target is None:
            row["log_likelihood"] = float(evaluate(t))
            row["gaussian_arithmetic_error_nat"] = row["log_likelihood"] - row["reference_log_likelihood"]
        else:
            fast = target.evaluate(t, target.fast)
            strict = target.evaluate(t, target.tight)
            zero = target.evaluate(t, target.tight, zero=True)
            row.update(log_likelihood=float(fast.log_b), strict_log_likelihood=float(strict.log_b),
                       production_log_ratio=float(fast.log_r), reference_log_ratio=float(strict.log_r),
                       fast_minus_strict_nat=float(fast.log_r-strict.log_r),
                       zero_residual_error_nat=float(zero.log_r), fast_nfe=fast.nfe, strict_nfe=strict.nfe)
        rows[name] = row
        unique[key] = row
    result = {"contract": metadata, "probes": rows}
    summary, passed = acceptance(rows, args.method, config, plan)
    result.update(summary)
    center = rows["center"]
    for row in rows.values():
        row["direction_delta_nat"] = row["log_likelihood"] - center["log_likelihood"]
        if target is not None:
            row["delta_minus_matched_nat"] = row["direction_delta_nat"] - (
                row["reference_log_likelihood"] - center["reference_log_likelihood"])
    result["qualified"] = bool(passed)
    S["write"](args.output, result)
    print(args.cell, args.method, args.weight_index, result.get("pair_error_nat"), passed, flush=True)
    return passed


def acceptance(rows, method, config, plan):
    """Derive gates from the saved probe values, without trusting summary flags."""
    expected = probes(np.asarray(plan["prior"]["bounds_code"]), config)
    if set(expected) != set(rows):
        raise ValueError("Qualification probe registry mismatch")
    errors, zero_errors = [], []
    for name, point in expected.items():
        row = rows[name]
        if not np.array_equal(point, row["theta"]):
            raise ValueError(f"Changed qualification point: {name}")
        production, reference = row["log_likelihood"], row["reference_log_likelihood"]
        if method in METHODS[:2]:
            error = production - reference
            recorded = row["gaussian_arithmetic_error_nat"]
        else:
            error = row["production_log_ratio"] - row["reference_log_ratio"]
            if (production != reference + row["production_log_ratio"]
                    or row["strict_log_likelihood"] != reference + row["reference_log_ratio"]):
                raise ValueError(f"Inconsistent likelihood total: {name}")
            recorded = row["fast_minus_strict_nat"]
            zero_errors.append(abs(row["zero_residual_error_nat"]))
        if not np.isfinite([production, reference, error, recorded]).all() or abs(error-recorded)>1e-7:
            raise ValueError(f"Inconsistent likelihood error: {name}")
        errors.append(recorded)
    limit = config["zero_residual_abs_nat_max"]
    if method in METHODS[:2]:
        maximum = max(map(abs, errors))
        return {"gaussian_arithmetic_max_abs_nat": maximum}, maximum <= limit
    pair, zero = float(np.ptp(errors)), max(zero_errors)
    passed = np.isfinite(zero_errors).all() and pair <= plan["acceptance"]["fast_parameter_pair_error_nat_max"] and zero <= limit
    return {"pair_error_nat": pair, "zero_residual_max_abs_nat": zero}, bool(passed)


def load_posterior(contract_path, folder, *, expected_sha256):
    """Evaluate the qualified code-uniform posterior in unconstrained coordinates."""
    raw = contract_path.read_bytes()
    if sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Qualification receipt SHA-256 mismatch")
    report = json.loads(raw)
    spec = report["contract"]
    row = spec["run"]
    config, plan, _, _ = registry()
    summary, passed = acceptance(report["probes"], row["method"], config, plan)
    if not passed or report["qualified"] is not True or any(report.get(k) != v for k, v in summary.items()):
        raise ValueError("Target did not pass numerical qualification or the summary changed")
    actual, ref, loglike, _, _ = bind(folder, row["id"], row["cell"], row["method"],
                                     spec["generation_sha256"], spec["weight_index"])
    if actual != spec:
        raise ValueError("Runtime target differs from the qualification receipt")
    low, high = ref.prior_bounds.T

    def posterior(z):
        z = np.asarray(z, dtype=float)
        if z.shape != (10,) or not np.isfinite(z).all():
            raise ValueError("Expected ten finite logits")
        theta = low + (high - low) * expit(z)
        if np.any(theta <= low) or np.any(theta >= high):
            return -np.inf
        # The normalized uniform code prior cancels the Jacobian's width term.
        return float(loglike(theta) - np.sum(np.logaddexp(0, z) + np.logaddexp(0, -z)))

    return posterior


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--bundles", type=Path, required=True)
    cli.add_argument("--id", required=True)
    cli.add_argument("--cell", choices=("G", "P"), required=True)
    cli.add_argument("--method", choices=METHODS, required=True)
    cli.add_argument("--weight-index", type=int, choices=(0, 1), default=0)
    cli.add_argument("--generation-sha", required=True)
    cli.add_argument("--output", type=Path, required=True)
    raise SystemExit(0 if qualify(cli.parse_args()) else 2)
