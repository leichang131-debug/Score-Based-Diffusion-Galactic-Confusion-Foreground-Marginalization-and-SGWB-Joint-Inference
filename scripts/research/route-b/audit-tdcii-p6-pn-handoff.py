#!/usr/bin/env python3
"""Validate the frozen P6.4 handoff on joint SGWB and prior-edge points."""

import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import jax
import numpy as np

from sgwb_diffusion.data.route_b_whitening import FixedWhitening
from sgwb_diffusion.data.tdcii_p6_contract import save_fft_bundle
from sgwb_diffusion.data.tdcii_windows import tdcii_window
from sgwb_diffusion.likelihoods.probability_flow import FlowSettings
from sgwb_diffusion.likelihoods.tdcii_pn_reference import PNConditionalReference, PNLikelihood
from sgwb_diffusion.models.residual_score import zero_residual
from sgwb_diffusion.models.residual_training import load_inference
from sgwb_diffusion.models.vp import VPSchedule
from sgwb_diffusion.physics.parameters import ParameterContract
from sgwb_diffusion.physics.tdcii_pn import gaussian_logpdf_blocks

HERE = Path(__file__).resolve().parent
RUNNER = runpy.run_path(str(HERE / "run-tdcii-p6-pn-training.py"))
ROOT, PN, digest = (RUNNER[k] for k in ("ROOT", "PN", "digest"))
EVIDENCE = ROOT / "results/research/route-b/p6-tdcii-pn-training"
PROTOCOL = ROOT / "configs/research/route-b/tdcii-p6-pn-followup.json"


def points(theta, params, bounds, cfg):
    widths = np.diff(bounds, axis=1)[:, 0]
    axes = [params.names.index(name) for name in cfg["joint_axes"]]
    result = {}
    for i, j in product(cfg["relative_prior_steps"], repeat=2):
        value = theta.copy()
        value[axes] += np.array([i, j]) * widths[axes]
        result[f"joint/{i:+.2f}/{j:+.2f}"] = np.clip(value, *bounds.T)
    if len({tuple(t) for t in result.values()}) != 9:
        raise ValueError("The registered joint grid collapsed at the prior boundary")
    return result | {
        "noise_zero": np.r_[bounds[:2, 0], theta[2:]],
        "lower_corner": bounds[:, 0],
        "upper_corner": bounds[:, 1],
        "mixed_corner": bounds[np.arange(10), np.arange(10) % 2],
    }


def reject(call, message):
    try:
        call()
    except ValueError as error:
        if message in str(error):
            return True
        raise
    raise ValueError("Invalid PN observation or candidate was accepted")


def check_law(law, cfg, plan, frequency, observed, row_id, values, reference, params,
              schedule, acceptance, training):
    from sgwb_diffusion.data.route_b_features import pack_xyz

    fast = FlowSettings(**plan["solver"]["candidate_fast"])
    tight = FlowSettings(**plan["solver"]["strict_comparison"])
    white_path = EVIDENCE / law / "whitening.npz"
    if digest(white_path) != training["whitening"][law]["archive_sha256"]:
        raise ValueError("Changed PN whitening")
    white = FixedWhitening.load(white_path)
    checks = {}
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "observation.npz"
        run = {"id": row_id, "cell": f"PN-{law}", "role": "validation_replay"}
        save_fft_bundle(path, observed, frequency, run)

        def bind(obs_path, run_id, selected_law):
            return PNLikelihood.from_fft_bundle(obs_path, digest(obs_path), run_id, frequency,
                    law=selected_law, reference=reference, whitening=white,
                    parameters=params, schedule=schedule)

        target = bind(path, run, law)
        other = "random" if law == "fixed" else "fixed"
        contaminated = Path(tmp) / "truth.npz"
        with np.load(path, allow_pickle=False) as bundle:
            np.savez(contaminated, **dict(bundle), parameters_true=values["noise_zero"])
        checks["wrong_law_rejected"] = reject(lambda: bind(path, run, other), "laws disagree")
        checks["truth_bundle_rejected"] = reject(lambda: bind(contaminated, run, law), "registered fields")
        checks["wrong_run_rejected"] = reject(lambda: bind(path, run | {"id": "other"}, law), "does not belong")
        packed = np.moveaxis(pack_xyz(observed), 0, -1)
        gaussian = {}
        for name, theta in values.items():
            direct = gaussian_logpdf_blocks(packed, reference.covariance(theta, law))
            path_value = target.evaluate_stable(theta, lambda _: zero_residual, tight)
            gaussian[name] = {"direct_logpdf": direct, "flow_logpdf": path_value.log_b,
                              "absolute_error_nat": abs(direct-path_value.log_b)}
            if name in ("noise_zero", "lower_corner"):
                legacy = target.evaluate(theta, lambda _: zero_residual, tight)
                gaussian[name]["original_ode_absolute_error_nat"] = abs(direct-legacy.log_b)
        if max(v["absolute_error_nat"] for v in gaussian.values()) > cfg["zero_residual_direct_nat_max"]:
            raise ValueError(f"Zero-residual density disagrees with the normalized Gaussian: {gaussian}")
        results = {}
        outside = values["lower_corner"].copy()
        outside[0] -= 1.
        def no_bind(_):
            raise AssertionError("Out-of-prior query reached the residual")
        checks["outside_prior_skips_flow"] = bool(np.isneginf(target.log_posterior(outside, no_bind, fast)))
        if not checks["outside_prior_skips_flow"]:
            raise ValueError("Invalid prior rejection")
        for entry in acceptance["selected_exports"]:
            if entry["law"] != law:
                continue
            path = EVIDENCE / entry["export"]
            if digest(path) != entry["sha256"]:
                raise ValueError("Changed PN EMA")
            model, weights = load_inference(path, entry["identity"], whitening=white)
            evaluator = jax.jit(model.evaluate)
            def residual(q):
                return model.bind(weights, q, evaluator=evaluator)
            scores = {}
            for name, theta in values.items():
                a = target.evaluate_stable(theta, residual, fast)
                b = target.evaluate_stable(theta, residual, tight)
                scores[name] = {"theta": theta.tolist(), "fast_log_b": a.log_b,
                                "strict_log_b": b.log_b, "fast_nfe": a.nfe}
            gap = float(np.ptp([v["fast_log_b"]-v["strict_log_b"] for v in scores.values()]))
            center = "joint/+0.00/+0.00"
            original = target.evaluate(values[center], residual, tight).log_b
            original_error = abs(original-scores[center]["strict_log_b"])
            if original_error > cfg["zero_residual_direct_nat_max"]:
                raise ValueError("PN interaction path differs at the validation condition")
            posterior = target.log_posterior(values[center], residual, fast)
            error = abs(posterior - scores[center]["fast_log_b"] +
                        np.log(np.diff(reference.bounds, axis=1)).sum())
            if gap > cfg["fast_strict_pair_nat_max"] or error > cfg["posterior_replay_nat_max"]:
                raise ValueError("Frozen candidate numerical handoff failed")
            results[entry["architecture"]] = {"max_parameter_pair_error_nat": gap,
                "posterior_prior_replay_error_nat": error, "original_vs_stable_at_injection_nat": original_error, "points": scores,
                "joint_maximum": max((k for k in scores if k.startswith("joint/")),
                                        key=lambda k: scores[k]["strict_log_b"])}
    return {"validation_id": row_id, "interface": checks, "zero_residual": gaussian, "models": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    cfg = json.loads(PROTOCOL.read_bytes())
    training_cfg = RUNNER["checked_config"]()
    plan, frequency, _ = PN["read_contract"](ROOT, PN["PLAN"])
    generation = json.loads((EVIDENCE/"generation.json").read_bytes())
    acceptance = json.loads((EVIDENCE/"acceptance.json").read_bytes())
    training = json.loads((EVIDENCE/"training.json").read_bytes())
    if (acceptance["training_sha256"] != digest(EVIDENCE/"training.json")
            or training["generation_sha256"] != digest(EVIDENCE/"generation.json")):
        raise ValueError("Changed qualification ancestry")
    bounds = np.array(plan["prior"]["bounds_code"])
    params = replace(ParameterContract.load(ROOT/plan["sources"]["parameters"]["path"]),
                     prior_bounds=tuple(map(tuple, bounds)))
    schedule = VPSchedule(**json.loads(
        (ROOT/"results/research/route-b/p4-tdcii-b2-handoff/p5-interface.json").read_bytes())["vp_schedule"])
    layout = tdcii_window(json.loads((ROOT/plan["sources"]["windows"]["path"]).read_bytes()),
                         plan["observation"]["preset"], 3e9, 299792458.)
    inputs = RUNNER["checked_arrays"](EVIDENCE, generation, "reference-inputs.npz", None)
    with np.load(PN["verify_file"](ROOT, training_cfg["p6_3_anchor"]), allow_pickle=False) as anchor:
        ref = PNConditionalReference(layout, inputs,
            {law: anchor[f"unit_oms_{law}"] for law in training_cfg["fit_laws"]}, bounds)
    index = cfg["validation_index"]
    theta = RUNNER["condition_only"](args.cohort, generation, "validation", bounds)[index]
    grid = points(theta, params, bounds, cfg)
    results = {}
    for law in training_cfg["fit_laws"]:
        obs = RUNNER["observation_only"](args.cohort, generation, "validation", law, frequency)[index]
        results[law] = check_law(law, cfg, plan, frequency, obs, generation["validation_ids"][index],
                                  grid, ref, params, schedule, acceptance, training)
        print(f"{law}: joint scan and handoff checks passed", flush=True)
    RUNNER["dump"](args.report, {"status":"passed", "protocol_sha256":digest(PROTOCOL),
                     "scope":cfg["scope"], "weights_refit":False,"p5_locked_read":False,
                     "results":results})


if __name__ == "__main__":
    main()
