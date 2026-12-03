#!/usr/bin/env python3
"""Run a paired physical P5.5 ablation of the extra nonlinear branch."""

import argparse
from hashlib import sha256 as batch_hash
from pathlib import Path
import runpy
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import t as student_t

PHYSICAL = runpy.run_path(str(Path(__file__).with_name("train-tdcii-p5-physical-smoke.py")))
ROOT = PHYSICAL["ROOT"]
from sgwb_diffusion.data.route_b_whitening import FixedWhitening
from sgwb_diffusion.models.conditional_affine import VPConditionalAffineResidual, VPNonlinearAffineResidual
from sgwb_diffusion.models.residual_training import TrainingState, load_inference
from sgwb_diffusion.models.vp import VPSchedule

CONFIG = ROOT / "configs/research/route-b/tdcii-p5-physical-nonlinear-ablation.json"
BASE = ROOT / "results/research/route-b/p5-tdcii-learning"
read, record, digest = (PHYSICAL[key] for key in ("read", "record", "sha256"))


def interval(values):
    size = len(values)
    mean = float(np.mean(values))
    mcse = float(np.std(values, ddof=1) / np.sqrt(size))
    margin = float(student_t.ppf(0.975, size-1)) * mcse
    return {"mean": mean, "mcse": mcse, "interval_95": [mean-margin, mean+margin], "independent_pairs": size}


def trace_control():
    small = VPNonlinearAffineResidual((1, 2, 6), rank=8)
    key = jax.random.PRNGKey(48)
    weights = 0.04 * jax.random.normal(key, (small.size,), dtype=jnp.float64)
    flat = jnp.linspace(-0.7, 0.9, small.dimension)
    q = jnp.linspace(-0.5, 0.5, 10)
    errors = []
    for t in (0., 1e-12, 0.05, 0.35, 1.):
        def field(x):
            return small.evaluate(weights, x.reshape(small.shape), t, q)[0].ravel()

        trace = small.evaluate(weights, flat.reshape(small.shape), t, q)[1]
        errors.append(abs(float(jnp.trace(jax.jacfwd(field)(flat)) - trace)))
    if max(errors) > 1e-11:
        raise ValueError("Hybrid analytic trace failed the P5 autodiff tolerance")
    return max(errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    ablation = read(CONFIG)
    cfg_path = PHYSICAL["CONFIG"]
    baseline_path = BASE / "physical-smoke.json"
    if (digest(cfg_path) != ablation["base_pilot_config_sha256"]
            or digest(baseline_path) != ablation["base_pilot_report_sha256"]):
        raise ValueError("Original physical protocol fingerprint mismatch")
    cfg, baseline = read(cfg_path), read(baseline_path)
    config_hash = digest(CONFIG)
    handoff = read(PHYSICAL["HANDOFF"])
    schedule = VPSchedule(**handoff["vp_schedule"])
    white_path = args.cohort / "whitening-frequency.npz"
    if digest(white_path) != cfg["whitening_file_sha256"]:
        raise ValueError("Frozen whitening file mismatch")
    white = FixedWhitening.load(white_path)
    if white.fingerprint != baseline["model_identity"]["whitening_sha256"]:
        raise ValueError("Frozen whitening coordinate mismatch")
    groups = PHYSICAL["prepare_records"](args.cohort, args.cohort / "fit-manifest.json", cfg,
                                         schedule, white, handoff)
    if cfg["batch_size"] != 1 or cfg["training_member"] != "P":
        raise ValueError("Ablation expects the original batch-1 P-only pilot")
    affine = VPConditionalAffineResidual(white.shape, ablation["nonlinear_branch"]["width"],
                                          schedule.beta_start, schedule.beta_end)
    hybrid = VPNonlinearAffineResidual(white.shape, affine.hidden, schedule.beta_start, schedule.beta_end,
                                       ablation["nonlinear_branch"]["rank"])
    init_seed = cfg["initialization_seed"]
    a0 = TrainingState.initialize(affine, init_seed)
    h0 = TrainingState.initialize(hybrid, init_seed)
    np.testing.assert_array_equal(a0.weights, h0.weights[:affine.size])
    shape = white.shape
    s, d = hybrid.evaluate(h0.weights, jnp.ones(shape), 0.01, jnp.zeros(10))
    np.testing.assert_array_equal(s, np.zeros(shape))
    np.testing.assert_array_equal(d, 0)

    args.run_dir.mkdir(parents=True, exist_ok=False)
    runs, values = {}, {}
    for variant, model in (("B-affine-VP", affine), ("B-affine-VP+nonlinear", hybrid)):
        path = args.run_dir / variant
        path.mkdir()
        identity = {**baseline["model_identity"], "ablation_sha256": config_hash, "variant": variant}
        signature = batch_hash()
        start = perf_counter()
        losses = PHYSICAL["train"](groups["train"], model, cfg, schedule, path, identity, batch_digest=signature)
        elapsed = perf_counter() - start
        loaded, weights = load_inference(path / "ema.npz", identity, whitening=white)
        if loaded != model:
            raise ValueError("Loaded ablation model differs from its training structure")
        rng = np.random.Generator(np.random.PCG64(0))
        state = TrainingState.load(path / "checkpoint.npz", identity, model=model, data_rng=rng)
        np.testing.assert_array_equal(state.ema, weights)
        values[variant] = PHYSICAL["compare_validation"](groups["validation"], loaded, weights, cfg, schedule)
        runs[variant] = {"identity": identity, "weights": model.size, "batch_stream_sha256": signature.hexdigest(),
                         "updates": state.step, "training_loss": losses, "elapsed_seconds": elapsed,
                         "ema_sha256": digest(path / "ema.npz")}
    if len({run["batch_stream_sha256"] for run in runs.values()}) != 1:
        raise ValueError("Models saw different physical training batches")
    if (values["B-affine-VP"] != baseline["validation"]
            or runs["B-affine-VP"]["training_loss"] != baseline["training_loss"]):
        raise ValueError("Controlled affine replay differs from P5.5")
    a = values["B-affine-VP"]["realizations"]
    b = values["B-affine-VP+nonlinear"]["realizations"]
    deltas = [{"id": one["id"], **{k: float(np.mean(two[k])-np.mean(one[k])) for k in ("G","P")}}
              for one, two in zip(a, b, strict=True) if one["id"] == two["id"]]
    if len(deltas) != 16:
        raise ValueError("Paired validation IDs differ")
    contrasts = {k: interval([row[k] for row in deltas]) for k in ("G","P")}
    contrasts["P_minus_G"] = interval([row["P"]-row["G"] for row in deltas])
    decision = ("retain_B_affine_VP" if contrasts["P"]["interval_95"][1] >= 0
                else "verify_hybrid_on_known_answers_before_changing_selected_model")
    record(args.run_dir / "verification.json", {
        "phase": ablation["phase"], "decision": decision, "configuration_sha256": config_hash,
        "base_config_sha256": digest(cfg_path), "base_report_sha256": digest(baseline_path),
        "code_sha256": digest(Path(__file__)), "locked_test_opened": False,
        "train_P_realizations": len(groups["train"]), "validation_pairs": len(groups["validation"]),
        "trace_max_error_vs_autodiff": trace_control(), "affine_replay_exact_numeric_result": True, "runs": runs,
        "validation_vs_A_matched": values, "hybrid_minus_affine_by_pair": deltas,
        "hybrid_minus_affine_contrasts": contrasts,
    })
    print("P5.5 physical ablation:", decision, contrasts, flush=True)


if __name__ == "__main__":
    main()
