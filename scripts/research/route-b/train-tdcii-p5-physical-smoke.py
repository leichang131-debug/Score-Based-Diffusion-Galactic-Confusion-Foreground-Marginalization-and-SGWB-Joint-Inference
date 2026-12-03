#!/usr/bin/env python3
"""Train a short VP-affine pilot on the frozen independent TDC II fit cohort."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from sgwb_diffusion.data.route_b_dataset import sha256
from sgwb_diffusion.data.route_b_whitening import FixedWhitening
from sgwb_diffusion.data.tdcii_p5_cohort import read_tdcii_fit_manifest, load_tdcii_fit_member
from sgwb_diffusion.likelihoods.tdcii_route_b_reference import load_fresh_tdcii_route_b_reference
from sgwb_diffusion.models.conditional_affine import VPConditionalAffineResidual
from sgwb_diffusion.models.residual_training import TrainingState, export_inference, load_inference, make_dsm_update
from sgwb_diffusion.models.vp import VPSchedule
from sgwb_diffusion.physics.parameters import ParameterContract

CONFIG = ROOT / "configs/research/route-b/tdcii-p5-physical-training-smoke.json"
HANDOFF = ROOT / "results/research/route-b/p4-tdcii-b2-handoff/p5-interface.json"
AUDIT = ROOT / "results/research/route-b/p5-tdcii-cohort/verification.json"


def read(path):
    return json.loads(path.read_text())


def record(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def prepare_records(cohort, manifest_path, cfg, schedule, white, handoff):
    manifest = read_tdcii_fit_manifest(manifest_path, expected_sha256=cfg["fit_manifest_sha256"])
    context = handoff["observation"]
    paths = tuple(ROOT / context["paths"][name] for name in ("matrix", "engineering_fixture", "band_cache"))
    first = manifest["observations"][0]
    _, stable = load_fresh_tdcii_route_b_reference(
        *paths, cohort / first["archive"], first["id"], "P", **context["fingerprints"],
        expected_observation_sha256=first["sha256"], expected_role="train",
        expected_seed_namespace=manifest["seed_namespaces"]["train"])
    base = ParameterContract.load(ROOT / "configs/research/shared/parameters.json")
    params = replace(base, prior_bounds=tuple(map(tuple, stable.prior_bounds)))
    groups = {"train": [], "validation": []}
    for row in manifest["observations"]:
        split = row["split"]
        waves = {}
        for law in (("P",) if split == "train" else ("G", "P")):
            case = load_tdcii_fit_member(manifest_path, row["id"], law, split=split,
                                         expected_manifest_sha256=cfg["fit_manifest_sha256"])
            waves[law] = white.apply(case["data/packed_xyz"])
        theta = case["parameters_true"]
        groups[split].append((row["id"], waves, params.code_to_network(theta),
                              stable.prepare(theta, schedule, whitening=white).gaussian))
    if {split: len(rows) for split, rows in groups.items()} != {"train": 64, "validation": 16}:
        raise ValueError("Physical smoke needs the frozen 64/16 cohort")
    return groups


def example(row, law, time, epsilon, schedule):
    _, waves, q, ref = row
    x = schedule.perturb(waves[law], epsilon, time)
    score = ref.evaluate(x, time).score
    sigma = np.sqrt(schedule.coefficients(time).noise_variance)
    return x, time, q, score, sigma, epsilon


def time_from_uniform(u, config):
    fraction = config["early_probability"]
    edge = config["early_boundary"]
    return (0.0001 + u / fraction * (edge - 0.0001) if u < fraction
            else edge + (u-fraction)/(1-fraction)*(1-edge))


def train(train_rows, model, cfg, schedule, output, identity, *, batch_digest=None, checkpoint_callback=None):
    rng = np.random.Generator(np.random.PCG64(cfg["train_pcg64_seed"]))
    state = TrainingState.initialize(model, cfg["initialization_seed"])
    update = make_dsm_update(model, learning_rate=cfg["learning_rate"], ema_decay=cfg["ema_decay"],
                             objective=cfg["objective"])
    losses, windows = [], []
    for step in range(1, cfg["updates"] + 1):
        row = train_rows[rng.integers(len(train_rows))]
        t = time_from_uniform(rng.uniform(), cfg["vp_time_sampling"])
        sample = example(row, "P", t, rng.standard_normal(model.shape), schedule)
        batch = tuple(np.expand_dims(x, 0) for x in sample)
        if batch_digest is not None:
            batch_digest.update(row[0].encode("ascii"))
            for value in batch:
                batch_digest.update(value.tobytes())
        loss, w, ema, first, second = update(step, state.weights, state.ema, state.first_moment,
                                             state.second_moment, batch)
        loss = float(loss)
        if not np.isfinite(loss):
            raise ValueError(f"Physical smoke produced nonfinite loss at step {step}")
        state = replace(state, step=step, weights=w, ema=ema, first_moment=first, second_moment=second)
        if checkpoint_callback is not None:
            checkpoint_callback(state)
        losses.append(loss)
        if step % 100 == 0:
            windows.append({"step": step, "mean_loss": float(np.mean(losses[-100:]))})
            print("Physical pilot", step, windows[-1]["mean_loss"], flush=True)
    state.save(output / "checkpoint.npz", identity, model=model, data_rng=rng)
    export_inference(output / "ema.npz", model, state, identity)
    return windows


def compare_validation(validation, model, weights, cfg, schedule):
    @jax.jit
    def statistic(x, score, time, q):
        residual, trace = model.evaluate(weights, x, time, q)
        return jnp.mean(0.5*residual**2 + score*residual) + trace/model.dimension

    rng = np.random.Generator(np.random.PCG64(cfg["validation_pcg64_seed"]))
    rows = []
    times = cfg["validation_times"]
    for row in validation:
        law_stats = {law: [] for law in ("G", "P")}
        for t in times:
            vals = {law: [] for law in law_stats}
            for _ in range(cfg["validation_noise_draws_per_time"]):
                epsilon = rng.standard_normal(model.shape)
                for law in law_stats:
                    x, time, q, score, _, _ = example(row, law, t, epsilon, schedule)
                    vals[law].append(float(statistic(x, score, time, q)))
            for law in law_stats:
                law_stats[law].append(float(np.mean(vals[law])))
        if not all(np.isfinite(x).all() for x in law_stats.values()):
            raise ValueError("Physical validation yielded nonfinite residual objective")
        rows.append({"id": row[0], **law_stats})
    averages = {law: np.array([row[law] for row in rows]).mean(axis=1) for law in ("G", "P")}
    aggregation = {law: {"mean_delta_from_A_matched": float(value.mean()),
                         "mcse_across_realizations": float(value.std(ddof=1)/np.sqrt(len(value)))}
                   for law, value in averages.items()}
    return {"times": times, "realizations": rows, "summary": aggregation}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    cfg, handoff, accepted = read(CONFIG), read(HANDOFF), read(AUDIT)
    schedule = VPSchedule(**handoff["vp_schedule"])
    manifest_path = args.cohort / "fit-manifest.json"
    white_path = args.cohort / "whitening-frequency.npz"
    if (sha256(white_path) != cfg["whitening_file_sha256"]
            or accepted["fit_manifest_sha256"] != cfg["fit_manifest_sha256"]):
        raise ValueError("Physical smoke inputs do not match the frozen P5.4 manifest")
    white = FixedWhitening.load(white_path)
    if white.fingerprint != accepted["whitening"]["coordinate_fingerprint"]:
        raise ValueError("Physical pilot whitening does not match the coordinate fingerprint")
    identity = {"case": "P5.5 physical smoke", "whitening_sha256": white.fingerprint,
                "config_sha256": sha256(CONFIG), "fit_manifest_sha256": cfg["fit_manifest_sha256"]}
    groups = prepare_records(args.cohort, manifest_path, cfg, schedule, white, handoff)
    model = VPConditionalAffineResidual(white.shape, 32, schedule.beta_start, schedule.beta_end)
    args.run_dir.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    loss = train(groups["train"], model, cfg, schedule, args.run_dir, identity)
    elapsed = perf_counter()-start
    rebuilt, weights = load_inference(args.run_dir / "ema.npz", identity, whitening=white)
    report = compare_validation(groups["validation"], rebuilt, weights, cfg, schedule)
    record(args.run_dir / "verification.json", {"scope": cfg["scope"], "model_identity": identity,
           "parameter_count": model.size, "updates": cfg["updates"], "seconds": elapsed,
           "training_member_count": len(groups["train"]), "training_loss": loss, "validation": report,
           "ema_sha256": sha256(args.run_dir / "ema.npz"), "program_sha256": sha256(Path(__file__)),
           "locked_case_accessed": False})
    print("Physical pilot done", report["summary"], flush=True)


if __name__ == "__main__":
    main()
