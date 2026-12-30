#!/usr/bin/env python3
"""Run the frozen round-three five-arm synthetic fixed-axis D2 ablation."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import product
import json
import math
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

import numpy as np
import torch

from sgwb_diffusion.models.vp import VPSchedule
from tdcii_v194_d2_r2_common import adam_bounds
from tdcii_v194_d2_r3_common import (
    digest, effective_weights, load_protocol, raw_weights, rng_for, stream_key,
    validate_advance, validate_selection, write_json,
)


ROOT = Path("scripts/research/route-b")
OLD_RUNNER = ROOT / "verify-tdcii-v194-d2-r2-weak.py"
OLD_TRAINER = ROOT / "train-tdcii-v193-step064-grouped.py"
OLD_PROTOCOL = Path("configs/research/route-b/v193-step064/protocol.json")
RANK = 128
D = 2 * RANK
FLOOR = 1e-12
FAMILIES = ("exact_zero", "sparse_weak", "mixed_weak", "strong")
ARMS = ("baseline", "uniform", "legacy_relative", "stratified_symmetric", "stratified_one_sided")
BLOCKS = ("weak", "strong", "other")


@dataclass(frozen=True)
class Panel:
    axes: torch.Tensor
    gram: torch.Tensor
    features: torch.Tensor
    truth: torch.Tensor
    observations: torch.Tensor
    trace: torch.Tensor
    mass: np.ndarray
    schedule: tuple
    fit_q: dict
    masks: dict
    main_probes: np.ndarray
    weak_probes: np.ndarray
    readout: slice
    init_seed: int
    fingerprint: str
    same_h_relative_span: float
    allocation_frobenius_span: float


def check(condition, message):
    if not condition:
        raise ValueError(message)


def f64(value):
    return torch.as_tensor(value, dtype=torch.float64)


def cells(family, settings):
    angles = settings["overlap_angles"]
    weak = settings["weak_H"] if family in ("sparse_weak", "mixed_weak") else (0.,)
    strong = settings["strong_H"] if family in ("mixed_weak", "strong") else (0.,)
    return product(angles, weak, strong)


def normalized_axes(panel_axes, anchors, n, rng, allowed_coordinates=None):
    sampled = rng.choice(anchors, size=n, replace=True)
    noise = rng.standard_normal((n, D))
    if allowed_coordinates is not None:
        noise[:, ~allowed_coordinates] = 0.0
    noise /= np.linalg.norm(noise, axis=1, keepdims=True)
    probes = .75 * panel_axes[sampled] + .65 * noise
    return probes / np.linalg.norm(probes, axis=1, keepdims=True)


def make_panel(protocol, old, round2, cell, rng):
    settings = protocol["training"]
    adam = protocol["adam"]
    d2 = protocol["d2"]
    n_fit = settings["fit_centers_per_episode"]
    n_score = settings["test_centers_per_episode"]
    num_draws = settings["draws_per_fit_center"]
    angle, weak_h, strong_h = cell
    axes = round2["frame"](angle)
    flat = axes.reshape(D, D)
    gram = (flat @ flat.T)**4
    features = rng.uniform(-1., 1., (n_fit+n_score, 10))
    n_weak = settings["weak_pairs"]
    pairs = rng.choice(RANK, size=n_weak + settings["strong_pairs"], replace=False)
    weak_pairs, strong_pairs = pairs[:n_weak], pairs[n_weak:]
    active_weak = weak_pairs + RANK*rng.integers(0, 2, len(weak_pairs))
    both_weak = np.r_[weak_pairs, RANK+weak_pairs]
    both_strong = np.r_[strong_pairs, RANK+strong_pairs]
    masks = {name: np.zeros(D, dtype=bool) for name in BLOCKS}
    masks["weak"][both_weak] = True
    if strong_h:
        masks["strong"][both_strong] = True
    masks["other"] = ~(masks["weak"] | masks["strong"])
    check(np.all(np.sum(np.stack(list(masks.values())), axis=0) == 1), "Axis masks must partition the full rank")

    mass = np.zeros((len(features), D))
    if weak_h:
        mass[:, active_weak] = round2["stable_allocations"](features, active_weak, weak_h, rng)
    if strong_h:
        mass[:, both_strong] = round2["stable_allocations"](features, both_strong, strong_h, rng)
    trace = mass.sum(axis=1)
    labels = mass @ gram.T
    pi = np.asarray([.45, .55])
    cap = np.nextafter(d2["delta_cap"], 0.0)
    check(np.all((mass >= 0.) & (mass < np.repeat(2*d2["lambda"]*pi*cap**4, RANK))),
          "Synthetic fourth tensor lies outside the registered physical envelope")
    same_h = float(np.ptp(trace)/max(trace.max(), 1e-300))
    diffs = np.diff(mass, axis=0)
    spread = math.sqrt(float(np.max((diffs @ gram * diffs).sum(axis=1))))
    check(same_h <= 1e-14 and (weak_h+strong_h == 0 or spread > 0.),
          "Same-double-trace allocation witness differs")

    main = normalized_axes(flat, np.r_[active_weak, both_strong], settings["probe_count"], rng)
    weak = normalized_axes(flat, both_weak, settings["weak_probe_count"], rng, masks["weak"])
    main_kernel, weak_kernel = (main @ flat.T)**4, (weak @ flat.T)**4
    check(np.max(abs(weak_kernel[:, ~masks["weak"]])) == 0.,
          "Weak probes unexpectedly read outside the declared weak subspace")
    observations = np.concatenate([round2["exact_draws"](axes, row, pi, d2["lambda"], num_draws, rng)
                                   for row in mass[:n_fit]])
    batch = rng.integers(len(observations), size=(adam["updates"], adam["batch_size"]))
    centers = batch // num_draws
    vp_rules = old["training"]["vp"]
    vp = VPSchedule(vp_rules["beta_start"], vp_rules["beta_end"])
    times = rng.uniform(vp_rules["t_min"], 1., batch.shape)
    coeff = [vp.coefficients(float(t)) for t in times.ravel()]
    alpha = np.asarray([k.alpha for k in coeff]).reshape(batch.shape)
    sigma = np.sqrt(np.asarray([k.noise_variance for k in coeff])).reshape(batch.shape)
    noise = rng.standard_normal((*batch.shape, D))
    init_seed = int(rng.integers(1, 2**31))
    q = {name:f64(value) for name,value in raw_weights(labels[:n_fit], masks, None, settings).items()}
    key = round2["fingerprint"](
        axes, features, labels, mass, trace, main, weak, observations, batch, centers, times,
        alpha, sigma, noise, np.asarray([init_seed]), *masks.values(), *[v.numpy() for v in q.values()],
    )
    return Panel(
        f64(axes), f64(gram), f64(features), f64(labels.reshape(-1, 2, RANK)), f64(observations),
        f64(trace), mass, (torch.as_tensor(batch), torch.as_tensor(centers), f64(alpha), f64(sigma), f64(noise)),
        q, masks, main_kernel, weak_kernel, slice(n_fit,n_fit+n_score), init_seed, key, same_h, spread,
    )


def model_masses(engine, model, panel, coords, d2):
    delta, log_pi = engine["evaluate_distribution"](
        model(panel.features[coords]), (2, RANK), np.nextafter(d2["delta_cap"], 0.),
    )
    masses = (2*d2["lambda"]*torch.exp(log_pi)[..., None]*delta**4).flatten(1)
    return masses, delta, log_pi


def losses(engine, model, panel, protocol, step, arm, scale):
    batch, centers, alpha, sigma, noise = (row[step] for row in panel.schedule)
    d2 = protocol["d2"]
    original = engine["grouped_losses"](
        model, panel.features, panel.observations[batch], centers, panel.truth, panel.trace, panel.gram,
        panel.axes, np.nextafter(d2["delta_cap"], 0.), d2["lambda"], alpha, sigma, noise, D,
    )
    mass, _, log_pi = model_masses(engine, model, panel, centers, d2)
    residual = mass @ panel.gram - panel.truth[centers].flatten(1)
    if arm == "baseline":
        return original, (), mass.detach(), log_pi.detach()
    q = panel.fit_q[arm][centers] * scale
    by_block = []
    for k, mask in panel.masks.items():
        component = residual[:, mask]
        if arm == "stratified_one_sided" and k == "weak":
            component = component.clamp(min=0.)
        by_block.append((q[:, mask]*component.square()).sum(dim=1).mean())
    return original, tuple(by_block), mass.detach(), log_pi.detach()


def vector(gradients):
    return torch.cat([g.detach().flatten() for g in gradients])


def grad(value, params):
    return vector(torch.autograd.grad(value, params, retain_graph=True))


def norm(v):
    return float(torch.linalg.vector_norm(v))


def initialize(engine, panel, protocol, original, round2):
    # Reuse the original fit-derived bias and Adam settings without altering
    # the round-three gate or passing readout labels to any optimizer step.
    shim = {"d2": protocol["d2"], "weak": {"fit_centers_per_episode": protocol["training"]["fit_centers_per_episode"]}}
    return round2["initialize"](engine, protocol["adam"], original, panel, shim)


def match_budgets(engine, panel, protocol, old, round2, arms):
    model, _, _ = initialize(engine, panel, protocol, old, round2)
    params = tuple(model.parameters())
    _, ref, _, _ = losses(engine, model, panel, protocol, 0, "legacy_relative", 1.)
    target = norm(grad(sum(ref), params))
    calibration = {}
    training = protocol["training"]
    labels = panel.truth[:training["fit_centers_per_episode"]].reshape(-1,D).numpy()
    centers = np.maximum(np.square(labels).sum(1),FLOOR)
    max_cap = training["effective_weight_cap"]
    for arm in arms:
        if arm == "baseline":
            calibration[arm] = {"scale": 0., "reference_gradient_norm": target, "initial_gradient_norm": 0.,
                                "raw_gradient_norm": 0., "cap_limited": False, "fit_scale_q_max": 0.}
            continue
        _, parts, _, _ = losses(engine, model, panel, protocol, 0, arm, 1.)
        raw = norm(grad(sum(parts), params))
        q = panel.fit_q[arm].numpy()
        requested = 1. if arm == "legacy_relative" else target/raw if raw > 0 else 0.
        effective, gain, ceiling = effective_weights(q, labels, requested, training)
        if arm == "legacy_relative":
            check(gain == 1., "Frozen legacy comparator exceeds the new effective coefficient cap")
        upper = float(np.max(centers[:,None]*effective))
        check(math.isfinite(gain) and gain >= 0. and upper <= max_cap + 8*np.finfo(float).eps,
              "Fitted gradient scale violates the predetermined absolute budget")
        calibration[arm] = {"scale": gain, "requested_scale": requested, "maximum_scale": ceiling,
                            "reference_gradient_norm": target, "initial_gradient_norm": gain*raw,
                            "raw_gradient_norm": raw, "cap_limited": gain < requested,
                            "zero_raw_gradient_could_not_match": raw == 0. and target > 0.,
                            "fit_scale_q_max": upper}
    return calibration


def safe_ratio(values, targets):
    return (values/np.maximum(targets,FLOOR)).tolist()


def readout(engine, ema, panel, protocol):
    model = engine["Head"]({key: value.detach().numpy() for key,value in ema.items()})
    with torch.no_grad():
        masses, delta, log_pi = model_masses(engine, model, panel, panel.readout, protocol["d2"])
        check(bool(torch.isfinite(delta).all()) and bool((delta > 0.).all()) and
              bool((delta < protocol["d2"]["delta_cap"]).all()), "Invalid fitted displacement")
        check(float((log_pi.exp().sum(1)-1).abs().max()) <= 1e-10, "Fitted mixture lost normalization")
        mass = masses.numpy()
    truth = panel.mass[panel.readout]
    err_m = mass-truth
    gram = panel.gram.numpy()
    residual, b = err_m @ gram.T, truth @ gram.T
    is_weak = panel.masks["weak"]
    denominator = (b[:,is_weak]**2).sum(1)
    r = residual[:,is_weak]
    model_error = np.maximum((err_m @ gram * err_m).sum(1),0.)
    model_truth = np.maximum((truth @ gram * truth).sum(1),0.)
    pr_err, pr_ref = err_m @ panel.main_probes.T, truth @ panel.main_probes.T
    wk_err, wk_ref = err_m @ panel.weak_probes.T, truth @ panel.weak_probes.T
    return {
        "excess": safe_ratio(np.square(np.maximum(r,0.)).sum(1),denominator),
        "undershoot": safe_ratio(np.square(np.minimum(r,0.)).sum(1),denominator),
        "tensor": safe_ratio(model_error,model_truth),
        "probe": safe_ratio((pr_err**2).sum(1),(pr_ref**2).sum(1)),
        "weak_probe": safe_ratio((wk_err**2).sum(1),(wk_ref**2).sum(1)),
        "zero_tensor": np.sqrt(model_error).tolist(),
        "zero_trace": np.abs(err_m.sum(1)).tolist(),
        "zero_probe": np.abs(pr_err).max(1).tolist(),
        "strong_null_probe": np.abs(wk_err).max(1).tolist(),
        "mass_sum_by_block": {key: mass[:,mask].sum(1).tolist() for key,mask in panel.masks.items()},
        "signed_residual_by_block": {
            key: (np.mean(residual[:,mask],axis=1) if mask.any() else np.zeros(len(residual))).tolist()
            for key,mask in panel.masks.items()
        },
        "raw_weak_axis_max_excess": np.maximum(r,0.).max(1).tolist(),
        "raw_weak_axis_max_undershoot": np.maximum(-r,0.).max(1).tolist(),
    }


def train_arm(engine, panel, protocol, old, round2, arm, calibration, *, binding=None,
              checkpoint=None, restore=False):
    cfg = protocol["adam"]
    weights = f64(protocol["training"]["train_weights"])
    model, optimizer, ema = initialize(engine, panel, protocol, old, round2)
    params = tuple(model.parameters())
    bounds = adam_bounds(cfg)
    diag = []
    violations = {"gradient_absolute": 0, "coherent_ratio": 0, "adam_bound": 0, "nonfinite": 0}
    if restore:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        check(state["binding"] == binding and state["cursor"] == cfg["interrupt_after"] and
              len(state["diagnostics"]) == state["cursor"], "Mismatched round-three Adam checkpoint")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        check(state["ema"].keys() == ema.keys(), "Mismatched EMA checkpoint")
        for name,value in ema.items():
            value.copy_(state["ema"][name])
        diag = state["diagnostics"]
        violations = state["violations"]
    for t in range(len(diag), cfg["updates"]):
        optimizer.zero_grad(set_to_none=True)
        terms, parts, mass_before, group_before = losses(engine, model, panel, protocol, t, arm, calibration["scale"])
        base = weights @ terms
        add = sum(parts) if parts else 0.
        loss = base + add
        if parts:
            grad_base = [grad(a*original, params) for a,original in zip(weights,terms,strict=True) if a != 0]
            coherent = sum(norm(g) for g in grad_base)
            split = [grad(part,params) for part in parts]
            added_vec = sum(split)
            added = norm(added_vec)
            ratio = added/coherent if coherent else (0. if added==0. else math.inf)
            alignment = (float(torch.dot(added_vec, sum(grad_base)))/(added*norm(sum(grad_base)))
                         if added > 0 and norm(sum(grad_base)) > 0 else None)
            block_gradient_norms = [norm(g) for g in split]
        else:
            ratio, alignment, block_gradient_norms = 0., None, [0.]*len(BLOCKS)
        loss.backward()
        combined = norm(vector(tuple(p.grad for p in params)))
        if not (torch.isfinite(loss) and math.isfinite(combined) and math.isfinite(ratio)):
            raise ValueError("Nonfinite Adam inputs in registered synthetic arm")
        violations["gradient_absolute"] += combined > cfg["gradient_abs_norm_max"]
        violations["coherent_ratio"] += ratio > cfg["coherent_ratio_max"]
        before = [p.detach().clone() for p in params]
        optimizer.step()
        step_max, excess = .0, -math.inf
        with torch.no_grad():
            for (key,p), first in zip(model.named_parameters(),before,strict=True):
                moments = optimizer.state[p]
                check(bool(torch.isfinite(p).all() and torch.isfinite(moments["exp_avg"]).all()
                           and torch.isfinite(moments["exp_avg_sq"]).all()),
                      "Nonfinite Adam state in registered synthetic arm")
                actual = int(optimizer.state[p]["step"].item())
                check(actual == t+1, "Actual Adam update counter differs on trained parameter")
                step = (p-first).abs()
                rounding = cfg["roundoff_multiplier"]*2.**-53*torch.maximum(
                    torch.ones_like(p),torch.maximum(p.abs(),first.abs()))
                step_max = max(step_max,float(step.max()))
                excess = max(excess,float((step-bounds[actual]-rounding).max()))
                ema[key].lerp_(p,1.-cfg["ema_decay"])
            centers = panel.schedule[1][t]
            mass_after, _, group_after = model_masses(engine,model,panel,centers,protocol["d2"])
            mass_change = mass_after-mass_before
            group_change = group_after.exp()-group_before.exp()
        violations["adam_bound"] += excess > 0.
        diag.append({
            "update": t+1, "added_gradient_fraction": ratio, "gradient_norm": combined,
            "added_vs_baseline_cosine": alignment, "axis_gradient_norm_by_block": block_gradient_norms,
            "max_abs_adam_step": step_max, "max_adam_bound_overrun": excess,
            "actual_mass_step_norm_by_block": [norm(mass_change[:,mark]) for mark in panel.masks.values()],
            "actual_group_probability_step_norm": norm(group_change),
        })
        if checkpoint is not None and not restore and t+1 == cfg["interrupt_after"]:
            torch.save({"cursor":t+1,"binding":binding,"model":model.state_dict(),
                        "optimizer":optimizer.state_dict(),"ema":ema,"diagnostics":diag,"violations":violations},
                       checkpoint)
    endpoint = readout(engine,ema,panel,protocol)
    metrics = {k: float(np.mean(endpoint[k])) for k in ("excess","undershoot","tensor","probe","weak_probe")}
    metrics.update({k: max(endpoint[k]) for k in ("zero_tensor","zero_trace","zero_probe","strong_null_probe")})
    return {
        **metrics,
        "guards_passed": not any(violations.values()), "violations": violations,
        "terminal_sha256": round2["parameter_digest"](model,ema,optimizer),
        "endpoint_rows": endpoint, "updates":cfg["updates"],
        "gradient_max": max(row["gradient_norm"] for row in diag),
        "added_gradient_fraction_max": max(row["added_gradient_fraction"] for row in diag),
        "adam_step_max": max(row["max_abs_adam_step"] for row in diag),
        "adam_overrun_max": max(row["max_adam_bound_overrun"] for row in diag),
        "guard_and_axis_block_trace": diag,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,required=True)
    parser.add_argument("--advance",type=Path,required=True)
    parser.add_argument("--selection",type=Path)
    parser.add_argument("--phase",choices=("development","confirmation"),required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--resume-test-dir",type=Path,help=argparse.SUPPRESS)
    args = parser.parse_args()
    check(not args.out.exists(), "Synthetic receipt output already exists")
    p = load_protocol(args.protocol)
    validate_advance(args.advance,p)
    settings = p["training"]
    check((p["d2"]["groups"],p["d2"]["rank_per_group"]) == (2,RANK), "Round-three public input rank mismatch")
    check(tuple(settings["families"]) == FAMILIES and tuple(settings["arms"]) == ARMS, "Synthetic denominator mismatch")
    if args.phase == "confirmation":
        selected = validate_selection(args.selection,p,args.advance)
        arm = selected["candidate"]["arm"]
        check(arm in ARMS[-2:], "Unqualified round-three confirmation candidate")
        arms = ("baseline","uniform",arm)
        n = selected["confirmation_replicates_per_cell"]
    else:
        check(args.selection is None, "Development must precede the confirmation lock")
        arms = ARMS
        n = settings["development_replicates_per_cell"]
    check(type(n) is int and n>=2, "Missing independent replication per full factorial cell")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    old = json.loads(OLD_PROTOCOL.read_bytes())
    round2 = runpy.run_path(str(OLD_RUNNER))
    engine = runpy.run_path(str(OLD_TRAINER))
    role = args.phase
    r = rng_for(p,role)
    if args.resume_test_dir:
        first_seed = int(r.integers(0,2**63,dtype=np.int64))
        cell = next(cells(FAMILIES[0],settings))
        panel = make_panel(p,old,round2,cell,np.random.Generator(np.random.PCG64(first_seed)))
        match = match_budgets(engine,panel,p,old,round2,arms)
        resumed = {}
        for arm in arms:
            binding = checkpoint_binding(args,panel,arm,match[arm])
            restarted = train_arm(engine,panel,p,old,round2,arm,match[arm],binding=binding,
                                  checkpoint=args.resume_test_dir / f"{arm}.pt",restore=True)
            resumed[arm] = restarted
        write_json(args.out,resumed)
        return
    seen_seeds = set()
    grouped = {}
    with tempfile.TemporaryDirectory(prefix="d2-round3-resume-") as path:
        resume_dir = Path(path)
        for family in FAMILIES:
            grouped[family] = []
            for j,cell in enumerate(cells(family,settings)):
                tags = [f"{x:.12g}" for x in cell]
                for replica in range(n):
                    key = int(r.integers(0,2**63,dtype=np.int64))
                    check(key not in seen_seeds, "Duplicate episode seed")
                    first = not seen_seeds
                    seen_seeds.add(key)
                    panel = make_panel(p,old,round2,cell,np.random.Generator(np.random.PCG64(key)))
                    match = match_budgets(engine,panel,p,old,round2,arms)
                    results = {}
                    for arm in arms:
                        binding = checkpoint_binding(args,panel,arm,match[arm]) if first else None
                        save = resume_dir / f"{arm}.pt" if first else None
                        results[arm] = train_arm(engine,panel,p,old,round2,arm,match[arm],
                                                 binding=binding,checkpoint=save)
                    grouped[family].append({
                        "episode_id":f"{family}-{j:03d}-{replica:02d}",
                        "cell":"|".join(tags), "replica":replica,
                        "episode_seed":key,"paired_input_sha256":panel.fingerprint,
                        "same_h_relative_span":panel.same_h_relative_span,
                        "allocation_frobenius_span":panel.allocation_frobenius_span,
                        "masks":{k: np.flatnonzero(v).tolist() for k,v in panel.masks.items()},
                        "gradient_calibration":match,
                        "arms":results,
                    })
        resumed_report = resume_dir / "restarted.json"
        command = [sys.executable,"-B",str(Path(__file__).resolve()),"--protocol",str(args.protocol),
                   "--advance",str(args.advance),"--phase",args.phase,"--out",str(resumed_report),
                   "--resume-test-dir",str(resume_dir)]
        if args.selection:
            command.extend(["--selection",str(args.selection)])
        subprocess.run(command,check=True)
        restarted = json.loads(resumed_report.read_bytes())
        check(restarted == grouped[FAMILIES[0]][0]["arms"],
              "Fresh-process Adam and EMA restart did not reproduce the original round-three endpoint")
    write_json(args.out,{
        "schema":"tdcii-v194-d2-round3-weak-screen-v1","phase":args.phase,
        "protocol_sha256":digest(args.protocol),"implementation_sha256":digest(__file__),
        "advance_sha256":digest(args.advance),"selection_sha256":digest(args.selection) if args.selection else None,
        "stream_key":stream_key(p,role),"families":grouped,"held":p["held"],
        "exact_recovery":{arm:True for arm in arms},
        "recovery":{"exact_fresh_process":True,"step":p["adam"]["interrupt_after"],
                    "episode":grouped[FAMILIES[0]][0]["episode_id"],"checked_arms":list(arms)},
    })


def checkpoint_binding(args,panel,arm,calibration):
    return {"protocol":digest(args.protocol),"advance":digest(args.advance),
            "selection":digest(args.selection) if args.selection else None,"runner":digest(__file__),
            "phase":args.phase,"panel":panel.fingerprint,"arm":arm,"gradient_scale":calibration["scale"]}


if __name__ == "__main__":
    main()
