#!/usr/bin/env python3
"""Replay archived head states and test finite same-state D2 shadow responses."""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np
import torch

from tdcii_v194_d2_r2_common import adam_bounds
from tdcii_v194_d2_r4_common import block_budget, load_protocol, validate_gram


ROOT = Path("scripts/research/route-b")
ROUND3_RUNNER = ROOT / "verify-tdcii-v194-d2-r3-runner.py"
ROUND3_PROTOCOL = Path("configs/research/route-b/v194-step065a-d2-round3/protocol.json")
ROUND3_RECEIPT = Path("results/research/route-b/v194-step065a-d2-round3/weak-development.json")
FAMILIES = ("sparse_weak", "mixed_weak")
BLOCKS = ("weak", "strong", "other")


@dataclass
class State:
    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    ema: dict


def require(v, msg):
    if not v:
        raise ValueError(msg)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def norm(g):
    return float(torch.linalg.vector_norm(g))


def vector_grad(val, parameters):
    return torch.cat([g.detach().flatten() for g in torch.autograd.grad(val, parameters, retain_graph=True)])


def checkpoint(state):
    return copy.deepcopy({
        "model": state.model.state_dict(),
        "optimizer": state.optimizer.state_dict(),
        "ema": state.ema,
    })


def restore(scenario, saved):
    fresh = State(*scenario())
    fresh.model.load_state_dict(saved["model"])
    fresh.optimizer.load_state_dict(copy.deepcopy(saved["optimizer"]))
    for name, value in fresh.ema.items():
        value.copy_(saved["ema"][name])
    return fresh


def terms_of(engine, runner, model, panel, cfg, step, mode):
    if mode == "baseline":
        orig, _, _, _ = runner["losses"](engine, model, panel, cfg, step, "baseline", 0.)
        return orig, ()
    orig, pieces, _, _ = runner["losses"](engine, model, panel, cfg, step, mode, 1.)
    return orig, pieces


def calibrate(engine, runner, state, panel, cfg, step, mode, checks):
    params = tuple(state.model.parameters())
    _, legacy = terms_of(engine, runner, state.model, panel, cfg, step, "legacy_relative")
    _, active = terms_of(engine, runner, state.model, panel, cfg, step, mode)
    training = cfg["training"]
    y = panel.truth[:training["fit_centers_per_episode"]].reshape(-1,256).numpy()
    q = panel.fit_q[mode].numpy()
    refs = [vector_grad(term,params) for term in legacy]
    raw = [vector_grad(term,params) for term in active]
    legacy_total = norm(sum(refs))
    own = dict(zip(BLOCKS,[norm(ref) for ref in refs],strict=True))
    target = dict(own)
    target["weak"] = max(own["weak"],checks["weak_target_fraction"]*legacy_total) if np.any(
        y[:,panel.masks["weak"]]) else 0.
    raw_norm = dict(zip(BLOCKS,[norm(g) for g in raw],strict=True))
    rows = block_budget(q,y,panel.masks,target,raw_norm,checks["effective_weight_cap"])
    after = []
    for block,g in zip(BLOCKS,raw,strict=True):
        values = rows[block]
        actual = values["scale"] * g
        after.append(actual)
        values["own_legacy_gradient"] = own[block]
        values["reference_gradient"] = target[block]
        values["realized_gradient"] = norm(actual)
        values["maximum_safe_gradient"] = values["maximum_scale"] * raw_norm[block]
    return rows, {
        "reference_gradient": legacy_total, "realized_gradient": norm(sum(after)),
        "actual_ratio":norm(sum(after))/legacy_total if legacy_total else None,
        "maximum_safe_weak_vs_old_total":rows["weak"]["maximum_safe_gradient"]/legacy_total if legacy_total else None,
    }


def guarded_step(engine, runner, state, panel, cfg, step, mode, scales):
    cfg_adam = cfg["adam"]
    settings = cfg["training"]
    state.optimizer.zero_grad(set_to_none=True)
    orig, parts = terms_of(engine, runner, state.model, panel, cfg, step, mode)
    coeff = torch.tensor(settings["train_weights"],dtype=torch.float64)
    loss = coeff @ orig
    if parts:
        penalty = sum(p*scales[g] for g,p in zip(BLOCKS,parts,strict=True))
        params = tuple(state.model.parameters())
        coherent = sum(norm(vector_grad(a*part,params)) for a,part in zip(coeff,orig,strict=True) if a)
        n_grad = norm(vector_grad(penalty,params))
        ratio = n_grad/coherent if coherent else (0. if n_grad == 0 else math.inf)
        loss += penalty
    else:
        ratio = 0.
    loss.backward()
    params = tuple(state.model.parameters())
    g_norm = norm(torch.cat([x.grad.flatten() for x in params]))
    require(math.isfinite(g_norm) and math.isfinite(ratio) and torch.isfinite(loss).item(),
            "Nonfinite shadow inputs")
    before = [x.detach().clone() for x in params]
    state.optimizer.step()
    max_step, max_excess = 0., -math.inf
    limits = adam_bounds(cfg_adam)
    with torch.no_grad():
        for (key,value), old in zip(state.model.named_parameters(),before,strict=True):
            current = state.optimizer.state[value]
            count = int(current["step"].item())
            require(count == step+1, "Per-parameter Adam counter disagrees with the shared state")
            require(torch.isfinite(value).all().item() and torch.isfinite(current["exp_avg"]).all().item()
                    and torch.isfinite(current["exp_avg_sq"]).all().item(), "Nonfinite shadow state")
            current_step = (value-old).abs()
            roundoff = cfg_adam["roundoff_multiplier"]*2.**-53*torch.maximum(
                torch.ones_like(value),torch.maximum(value.abs(),old.abs()))
            max_step = max(max_step,float(current_step.max()))
            max_excess = max(max_excess,float((current_step-limits[count]-roundoff).max()))
            state.ema[key].lerp_(value,1.-cfg_adam["ema_decay"])
    return {
        "gradient_norm":g_norm, "added_gradient_fraction":ratio, "max_step":max_step,
        "adam_overrun":max_excess, "passed":ratio <= cfg_adam["coherent_ratio_max"]
        and g_norm <= cfg_adam["gradient_abs_norm_max"] and max_excess <= 0.,
    }


def perturb_weak(engine, runner, state, panel, cfg, factor):
    """Add a common weak-logit shift at the signed fit anchors, keeping the other blocks unchanged."""
    n_fit = cfg["training"]["fit_centers_per_episode"]
    cap = np.nextafter(cfg["d2"]["delta_cap"],0.)
    indices = np.flatnonzero(panel.masks["weak"])
    values = torch.as_tensor(indices+2,dtype=torch.int64)
    with torch.no_grad():
        before = state.model(panel.features[:n_fit])[:,values]
        p0 = before.sigmoid()
        # A log-odds shift has exactly a factor slope as amplitude tends to zero.
        # Monitor the actual probability ratio on the complete fit partition.
        bias = math.log(factor)
        p1 = (before+bias).sigmoid()
        achieved_ratio = p1/p0
        state.model.output_bias[values] += bias
        state.ema["output_bias"][values] += bias
        return {"requested":factor, "effective_min":float(achieved_ratio.min().item()),
                "effective_max":float(achieved_ratio.max().item()), "delta_cap":float(cap)}


def observables(engine, runner, state, panel, cfg, axes):
    model = engine["Head"]({name:value.detach().numpy() for name,value in state.ema.items()})
    n = cfg["training"]["fit_centers_per_episode"]
    with torch.no_grad():
        masses, _, _ = runner["model_masses"](engine,model,panel,slice(0,n),cfg["d2"])
        mass = masses.numpy()
    truth = panel.mass[:n]
    diff = mass-truth
    gram = panel.gram.numpy()
    res, b = diff@gram, truth@gram
    part = res[:,axes]
    floor = cfg["training"]["squared_floor"]
    denom = np.maximum(np.square(b[:,axes]).sum(1),floor)
    full = np.maximum((diff@gram*diff).sum(1),0.)
    fulls = np.maximum((truth@gram*truth).sum(1),floor)
    project, target = diff@panel.main_probes.T, truth@panel.main_probes.T
    weak_p, weak_target = diff@panel.weak_probes.T, truth@panel.weak_probes.T
    return {
        "excess":float(np.mean(np.square(np.maximum(part,0.)).sum(1)/denom)),
        "undershoot":float(np.mean(np.square(np.minimum(part,0.)).sum(1)/denom)),
        "full_tensor":float(np.mean(full/fulls)),
        "all_probe":float(np.mean(np.square(project).sum(1)/np.maximum(np.square(target).sum(1),floor))),
        "weak_probe":float(np.mean(np.square(weak_p).sum(1)/np.maximum(np.square(weak_target).sum(1),floor))),
    }


def relative_gain(baseline,candidate):
    return (baseline["excess"]-candidate["excess"])/max(baseline["excess"],1e-12)


def passes_other(baseline,candidate,checks):
    return all(candidate[k] <= baseline[k] + max(
        checks["relative_noninferiority_margin"]*baseline[k],
        checks["absolute_normalized_noninferiority_margin"])
        for k in ("undershoot","full_tensor","all_probe","weak_probe"))


def archived_episode(runner, round2, prior, cfg, family,row, checks):
    cell = tuple(float(t) for t in row["cell"].split("|"))
    allowed = cfg["training"]["overlap_angles"]
    a = min(allowed,key=lambda angle:abs(angle-cell[0]))
    require(abs(a-cell[0]) <= 1e-11, "Unregistered archived angle")
    cell = (a,*cell[1:])
    panel = runner["make_panel"](cfg,prior,round2,cell,np.random.Generator(np.random.PCG64(row["episode_seed"])))
    require(panel.fingerprint == row["paired_input_sha256"], "Archived panel bytes differ")
    return panel


def write(path,value):
    with Path(path).open("x") as stream:
        json.dump(value,stream,indent=2,allow_nan=False)
        stream.write("\n")



def shared_digest(scenario,seed_state,round2):
    shadow = restore(scenario,seed_state)
    return round2["parameter_digest"](shadow.model,shadow.ema,shadow.optimizer)

def run_one(protocol,checks,runner,round2,engine,prior,cfg,family,row):
    panel = archived_episode(runner,round2,prior,cfg,family,row,checks)
    scenario = lambda: runner["initialize"](engine,panel,cfg,prior,round2)
    original = State(*scenario())
    axes = panel.masks["weak"]
    checkpoints = checks["checkpoints"]
    by_case = []
    for step in range(cfg["adam"]["updates"]):
        if step in checkpoints:
            initial = checkpoint(original)
            scenarios = ("natural","overmass") if step == 0 else ("natural",)
            for stress in scenarios:
                if stress == "natural":
                    seed_state, response = initial,None
                elif stress == "overmass":
                    stressed = restore(scenario,initial)
                    response = perturb_weak(engine,runner,stressed,panel,cfg,checks["overmass_factor"])
                    seed_state = checkpoint(stressed)
                else:
                    raise ValueError("Unknown archived shadow scenario")
                base = restore(scenario,seed_state)
                prior_metrics = observables(engine,runner,base,panel,cfg,axes)
                base_step = guarded_step(engine,runner,base,panel,cfg,step,"baseline",{})
                base_result = observables(engine,runner,base,panel,cfg,axes)
                arms = {}
                for mode in checks["arms"]:
                    an = restore(scenario,seed_state)
                    calibration,match = calibrate(engine,runner,an,panel,cfg,step,mode,checks)
                    scales = {block: info["scale"] for block,info in calibration.items()}
                    step_result = guarded_step(engine,runner,an,panel,cfg,step,mode,scales)
                    candidate_result = observables(engine,runner,an,panel,cfg,axes)
                    gain = relative_gain(base_result,candidate_result)
                    projected = gain*checks["projected_horizon_steps"]
                    arms[mode] = {
                        "calibration":calibration, "initial_first_batch_match":match,
                        "same_state_step":step_result, "fit_ema":candidate_result,
                        "relative_single_step_gain":gain, "projected_signed_benefit":projected,
                        "same_state_noninferiority":passes_other(base_result,candidate_result,checks),
                    }
                by_case.append({
                    "baseline_checkpoint":step, "scenario":stress, "weak_output_bias_shift_receipt":response,
                    "shared_state_sha256":shared_digest(scenario,seed_state,round2),
                    "pre_update_fit_ema":prior_metrics, "baseline_step":base_step,
                    "baseline_fit_ema":base_result, "arms":arms,
                })
        old_step = guarded_step(engine,runner,original,panel,cfg,step,"baseline",{})
        require(old_step["passed"], "Original immutable baseline replay failed its frozen engineering guard")
    pin = round2["parameter_digest"](original.model,original.ema,original.optimizer)
    want = row["arms"]["baseline"]["terminal_sha256"]
    require(pin == want, "Original baseline archive did not replay exactly")
    return {
        "episode_id":row["episode_id"], "episode_seed":row["episode_seed"], "cell":row["cell"],
        "matched_input_sha256":panel.fingerprint, "baseline_terminal_sha256":pin, "cases":by_case,
    }


def summarize(groups,checks):
    out = {}
    for arm in checks["arms"]:
        outcome = {}
        for family,rows in groups.items():
            cohort = []
            for point in checks["checkpoints"]:
                scenarios = ("natural","overmass") if point == 0 else ("natural",)
                for scenario in scenarios:
                    cases = [case for row in rows for case in row["cases"]
                             if case["baseline_checkpoint"] == point and case["scenario"] == scenario]
                    pieces = [case["arms"][arm] for case in cases]
                    gains = np.asarray([part["projected_signed_benefit"] for part in pieces])
                    ratios = np.asarray([part["calibration"]["weak"]["realized_gradient"]
                                         /max(part["calibration"]["weak"]["reference_gradient"],1e-300)
                                         for part in pieces])
                    fraction = float(np.mean(gains > 0.))
                    med = float(np.median(gains))
                    engineering = all(case["baseline_step"]["passed"] for case in cases) and all(
                        part["same_state_step"]["passed"] for part in pieces)
                    ni = all(part["same_state_noninferiority"] for part in pieces)
                    cohort.append({
                        "baseline_checkpoint":point, "scenario":scenario, "episodes":len(cases),
                        "projected_signed_benefit_median":med, "positive_episode_fraction":fraction,
                        "weak_target_attainment_median":float(np.median(ratios)),
                        "max_coherent_gradient_fraction":max(part["same_state_step"]["added_gradient_fraction"]
                                                            for part in pieces),
                        "original_engineering_guards_passed":engineering,
                        "same_state_noninferiority_passed":ni,
                        "weak_budget_feasible":med >= checks["minimum_projected_signed_benefit"]
                        and fraction >= checks["minimum_positive_episode_fraction"] and engineering and ni,
                    })
            outcome[family] = cohort
        out[arm] = {"families":outcome, "effective_weak_budget_sufficient":all(
            cell["weak_budget_feasible"] for cell in outcome["mixed_weak"])}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--policy",choices=("original","anisotropic"),default="original")
    parser.add_argument("--gram",type=Path)
    args = parser.parse_args()
    require(not args.out.exists(), "Feasibility receipt already exists")
    p = load_protocol(args.protocol)
    c = json.loads(ROUND3_PROTOCOL.read_bytes())
    archived = json.loads(ROUND3_RECEIPT.read_bytes())
    stage = p["feasibility"]
    budget = p["budget"]
    caps = budget[args.policy + "_caps"]
    checks = {
        "checkpoints":stage["checkpoint_steps"], "arms":("stratified_symmetric","stratified_one_sided"),
        "overmass_factor":stage["overmass_factor"], "projected_horizon_steps":stage["projection_horizon"],
        "minimum_projected_signed_benefit":stage["median_projected_weak_benefit_min"],
        "minimum_positive_episode_fraction":stage["positive_episode_fraction_min"],
        "weak_target_fraction":budget["weak_target_fraction"],"effective_weight_cap":caps,
        "relative_noninferiority_margin":p["acceptance"]["relative_noninferiority_margin"],
        "absolute_normalized_noninferiority_margin":p["acceptance"]["absolute_normalized_noninferiority_margin"],
    }
    require(budget["original_caps"] == {block:c["training"]["effective_weight_cap"] for block in BLOCKS}
            and checks["checkpoints"] == [0,12], "Not the registered archived cap branch")
    if args.policy == "original":
        require(args.gram is None, "Original cap branch cannot accept anisotropic Gram receipt")
    else:
        require(args.gram is not None, "Anisotropic stage requires signed Gram receipt")
        validate_gram(args.gram,p)
    runner = runpy.run_path(str(ROUND3_RUNNER))
    round2 = runpy.run_path(str(runner["OLD_RUNNER"]))
    engine = runpy.run_path(str(runner["OLD_TRAINER"]))
    prior = json.loads(runner["OLD_PROTOCOL"].read_bytes())
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    require(set(stage["families"]) == set(FAMILIES) and all(
        len(archived["families"][f]) == stage["archived_episode_counts"][f] for f in FAMILIES
    ), "Archived feasibility denominator differs")
    groups = {family: [run_one(p,checks,runner,round2,engine,prior,c,family,row)
                       for row in archived["families"][family]] for family in FAMILIES}
    stats = summarize(groups,checks)
    result = {
        "schema":"tdcii-v194-d2-round4-cap-feasibility-v1",
        "protocol_sha256":digest(args.protocol), "implementation_sha256":digest(__file__),
        "parent_archived_development_sha256":digest(ROUND3_RECEIPT),
        "passed":True, "policy":args.policy, "families":groups, "arm_summary":stats,
        "gram_sha256":digest(args.gram) if args.gram else None,
        "effective_weak_budget_sufficient":any(x["effective_weak_budget_sufficient"] for x in stats.values()),
        "eligible_arms":[arm for arm,data in stats.items() if data["effective_weak_budget_sufficient"]],
        "new_streams_instantiated":False, "held":p["held"],
    }
    write(args.out,result)


if __name__ == "__main__":
    main()
