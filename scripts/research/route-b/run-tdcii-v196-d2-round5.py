#!/usr/bin/env python3
"""Run the frozen round-five D2 synthetic design, with fail-closed stage admission."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
import math
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
from time import process_time

import numpy as np
import scipy
import torch

from tdcii_v194_d2_r2_common import adam_bounds, digest, require, write_json
from tdcii_v194_d2_r3_selection import FAMILIES, comparison, denominators, planning_n


SCRIPTS = Path("scripts/research/route-b")
STAMP = "d63f693b2b2e9dae0429990b6703a4c5402f31a379dd568b49950a9e56ba6ab2"
ARMS = ("baseline", "uniform", "round4_fixed_cap", "guarded_symmetric", "guarded_feasible_init")
CANDIDATES = ARMS[3:]
METHOD = {**dict(zip(ARMS[:2], ARMS[:2], strict=True)),
          ARMS[2]: "stratified_one_sided",
          **dict.fromkeys(CANDIDATES, "stratified_symmetric")}
BLOCKS = ("weak", "strong", "other")
RANK = 128
D = 2 * RANK


def read(path):
    return json.loads(path.read_bytes())


def load(args):
    require(digest(args.protocol) == STAMP, "Changed round-five protocol")
    p = read(args.protocol)
    require(digest(args.umbrella) == p["umbrella_sha256"], "Changed umbrella protocol")
    for name, sha in p["input_sha256"].items():
        require(digest(name) == sha, "Changed source " + name)
    cfg = {**p["settings"], "streams": p["streams"]}
    require(tuple(p["arms"]) == ARMS and p["calibration"]["gamma"] == 1.,
            "Changed round-five arm denominator")
    require(p["calibration"]["clip_coherent_ratio"] == cfg["adam"]["coherent_ratio_max"],
            "Changed original optimizer gate")
    return p, cfg


def sources():
    old = read(Path("configs/research/route-b/v193-step064/protocol.json"))
    return {
        "old": old,
        "r2": runpy.run_path(str(SCRIPTS / "verify-tdcii-v194-d2-r2-weak.py")),
        "pair": runpy.run_path(str(SCRIPTS / "verify-tdcii-v194-d2-r3-gram.py"))["pair_optimum"],
        "r3": runpy.run_path(str(SCRIPTS / "verify-tdcii-v194-d2-r3-runner.py")),
        "r4": runpy.run_path(str(SCRIPTS / "verify-tdcii-v194-d2-r4-runner.py")),
        "engine": runpy.run_path(str(SCRIPTS / "train-tdcii-v193-step064-grouped.py")),
    }


def rng(cfg, phase):
    key = [cfg["streams"]["root"], cfg["streams"][phase]]
    return np.random.default_rng(np.random.SeedSequence(key))


def episode_keys(cfg, phase, repeat):
    gen = rng(cfg, phase)
    t = cfg["training"]
    r3_cells = runpy.run_path(str(SCRIPTS / "verify-tdcii-v194-d2-r3-runner.py"))["cells"]
    for family in FAMILIES:
        for index, cell in enumerate(r3_cells(family, t)):
            for replica in range(repeat):
                episode_id = f"{family}-{index:03d}-{replica:02d}"
                yield family, index, cell, replica, episode_id, int(gen.integers(0, 2**63, dtype=np.int64))


def make_panel(src, cfg, cell, seed):
    return src["r3"]["make_panel"](cfg, src["old"], src["r2"], cell, np.random.default_rng(seed))


def feasible_bias(src, cfg, panel):
    n = cfg["training"]["fit_centers_per_episode"]
    labels = panel.truth[:n].reshape(n, D).numpy()
    mean = np.array([math.fsum(col) / n for col in labels.T])
    gram = panel.gram.numpy()
    pi = np.full(2, .5)
    lam = cfg["d2"]["lambda"]
    delta_cap = np.nextafter(cfg["d2"]["delta_cap"], 0.)
    cap = np.repeat(2 * lam * pi * delta_cap**4, RANK)
    m = np.zeros(D)
    with np.errstate(invalid="raise", over="raise"):
        for j in range(RANK):
            ix = [j, j + RANK]
            if np.any(mean[ix]):
                m[ix] = src["pair"](gram[np.ix_(ix, ix)], mean[ix], np.zeros(2),
                                    cap[ix], np.zeros(2, dtype=bool))
    residual = gram @ m - mean
    error = np.where(m == 0, np.minimum(residual, 0),
                     np.where(m == cap, np.maximum(residual, 0), residual))
    kkt = np.max(np.abs(error)) / max(float(np.max(np.abs(mean))), 1e-12)
    require(kkt <= 1e-10 and ((m >= 0) & (m <= cap)).all(), "Feasible initialization QP")
    d = np.clip((m / np.repeat(2 * lam * pi, RANK))**.25,
                *src["old"]["models"]["initial_delta_clip"])
    prob = (d / delta_cap)**4
    result = np.r_[np.log(pi), np.log(prob) - np.log1p(-prob)]
    interior_m = cap * prob
    require(np.isfinite(result).all() and ((interior_m > 0) & (interior_m < cap)).all(),
            "Initialization outside strict density support")
    # No timing added to the checkpoint binding.
    return result, interior_m, {
        "kkt_relative": float(kkt),
        "initializer_projection_residual_max": float(np.max(np.abs(gram @ interior_m - mean))),
        "interior_adjustment_frobenius": math.sqrt(max(0., float((interior_m - m) @ gram @ (interior_m - m)))),
        "solved_pairs": int(np.any(mean.reshape(2, RANK) != 0, axis=0).sum()),
        "mass_sha256": src["r2"]["fingerprint"](m, interior_m),
    }


def calibrations(src, p, cfg, panel, armset, has_weak):
    r4 = src["r4"]
    engine = src["engine"]
    old, r2, r3 = (src[k] for k in ("old", "r2", "r3"))
    match = r4["fit_calibration"]
    base = match(r3, engine, panel, cfg, old, r2, ("baseline", "uniform"),
                 p["calibration"]["primary_caps"], has_weak)
    if ARMS[2] in armset:
        diagnostic = match(r3, engine, panel, cfg, old, r2, (METHOD[ARMS[2]],),
                           cfg["budget"]["anisotropic_caps"], has_weak)
        base[ARMS[2]] = diagnostic[METHOD[ARMS[2]]]
    primary = match(r3, engine, panel, cfg, old, r2, (METHOD[ARMS[3]],),
                    p["calibration"]["primary_caps"], has_weak)[METHOD[ARMS[3]]]
    base.update({arm: primary for arm in CANDIDATES if arm in armset})
    return base


def limit_aux(raw, coherent, bound):
    if raw == 0:
        return 1.
    if coherent == 0:
        return 0.
    return float(np.nextafter(bound * coherent / raw, 0.)) if raw >= bound * coherent else 1.


def update(src, cfg, panel, arm, calibration, state, t, variants=None):
    r3, engine = src["r3"], src["engine"]
    model, optimizer, ema = state
    params = tuple(model.parameters())
    norm, grad, vector = (r3[k] for k in ("norm", "grad", "vector"))
    weights = torch.as_tensor(cfg["training"]["train_weights"], dtype=torch.float64)
    kind, protect = (METHOD[arm], arm in CANDIDATES) if variants is None else variants
    aux_scale = torch.as_tensor(calibration["scale"], dtype=torch.float64)
    if kind != METHOD[arm] and kind != "baseline":
        # R4 symmetric and weak one-sided arms share the same raw q vector.
        require(torch.equal(panel.fit_q[kind], panel.fit_q[METHOD[arm]]), "Shadow weights differ")
    optimizer.zero_grad(set_to_none=True)
    terms, parts, before_mass, before_pi = r3["losses"](engine, model, panel, cfg, t, kind, aux_scale)
    base = weights @ terms
    coherent = sum(norm(grad(w * loss, params)) for w, loss in zip(weights, terms, strict=True) if w) if parts else 0.
    by_block = [grad(part, params) for part in parts] if parts else []
    aux = sum(parts) if parts else 0.
    raw = norm(grad(aux, params)) if parts else 0.
    clip = limit_aux(raw, coherent, cfg["adam"]["coherent_ratio_max"]) if protect else 1.
    actual = norm(grad(clip * aux, params)) if parts else 0.
    # At the rounded clipping boundary, retreat by representable coefficients
    # until the actual reverse-mode gradient satisfies the unchanged guard.
    corrections = 0
    while protect and coherent and actual / coherent > cfg["adam"]["coherent_ratio_max"]:
        clip = float(np.nextafter(clip, 0.))
        actual = norm(grad(clip * aux, params))
        corrections += 1
        require(corrections <= 16, "Clipped gradient did not meet the original guard")
    (base + clip * aux).backward()
    gradient = norm(vector(tuple(p.grad for p in params)))
    ratio = actual / coherent if coherent else (math.inf if actual else 0.)
    require(math.isfinite(gradient) and math.isfinite(ratio), "Nonfinite round-five gradient")
    # Independently update the Adam moments, parameters and EMA from the realized gradient.
    params_before = [a.detach().clone() for a in params]
    m1, m2 = cfg["adam"]["betas"]
    learning_rate, epsilon = (cfg["adam"][k] for k in ("learning_rate", "epsilon"))
    old = [optimizer.state[a] for a in params]
    ref_m = [m1 * s.get("exp_avg", torch.zeros_like(a)) + (1. - m1) * a.grad
             for a, s in zip(params, old, strict=True)]
    ref_v = [m2 * s.get("exp_avg_sq", torch.zeros_like(a)) + (1. - m2) * a.grad.square()
             for a, s in zip(params, old, strict=True)]
    at = t + 1
    expected = [v - learning_rate * (m / (1 - m1**at)) / ((n / (1 - m2**at)).sqrt() + epsilon)
                for v, m, n in zip(params_before, ref_m, ref_v, strict=True)]
    optimizer.step()
    max_gap, max_step, max_excess = 0., 0., -math.inf
    bound, ulp = float(adam_bounds(cfg["adam"])[at]), 2**-53
    ref_tol = cfg["adam"]["reference_diff_fp64_multiplier"] * ulp
    with torch.no_grad():
        for (name, par), was, m, v, new in zip(model.named_parameters(), params_before, ref_m, ref_v, expected, strict=True):
            reference_ema = cfg["adam"]["ema_decay"] * ema[name] + (1. - cfg["adam"]["ema_decay"]) * new
            ema[name].lerp_(par, 1. - cfg["adam"]["ema_decay"])
            s = optimizer.state[par]
            require(s["step"].item() == at, "Wrong Adam counter")
            for computed, reference in ((s["exp_avg"], m), (s["exp_avg_sq"], v), (par, new), (ema[name], reference_ema)):
                gap = float(((computed - reference).abs() / torch.maximum(
                    torch.ones_like(computed), torch.maximum(computed.abs(), reference.abs()))).max())
                require(math.isfinite(gap), "Nonfinite Adam or EMA state")
                max_gap = max(gap, max_gap)
            dist = (par - was).abs()
            tolerance = cfg["adam"]["roundoff_multiplier"] * ulp * torch.maximum(
                torch.ones_like(par), torch.maximum(par.abs(), was.abs()))
            max_step = max(max_step, float(dist.max()))
            max_excess = max(max_excess, float((dist - bound - tolerance).max()))
        centers = panel.schedule[1][t]
        after_mass, _, after_pi = r3["model_masses"](engine, model, panel, centers, cfg["d2"])
        b = panel.truth[centers].flatten(1)
        weak = panel.masks["weak"]
        x = (before_mass @ panel.gram - b)[:, weak]
        y = (after_mass @ panel.gram - b)[:, weak]
        old_over, new_over = [float(e.clamp(min=0).square().sum()) for e in (x, y)]
        old_under, new_under = [float(e.clamp(max=0).square().sum()) for e in (x, y)]
    return {
        "update": at, "coherent_norm": coherent, "raw_aux_norm": raw,
        "clip": clip, "clip_ulp_corrections": corrections, "added_gradient_fraction": ratio, "gradient_norm": gradient,
        "reference_max_scaled_error": max_gap, "reference_ok": max_gap <= ref_tol,
        "max_abs_adam_step": max_step, "max_adam_bound_overrun": max_excess,
        "axis_gradient_norm_by_block": [clip * norm(g) for g in by_block],
        "mass_change": [norm((after_mass - before_mass)[:, mark]) for mark in panel.masks.values()],
        "group_change": norm(after_pi.exp() - before_pi.exp()),
        "weak_pos_before_after": [old_over, new_over],
        "weak_neg_before_after": [old_under, new_under],
    }


def train(src, cfg, panel, arm, match, binding, checkpoint=None, resume=False):
    r3 = src["r3"]
    state = r3["initialize"](src["engine"], panel, cfg, src["old"], src["r2"])
    model, opt, ema = state
    design, cpu = None, 0.
    if arm == ARMS[4]:
        start = process_time()
        bias, _, design = feasible_bias(src, cfg, panel)
        with torch.no_grad():
            model.output_bias.copy_(torch.from_numpy(bias))
            ema["output_bias"].copy_(model.output_bias)
        cpu = process_time() - start
    rows = []
    cut = cfg["adam"]["interrupt_after"]
    if resume:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        require(saved["binding"] == binding and len(saved["rows"]) == cut,
                "Wrong round-five checkpoint binding")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        for name in ema:
            ema[name].copy_(saved["ema"][name])
        rows = saved["rows"]
    for t in range(len(rows), cfg["adam"]["updates"]):
        rows.append(update(src, cfg, panel, arm, match, state, t))
        if checkpoint and not resume and t + 1 == cut:
            torch.save({"binding": binding, "model": model.state_dict(), "optimizer": opt.state_dict(),
                        "ema": ema, "rows": rows}, checkpoint)
    out = r3["readout"](src["engine"], ema, panel, cfg)
    metrics = {k: float(np.mean(out[k])) for k in ("excess", "undershoot", "tensor", "probe", "weak_probe")}
    metrics.update({k: max(out[k]) for k in ("zero_tensor", "zero_trace", "zero_probe", "strong_null_probe")})
    violations = {
        "gradient_absolute": sum(d["gradient_norm"] > cfg["adam"]["gradient_abs_norm_max"] for d in rows),
        "coherent_ratio": sum(d["added_gradient_fraction"] > cfg["adam"]["coherent_ratio_max"] for d in rows),
        "adam_bound": sum(d["max_adam_bound_overrun"] > 0 for d in rows),
        "independent_reference": sum(not d["reference_ok"] for d in rows),
    }
    return {**metrics, "guards_passed": not any(violations.values()), "violations": violations,
            "terminal_sha256": src["r2"]["parameter_digest"](model, ema, opt),
            "updates": len(rows), "initialization": design, "initialization_cpu_seconds": cpu,
            "endpoint_rows": out, "guard_and_axis_block_trace": rows}


def bind(args, phase, key, panel, arm, match):
    return {"protocol": STAMP, "code": digest(__file__), "phase": phase,
            "key": key, "panel": panel.fingerprint, "arm": arm, "calibration": match}


def exact_result(a, b):
    return {k:v for k,v in a.items() if k != "initialization_cpu_seconds"} == {
        k:v for k,v in b.items() if k != "initialization_cpu_seconds"}


def gram_receipt(args, cfg):
    old = runpy.run_path(str(SCRIPTS / "verify-tdcii-v194-d2-r4-gram.py"))
    report = old["run"](cfg)
    require(report["passed"], "Inherited synthetic Gram checks failed")
    report.update({"protocol_sha256": STAMP, "implementation_sha256": digest(__file__)})
    write_json(args.out / "gram.json", report)
    return report


def round5_label_witness(src, p, cfg, panel, cell):
    """Trace label assembly, positive support and fit-only initialization under both signs."""
    r2g = runpy.run_path(str(SCRIPTS / "verify-tdcii-v194-d2-r2-gram.py"))
    r4g = runpy.run_path(str(SCRIPTS / "verify-tdcii-v194-d2-r4-gram.py"))
    gram = panel.gram.numpy()
    weak = panel.masks["weak"]
    _, _, anchor = feasible_bias(src, cfg, panel)
    cap_proxy = panel.mass[:cfg["training"]["fit_centers_per_episode"]].mean(axis=0)
    norm_proxy = math.sqrt(max(0., float(cap_proxy @ gram @ cap_proxy)))
    tau = max(cfg["gram"]["abs_limit"], cfg["gram"]["relative_limit"] * np.nextafter(norm_proxy, 0.))
    bounds = r4g["certify_geometry"](gram, r2g["block_atoms"](cell[0]), weak, r2g)
    radii = r4g["envelope_radii"](cfg["gram"], tau)
    primary = (.25,.25)
    bound = r4g["sqrt_upper"](r4g["robust_energy"](radii, bounds, primary, r2g), r2g)
    require(bound + .02 * tau <= tau, "R5 certified coefficient support failed")
    # Same clean fit centers, independent exact two-ray perturbation in each declared support.
    # Use one axis from each support and allocate a strict half of the available radius.
    # The test records sensitivity of the discretized initializer and q recomputation.
    direction = np.zeros(D)
    direction[np.flatnonzero(weak)[0]] = .5 * radii[0]
    direction[np.flatnonzero(~weak)[0]] = .5 * radii[1]
    sides = []
    settings = cfg["training"]
    n = settings["fit_centers_per_episode"]
    raw_weights = runpy.run_path(str(SCRIPTS / "tdcii_v194_d2_r3_common.py"))["raw_weights"]
    source = panel.truth.numpy()
    old_q = panel.fit_q[METHOD[ARMS[3]]].numpy()
    _, m0, _ = feasible_bias(src, cfg, panel)
    for sign in (-1, 1):
        labels = source.copy()
        labels[:n] += sign * (gram @ direction).reshape(2, RANK)
        flat = labels[:n].reshape(n, D)
        q1 = raw_weights(flat, panel.masks, None, settings)
        patched = replace(panel, truth=torch.as_tensor(labels), fit_q={k:torch.as_tensor(v) for k,v in q1.items()})
        _, m1, proof = feasible_bias(src, cfg, patched)
        delta = m1 - m0
        mover = math.sqrt(max(0., float(delta @ gram @ delta)))
        sides.append({
            "sign":sign, "init_moved_in_tensor_norm":mover, "init_within_tau":bool(mover <= tau),
            "relative_recompute_q_shift":float(np.max(abs(q1[METHOD[ARMS[3]]] / np.maximum(old_q, 1e-300) - 1))),
            "interior_kkt":proof, "unchanged_clean_witness":anchor,
        })
    return {"clean_tau":tau,"conditional_bound_with_storage_and_arithmetic":bound+.02*tau,
            "support_radii":radii, "signed_label_witnesses":sides,
            "passed":all(w["init_within_tau"] for w in sides)}


def run_engineering(args, src, p, cfg):
    key = int(rng(cfg, "engineering").integers(0, 2**63, dtype=np.int64))
    cell = (cfg["training"]["overlap_angles"][1], cfg["training"]["weak_H"][0], cfg["training"]["strong_H"][1])
    panel = make_panel(src, cfg, cell, key)
    out = args.out / "engineering.json"
    if args.resume:
        train_set = ARMS
        match = calibrations(src,p,cfg,panel,train_set,True)
        vals = {}
        for arm in train_set:
            checkpoint = args.resume / (arm + ".pt")
            binding = bind(args,"engineering",key,panel,arm,match[arm])
            vals[arm] = train(src,cfg,panel,arm,match[arm],binding,checkpoint,True)
        # Confirm that a mismatched arm, including same-shape weights, is refused.
        wrong = dict(bind(args,"engineering",key,panel,ARMS[3],match[ARMS[3]]), arm="wrong")
        try:
            train(src,cfg,panel,ARMS[3],match[ARMS[3]],wrong,args.resume / (ARMS[3] + ".pt"),True)
        except ValueError as e:
            require(str(e) == "Wrong round-five checkpoint binding", "Unrelated replay refusal")
        else:
            raise ValueError("Checkpoint with the wrong arm was accepted")
        write_json(args.resume/"restored.json", vals)
        return
    gram = gram_receipt(args, cfg)
    same_case = round5_label_witness(src,p,cfg,panel,cell)
    with tempfile.TemporaryDirectory(prefix="tdcii-round5-") as temp:
        path = Path(temp)
        match = calibrations(src,p,cfg,panel,ARMS,True)
        fresh = {}
        for arm in ARMS:
            bind_one = bind(args,"engineering",key,panel,arm,match[arm])
            fresh[arm] = train(src,cfg,panel,arm,match[arm],bind_one,path / (arm+".pt"))
        subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"--protocol",str(args.protocol),
                        "--umbrella",str(args.umbrella),"--out",str(args.out),"--resume",str(path)],check=True)
        restored = read(path/"restored.json")
        recovery = {arm:exact_result(fresh[arm],restored[arm]) for arm in ARMS}

    shadow = {}
    for key_variant, variants in {
        "baseline":("baseline",False),
        "gamma0_no_guard":("stratified_one_sided",False),
        "gamma1_no_guard":("stratified_symmetric",False),
        "gamma1_with_guard":("stratified_symmetric",True),
    }.items():
        state = src["r3"]["initialize"](src["engine"],panel,cfg,src["old"],src["r2"])
        shadow[key_variant] = update(src,cfg,panel,ARMS[3],match[ARMS[3]],state,0,variants)
    raw = {arm:{k: val[k] for k in (
        "terminal_sha256","violations","updates","guard_and_axis_block_trace","initialization","initialization_cpu_seconds")}
        for arm,val in fresh.items()}
    good = all(recovery.values()) and same_case["passed"] and all(fresh[arm]["guards_passed"]
                  for arm in ("baseline","uniform",*CANDIDATES))
    report = {"schema":"tdcii-v196-d2-round5-engineering-v1","protocol_sha256":STAMP,
              "implementation_sha256":digest(__file__),"engineering_panel_sha256":panel.fingerprint,
              "engineering_seed":key,"gram_sha256":digest(args.out/"gram.json"),
              "gram":gram["counts"],"test_diagnostics":same_case,"shadow_pair":shadow,
              "fixed_tensor_axes":RANK,"checkpoint_step":cfg["adam"]["interrupt_after"],
              "fresh_process_recovery":recovery,"wrong_arm_rejected":True,"runs":raw,"passed":good}
    write_json(out,report)
    return report


def train_phase(args, src, p, cfg, phase, armset, repeats, allowed):
    wall_start = process_time()
    rows, fingerprints, keys = {family:[] for family in FAMILIES}, set(), set(allowed)
    for family, _, cell, replica, epi, key in episode_keys(cfg,phase,repeats):
        require(key not in keys,"Repeated synthetic episode key")
        keys.add(key)
        panel = make_panel(src,cfg,cell,key)
        require(panel.fingerprint not in fingerprints,"Duplicated paired input")
        fingerprints.add(panel.fingerprint)
        match = calibrations(src,p,cfg,panel,armset,cell[1] != 0.)
        results = {arm:train(src,cfg,panel,arm,match[arm],None) for arm in armset}
        rows[family].append({"episode_id":epi,"cell":"|".join(f"{x:.12g}" for x in cell),
                             "replica":replica,"episode_seed":key,"paired_input_sha256":panel.fingerprint,
                             "same_h_relative_span":panel.same_h_relative_span,
                             "allocation_frobenius_span":panel.allocation_frobenius_span,
                             "masks":{k:np.flatnonzero(v).tolist() for k,v in panel.masks.items()},
                             "scale_and_budget":{arm:{k:v for k,v in cal.items() if k != "scale"}
                                                 for arm,cal in match.items() if arm in armset},
                             "arms":results})
    for family, count in denominators(cfg["training"]).items():
        require(Counter(x["cell"] for x in rows[family]).values() and len(rows[family]) == repeats*count
                and set(Counter(x["cell"] for x in rows[family]).values()) == {repeats},
                "Changed fixed-cell denominator")
    report = {"schema":"tdcii-v196-d2-round5-screen-v1","protocol_sha256":STAMP,
              "implementation_sha256":digest(__file__),"phase":phase,"engineering_sha256":digest(args.out/"engineering.json"),
              "seed_role":[cfg["streams"]["root"],cfg["streams"][phase]],"families":rows,"held":cfg["held"],
              "episode_counts":{k:len(v) for k,v in rows.items()},
              "updates":sum(x["updates"] for roster in rows.values() for ep in roster for x in ep["arms"].values()),
              "cpu_seconds":process_time()-wall_start}
    write_json(args.out/(phase+".json"),report)
    return report, keys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,required=True)
    parser.add_argument("--umbrella",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--resume",type=Path,help=argparse.SUPPRESS)
    args=parser.parse_args()
    p,cfg=load(args)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    src=sources()
    if not args.resume:
        require(not any((args.out / f).exists() for f in ("gram.json","engineering.json","development.json","selection.json","confirmation.json","closeout.json")),
                "D2 round-five receipts already exist")
    engineer=run_engineering(args,src,p,cfg)
    if args.resume:
        return
    report={"schema":"tdcii-v196-d2-round5-closeout-v1","protocol_sha256":STAMP,"implementation_sha256":digest(__file__),
            "versions":{"python":sys.version.split()[0],"torch":torch.__version__,"numpy":np.__version__,"scipy":scipy.__version__},
            "held":cfg["held"],"engineering_passed":engineer["passed"],"development_opened":False,
            "independent_synthetic_confirmation":{"opened":False,"passed":False},"D3_authorized":False}
    if engineer["passed"]:
        dev, keys=train_phase(args,src,p,cfg,"development",ARMS,cfg["training"]["development_replicates_per_cell"],
                              [engineer["engineering_seed"]])
        rows=[]
        for arm in CANDIDATES:
            result=comparison(dev["families"],cfg["acceptance"],arm)
            result["confirmation_replicates_if_eligible"]=planning_n(cfg["acceptance"],result) if result["passed"] else None
            rows.append(result)
        picked=next((v for v in rows if v["confirmation_replicates_if_eligible"] is not None),None)
        lock={"protocol_sha256":STAMP,"development_sha256":digest(args.out/"development.json"),
              "candidate":None if picked is None else picked["arm"],"screens":rows,
              "confirmation_allowed":picked is not None}
        write_json(args.out/"selection.json",lock)
        report.update({"development_opened":True,"development_updates":dev["updates"],
                       "episodes":dev["episode_counts"],"selection":lock})
        if picked:
            arm = lock["candidate"]
            repeated, _ = train_phase(args,src,p,cfg,"confirmation",("baseline","uniform",arm),
                                      picked["confirmation_replicates_if_eligible"],keys)
            result=comparison(repeated["families"],cfg["acceptance"],arm)
            report["independent_synthetic_confirmation"]={
                "opened":True,"passed":result["passed"],"selection_sha256":digest(args.out/"selection.json"),
                "results":result}
    report["receipts"]={x.name:digest(x) for x in sorted(args.out.glob("*.json"))}
    write_json(args.out/"closeout.json",report)


if __name__ == "__main__":
    main()
