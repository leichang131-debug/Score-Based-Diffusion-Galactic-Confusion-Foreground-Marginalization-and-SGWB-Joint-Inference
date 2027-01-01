"""Execute the frozen R8 synthetic design and retain the original acceptance gates."""

from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import math
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import numpy as np
import torch

from tdcii_v194_d2_r2_common import digest, read_json, require, write_json

BASE = Path("scripts/research/route-b")
R7 = runpy.run_path(str(BASE / "run-tdcii-v1961-d2-round7.py"))
R6, R5, FIXTURE = (R7[key] for key in ("R6", "R5", "FIXTURE"))
HISTORY = Path("results/research/route-b/v1961-d2-round7/d2")
PRIOR = Path("configs/research/route-b/v1961-d2-round7/d2/protocol.json")
PIN = "6218e54eb2089929aa7fe986a7b8835214087ed25becc4ff965723f5e2209eed"
ARMS = ("baseline", "uniform", "balanced", "reinit", "guarded", "joint")
NEW_INIT = ("reinit", "joint")
BACKTRACK = ("guarded", "joint")
PRIORITY = ("reinit", "balanced", "joint", "guarded")
LOAD, SAVE = R7["load_gz"], R7["save_gz"]
State = FIXTURE["State"]


def bounds(cfg):
    cap = np.nextafter(cfg["d2"]["delta_cap"], 0.)
    return cfg["d2"]["lambda"] * cap**4


def fit_bias(g, labels, cap, src, rules):
    """Solve only the declared disjoint weak pairs using fitted mean projections."""
    mass = np.empty(len(g))
    radius = 0.
    gram = np.asarray(g)
    rank = gram.shape[0] // 2
    template = np.eye(2 * rank, dtype=bool)
    indices = np.arange(rank)
    template[indices, rank + indices] = True
    template[rank + indices, indices] = True
    require(not np.any(gram[~template]), "Unexpected Gram cross-pair support")
    for j in range(rank):
        pair = np.array([j, rank + j])
        block = gram[np.ix_(pair, pair)]
        eig = np.linalg.eigvalsh(block)
        if eig[0] / eig[-1] < rules["minimum_eigenvalue_ratio"]:
            return None, dict(use_original="condition", eigenvalue_ratio=float(eig[0] / eig[-1]))
        maximum = np.full(2, cap)
        b = labels[pair]
        m = src["pair"](block, b, np.zeros(2), maximum, np.zeros(2, dtype=bool))
        r = block @ m - b
        error = np.where(m == 0, np.minimum(r, 0), np.where(m == cap, np.maximum(r, 0), r))
        radius = max(radius, float(np.max(np.abs(error))))
        require(bool(np.all((0 <= m) & (m <= cap))), "Initializer mass outside certified box")
        mass[pair] = m
    kkt = radius / max(float(np.max(np.abs(labels))), 1e-12)
    require(kkt <= rules["kkt_relative_max"], "Initializer KKT guard")
    interior = np.clip(mass, rules["mass_floor"], cap * rules["probability_upper"])
    probabilities = interior / cap
    result = np.log(probabilities) - np.log1p(-probabilities)
    diff = interior - mass
    require(np.isfinite(result).all(), "Initializer probability outside strict interval")
    return result, dict(kkt_relative=kkt, mass_sha256=src["r2"]["fingerprint"](mass, interior),
                        minimum_raw_mass=float(mass.min()), maximum_raw_mass=float(mass.max()),
                        minimum_interior_mass=float(interior.min()), maximum_interior_mass=float(interior.max()),
                        interior_projection_max=float(np.max(np.abs(gram @ diff))),
                        interior_tensor_error=math.sqrt(max(0., float(diff @ gram @ diff))))


def initialize(src, cfg, panel, cal, arm, rules):
    state = State(*src["r3"]["initialize"](src["engine"], panel, cfg, src["old"], src["r2"]))
    if arm not in NEW_INIT:
        return state, None
    info = cal["blocks"]["weak"]
    if info["fit_H"] >= rules["fit_mass_cutoff"]:
        return state, dict(use_original="fit_mass", fit_H=info["fit_H"])
    mask = panel.masks["weak"]
    gram = panel.gram.numpy()
    require(not np.any(gram[np.ix_(mask, ~mask)]), "Weak Gram is not disjoint")
    n = cfg["training"]["fit_centers_per_episode"]
    labels = panel.truth[:n].flatten(1).numpy()[:, mask]
    mu = np.array([math.fsum(col) / n for col in labels.T])
    bias, details = fit_bias(gram[np.ix_(mask, mask)], mu, bounds(cfg), src, rules)
    if bias is None:
        return state, dict(details, fit_H=info["fit_H"])
    idx = np.flatnonzero(mask) + 2
    with torch.no_grad():
        state.model.output_bias[idx] = torch.from_numpy(bias)
        state.ema["output_bias"][idx] = torch.from_numpy(bias)
    return state, dict(details, fit_H=info["fit_H"], changed_coordinates=idx.tolist(),
                       fit_score=fit_score(src, cfg, panel, state))


def fit_score(src, cfg, panel, state):
    n = cfg["training"]["fit_centers_per_episode"]
    coordinates = slice(0, n)
    reference = src["engine"]["Head"]({name: x.detach().numpy() for name, x in state.ema.items()})
    with torch.no_grad():
        mass, delta, pi = src["r3"]["model_masses"](src["engine"], reference, panel, coordinates, cfg["d2"])
        require(bool(torch.isfinite(mass).all() and (delta > 0).all() and (delta < cfg["d2"]["delta_cap"]).all()),
                "Invalid fitted strict density support")
        require(float((pi.exp().sum(1) - 1).abs().max()) <= 1e-10, "Fitted EMA lost normalization")
        weak = panel.masks["weak"]
        truth = panel.truth[coordinates].flatten(1)[:, weak]
        residual = (mass @ panel.gram)[:, weak] - truth
        denom = truth.square().sum(1).clamp_min(1e-12)
        return dict(positive=float((residual.clamp_min(0).square().sum(1) / denom).mean()),
                    negative=float((residual.clamp_max(0).square().sum(1) / denom).mean()),
                    null_max=float(residual.max()) if not bool(truth.any()) else None)


def load_state(state, snapshot):
    state.model.load_state_dict(snapshot["model"])
    state.optimizer.load_state_dict(deepcopy(snapshot["optimizer"]))
    for name, value in state.ema.items():
        value.copy_(snapshot["ema"][name])


def state_digest(src, state):
    return src["r2"]["parameter_digest"](state.model, state.ema, state.optimizer)


def same_nonweak_bias(current, parent, mask, output_parameter_index):
    """Verify tensors and Adam moments independently of the objective gradient."""
    for key in ("model", "ema"):
        for name, value in current[key].items():
            chosen = mask if name == "output_bias" else slice(None)
            if not torch.equal(value[chosen], parent[key][name][chosen]):
                return False
    a = current["optimizer"]["state"]
    b = parent["optimizer"]["state"]
    if set(a) != set(b):
        return False
    for parameter_id, fields in a.items():
        chosen = mask if parameter_id == output_parameter_index else slice(None)
        for name, value in fields.items():
            other = b[parameter_id][name]
            if name == "step":
                if not torch.equal(value, other):
                    return False
            elif not torch.equal(value[chosen], other[chosen]):
                return False
    return True


class Operations:
    def __init__(self, src, cfg, prior_rules, spec):
        self.src, self.cfg = src, cfg
        self.rules = prior_rules
        self.spec = spec
        self.original = R7["make_ops"](src, prior_rules)
        self.guarded = R7["REUSE"]("update", METHOD={"null_bias": "null_bias"}, CANDIDATES=("null_bias",))
        self.null_overlay = {**src, "r3": {**src["r3"], "losses": self.null_loss}}

    def null_loss(self, engine, model, panel, cfg, step, arm, scale):
        # Keep the exact coherent and other-block objectives on the ordinary head.
        r7_loss = self.original[0]
        terms, parts, mass, ratio = r7_loss(engine, model, panel, cfg, step, "balanced", scale)
        coordinates = panel.schedule[1][step]
        weak = panel.masks["weak"]
        mask = torch.as_tensor(np.r_[False, False, weak], dtype=torch.float64)
        params = {name: p.detach() for name, p in model.named_parameters()}
        p = model.output_bias
        params["output_bias"] = p.detach() + mask * (p - p.detach())
        logits = torch.func.functional_call(model, params, (panel.features[coordinates],))
        delta, lp = engine["evaluate_distribution"](logits, (2, 128), np.nextafter(cfg["d2"]["delta_cap"], 0.))
        projected = (2 * cfg["d2"]["lambda"] * lp.exp()[..., None] * delta**4).flatten(1) @ panel.gram
        require(not bool(panel.truth[coordinates].flatten(1)[:, weak].any()), "Only exact-null labels allowed")
        q = panel.fit_q["stratified_symmetric"][coordinates][:, weak] * scale[weak]
        part = (q * projected[:, weak].square()).sum(1).mean()
        part = part + sum(0. * p.flatten()[0] for p in model.parameters())
        return terms, (part, *parts[1:]), mass, ratio

    def prepare(self, panel):
        return R7["record_weights"](self.src, self.cfg, self.rules, panel, self.original)

    def coefficients(self, arm, cal):
        if arm in ("baseline", "uniform"):
            return cal[arm]
        weak = cal["balanced"]["blocks"]["weak"]
        return cal["null" if arm in BACKTRACK and weak["fit_null"] else "balanced"]

    def step(self, panel, arm, cal, state, step):
        old, base_update = self.original[1:3]
        match = self.coefficients(arm, cal)
        cfg, src = self.cfg, self.src
        if arm not in BACKTRACK:
            kind = arm if arm in ARMS[:2] else "balanced"
            return base_update(old, cfg, panel, kind, match, (state.model, state.optimizer, state.ema), step)
        weak = panel.masks["weak"]
        null = match["blocks"]["weak"]["fit_null"]
        original = FIXTURE["checkpoint"](state)
        sha = state_digest(src, state)
        non_weak_bias = ~np.r_[False, False, weak]
        output_parameter_index = tuple(name for name, _ in state.model.named_parameters()).index("output_bias")

        def trial(fraction):
            load_state(state, original)
            require(state_digest(src, state) == sha, "Trial restore changed state")
            scale = np.array(match["scale"], copy=True)
            scale[weak] *= fraction
            adjusted = dict(match, scale=scale.tolist())
            update, overlay, method = ((self.guarded, self.null_overlay, "null_bias") if null
                                       else (base_update, old, "balanced"))
            trace = update(overlay, cfg, panel, method, adjusted, (state.model, state.optimizer, state.ema), step)
            require(R7["safe"](trace), "Trial violated original optimizer guard")
            return trace, fit_score(src, cfg, panel, state)

        reference_trace, reference = trial(0.)
        reference_state = FIXTURE["checkpoint"](state)
        reference_sha = state_digest(src, state)
        tried = []
        for fraction in self.spec["update"]["weak_backtracking"]:
            if fraction == 0.:
                load_state(state, reference_state)
                require(state_digest(src, state) == reference_sha, "Fallback restore changed state")
                trace, score = reference_trace, reference
            else:
                trace, score = trial(fraction)
            nonweak = (same_nonweak_bias(FIXTURE["checkpoint"](state), reference_state, non_weak_bias, output_parameter_index)
                       if null else None)
            if null:
                accepted = score["null_max"] <= reference["null_max"] and nonweak
            else:
                tolerance = max(.01 * reference["negative"], 1e-4)
                accepted = score["positive"] <= reference["positive"] and score["negative"] <= reference["negative"] + tolerance
            tried.append(dict(fraction=fraction, score=score, accepted=accepted,
                              nonweak_model_ema_adam_exact=nonweak, trace=trace))
            if accepted:
                return dict(trace, backtrack=dict(reference=reference, reference_trace=reference_trace,
                                                  original_sha256=sha, reference_sha256=reference_sha,
                                                  selected_sha256=state_digest(src, state), selected=fraction,
                                                  trials=tried, fit_null=null))
        raise ValueError("No safe original-state Adam trial; zero must be eligible")


def train(ops, panel, arm, cal, binding, checkpoint=None, resume=False):
    cfg, src = ops.cfg, ops.src
    init = ops.coefficients(arm, cal)
    state, design = initialize(src, cfg, panel, init, arm, ops.spec["initialization"])
    rows = []
    cut = cfg["adam"]["interrupt_after"]
    if resume:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        require(saved["binding"] == binding and len(saved["rows"]) == cut, "Wrong R8 checkpoint binding")
        load_state(state, saved["snapshot"])
        rows = saved["rows"]
    for step in range(len(rows), cfg["adam"]["updates"]):
        rows.append(ops.step(panel, arm, cal, state, step))
        if checkpoint and not resume and step + 1 == cut:
            torch.save(dict(binding=binding, snapshot=FIXTURE["checkpoint"](state), rows=rows), checkpoint)
    out = src["r3"]["readout"](src["engine"], state.ema, panel, cfg)
    metrics = {k: float(np.mean(out[k])) for k in ("excess", "undershoot", "tensor", "probe", "weak_probe")}
    metrics.update({k: max(out[k]) for k in ("zero_tensor", "zero_trace", "zero_probe", "strong_null_probe")})
    violations = {
        "gradient_absolute": sum(d["gradient_norm"] > cfg["adam"]["gradient_abs_norm_max"] for d in rows),
        "coherent_ratio": sum(d["added_gradient_fraction"] > cfg["adam"]["coherent_ratio_max"] for d in rows),
        "adam_bound": sum(d["max_adam_bound_overrun"] > 0 for d in rows),
        "independent_reference": sum(not d["reference_ok"] for d in rows),
    }
    return {**metrics, "guards_passed": not any(violations.values()), "violations": violations,
            "terminal_sha256": state_digest(src, state), "updates": len(rows), "initialization": design,
            "initialization_cpu_seconds": 0., "endpoint_rows": out, "guard_and_axis_block_trace": rows}


def init_engineering(ops):
    rules = ops.spec["initialization"]
    run = []
    eps = np.finfo(float).eps
    for angle in ops.spec["engineering"]["known_answer_angles"]:
        g = np.array([[1., (np.cos(angle) ** 4)], [(np.cos(angle) ** 4), 1.]])
        b = g @ np.array(ops.spec["engineering"]["known_answer_fit_masses"][1:])
        for name, labels in (("zero", np.zeros(2)), ("known", b)):
            bias, info = fit_bias(g, labels, bounds(ops.cfg), ops.src, rules)
            if bias is None:
                passed = bool(angle == .0001 and info["use_original"] == "condition")
            else:
                expected = (np.maximum(np.linalg.solve(g, labels), rules["mass_floor"]))
                recovered = bounds(ops.cfg) / (1 + np.exp(-bias))
                passed = bool(np.max(np.abs(recovered - expected)) <= 32 * eps * max(expected))
            run.append(dict(angle=angle, family=name, passed=passed, evidence=info))
    # Known-answer rejection. Linkages across nominal pairs must fail closed.
    cross = np.eye(4)
    cross[0, 1] = cross[1, 0] = .1
    refused = False
    try:
        fit_bias(cross, np.ones(4), bounds(ops.cfg), ops.src, rules)
    except ValueError as exc:
        refused = str(exc) == "Unexpected Gram cross-pair support"
    return dict(passed=all(row["passed"] for row in run) and refused, rows=run, rejected_cross_pair=refused)


def engineering(args, ops, lock):
    key = int(R5["rng"](ops.cfg, "engineering").integers(0, 2**63, dtype=np.int64))
    panels, negative = {}, []
    for group, cell in (("mixed", (.49, 3e-7, .16)), ("strong", (.2, 0., .04))):
        panel, cal = ops.prepare(R5["make_panel"](ops.src, ops.cfg, cell, key))
        values, costs = {}, {}
        for arm in ARMS:
            binding = dict(lock=lock, arm=arm, key=key, panel=panel.fingerprint, calibration=ops.coefficients(arm, cal))
            t0 = process_time()
            checkpoint = args.scratch / f"{group}-{arm}.pt"
            values[arm] = train(ops, panel, arm, cal, binding, checkpoint, args.resume)
            costs[arm] = process_time() - t0
            if args.resume:
                for name, wrong in (("arm", f"wrong-{arm}"), ("key", key + 1)):
                    try:
                        train(ops, panel, arm, cal, dict(binding, **{name: wrong}), checkpoint, True)
                    except ValueError as exc:
                        require(str(exc) == "Wrong R8 checkpoint binding", "Unrelated negative test")
                        negative.append([group, arm, name])
                    else:
                        raise ValueError("Wrong resume identity was accepted")
        panels[group] = dict(key=key, panel=panel.fingerprint, arms=values,
                             cal={arm: ops.coefficients(arm, cal) for arm in ARMS}, costs=costs)
    return panels, negative


def strong_archive(ops):
    files = (("R6", R7["R6_RES"] / "development.json.gz", "strong-004-00"),
             ("R7", HISTORY / "development.json.gz", "strong-001-00"))
    result = {}
    for rnd, path, episode in files:
        archives = LOAD(path)["families"]["strong"]
        row = next(r for r in archives if r["episode_id"] == episode)
        src = ops.src
        panel, cal = ops.prepare(FIXTURE["archived_episode"](src["r3"], src["r2"], src["old"], ops.cfg, "strong", row, {}))
        timing = {}
        arms = {}
        for arm in ARMS:
            t = process_time()
            arms[arm] = train(ops, panel, arm, cal, {})
            timing[arm] = process_time() - t
        require(arms["baseline"]["terminal_sha256"] == row["arms"]["baseline"]["terminal_sha256"],
                "Strong counterexample archival baseline drift")
        controls = {k: a["strong_null_probe"] for k, a in row["arms"].items()}
        result[rnd] = dict(episode_id=episode, panel=panel.fingerprint, archived_sha256=digest(path),
                           archived_maximum_null=controls, arms=arms, cpu_seconds_by_arm=timing)
    return result


def shadow(ops, out):
    src, cfg = ops.src, ops.cfg
    weak = read_json(R6["R3"])["families"]
    roster = {f: weak[f] for f in R6["WEAK"]}
    roster["strong"] = LOAD(R7["R6_RES"] / "development.json.gz")["families"]["strong"]
    records = []
    for family, cases in roster.items():
        for row in cases:
            panel, cal = ops.prepare(FIXTURE["archived_episode"](src["r3"], src["r2"], src["old"], cfg, family, row, {}))

            def scenario():
                return src["r3"]["initialize"](src["engine"], panel, cfg, src["old"], src["r2"])

            current = State(*scenario())
            cases_out = []
            for step in range(cfg["adam"]["updates"]):
                if step in (0, 12):
                    start = FIXTURE["checkpoint"](current)
                    for stress in ((False, True) if step == 0 and family != "strong" else (False,)):
                        common = FIXTURE["restore"](scenario, start)
                        response = (FIXTURE["perturb_weak"](src["engine"], src["r3"], common, panel, cfg, 1.5)
                                    if stress else None)
                        saved = FIXTURE["checkpoint"](common)

                        def view(state):
                            return FIXTURE["observables"](src["engine"], src["r3"], state, panel, cfg, panel.masks["weak"])

                        arms = {}
                        for arm in ("baseline", "uniform", "balanced", "guarded"):
                            local = FIXTURE["restore"](scenario, saved)
                            trace = ops.step(panel, arm, cal, local, step)
                            after = view(local)
                            base = arms["baseline"]["after"] if arm != "baseline" else after
                            entry = dict(after=after, trace=trace, safe=R7["safe"](trace),
                                         gain=24 * FIXTURE["relative_gain"](base, after),
                                         ni=FIXTURE["passes_other"](base, after, cfg["acceptance"]))
                            if family == "strong":
                                metrics = src["r3"]["readout"](src["engine"], local.ema, panel, cfg)
                                entry["null_readout_max"] = max(metrics["strong_null_probe"])
                            arms[arm] = entry
                        # Initializers cannot change a shared shadow state by definition.
                        arms["reinit"], arms["joint"] = arms["balanced"], arms["guarded"]
                        cases_out.append(dict(state=f"step{step}" + ("_1.5x_weak" if stress else ""),
                                              stress=response, before=view(common),
                                              state_sha256=state_digest(src, common), arms={a: arms[a] for a in ARMS}))
                trace = FIXTURE["guarded_step"](src["engine"], src["r3"], current, panel, cfg, step, "baseline", {})
                require(trace["passed"], "Archived baseline Adam guard changed")
            final = state_digest(src, current)
            require(final == row["arms"]["baseline"]["terminal_sha256"], "Archived baseline numeric drift")
            records.append(dict(family=family, cell=row["cell"], seed=row["episode_seed"],
                                episode_id=row["episode_id"], panel=panel.fingerprint, baseline=final, cases=cases_out))
    require(len(records) == 84 and len({r["panel"] for r in records}) == 84, "Wrong archived panel roster")
    all_safe = all(a["safe"] for row in records for case in row["cases"] for a in case["arms"].values())
    rows = []
    for family, denominator in (("sparse_weak", 24), ("mixed_weak", 48), ("strong", 12)):
        states = cfg["gate"]["shadow_states"] if family != "strong" else ("step0", "step12")
        for state in states:
            for arm in ARMS:
                items = [case["arms"][arm] for row in records if row["family"] == family
                         for case in row["cases"] if case["state"] == state]
                require(len(items) == denominator, "Wrong shadow case denominator")
                median = float(np.median([item["gain"] for item in items]))
                fraction = float(np.mean([item["gain"] > 0. for item in items]))
                failed = sum(not item["ni"] for item in items)
                rows.append(dict(family=family, state=state, arm=arm, n=denominator, median=median,
                                 positive_fraction=fraction, ni_failures=failed,
                                 passed=median >= .01 and fraction >= .5 and failed == 0 and all_safe))
    eligible = [arm for arm in PRIORITY if all(r["passed"] for r in rows if r["family"] == "mixed_weak" and r["arm"] == arm)]
    path = out / "shadow.json.gz"
    SAVE(path, records)
    status = dict(safe=all_safe, eligible=eligible, passed=bool(eligible) and all_safe,
                  fixtures=len(records), expressed_updates=sum(len(row["cases"]) * 6 for row in records),
                  distinct_trial_arms=4, summary=rows, trace=digest(path))
    write_json(out / "shadow-summary.json", status)
    return status


def denylist(eng):
    rejected = {r["key"] for r in eng.values()}
    archived = (R6["R3"], R6["ROOT"] / "v194-step065a-d2-round4/weak-development.json",
                R6["ROOT"] / "v196-first-parallel/d2-round5/development.json.gz",
                R7["R6_RES"] / "development.json.gz", HISTORY / "development.json.gz")
    for path in archived:
        data = LOAD(path) if path.suffix == ".gz" else read_json(path)
        rejected.update(row["episode_seed"] for rows in data["families"].values() for row in rows)
    return rejected


def sampling(args, ops, phase, arms, repeats, denied, lock):
    cfg = ops.cfg
    roster = {name: [] for name in R5["FAMILIES"]}
    fingerprints, used = set(), set()
    cpu0, wall0 = process_time(), perf_counter()
    for family, _, cell, replica, episode, seed in R5["episode_keys"](cfg, phase, repeats):
        require(seed not in denied and seed not in used, "Synthetic episode seed collision")
        used.add(seed)
        start = process_time()
        panel, cal = ops.prepare(R5["make_panel"](ops.src, cfg, cell, seed))
        require(panel.fingerprint not in fingerprints, "Synthetic panel repeated")
        fingerprints.add(panel.fingerprint)
        cal_seconds = process_time() - start
        values, costs = {}, {}
        for arm in arms:
            binding = dict(lock=lock, phase=phase, arm=arm, key=seed, panel=panel.fingerprint)
            start = process_time()
            values[arm] = train(ops, panel, arm, cal, binding)
            costs[arm] = process_time() - start
        roster[family].append(dict(episode_id=episode, cell="|".join(f"{x:.12g}" for x in cell), replica=replica,
                                   episode_seed=seed, paired_input_sha256=panel.fingerprint,
                                   calibration={a: {k: v for k, v in ops.coefficients(a, cal).items() if k != "scale"}
                                                for a in arms},
                                   arms=values, cpu_seconds_by_arm=costs, calibration_cpu_seconds=cal_seconds))
        if len(used) % 15 == 0:
            print(f"{phase} {len(used)} panels", flush=True)
    expected = dict(zip(R5["FAMILIES"], (3 * repeats, 12 * repeats, 24 * repeats, 6 * repeats), strict=True))
    require({f: len(rows) for f, rows in roster.items()} == expected, "Wrong original family denominator")
    require(all(set(Counter(r["cell"] for r in rows).values()) == {repeats} for rows in roster.values()),
            "Missing frozen cells")
    updates = sum(a["updates"] for rows in roster.values() for r in rows for a in r["arms"].values())
    require(updates == len(used) * 24 * len(arms), "Changed accepted update budget")
    result = dict(phase=phase, protocol_sha256=PIN, stream_key=[cfg["streams"]["root"], cfg["streams"][phase]],
                  arms=list(arms), repeats=repeats, families=roster, episode_counts=expected,
                  cpu_seconds=process_time()-cpu0, wall_seconds=perf_counter()-wall0, updates=updates)
    SAVE(args.out / f"{phase}.json.gz", result)
    return result, used


def configure(args):
    require(digest(args.protocol) == PIN, "R8 subprotocol changed")
    spec = read_json(args.protocol)
    require(digest(args.parent) == spec["parent_protocol_sha256"], "R8 parent protocol changed")
    parent = read_json(args.parent)
    require(digest(PRIOR) == spec["round7_protocol_sha256"], "R7 subprotocol changed")
    prior = read_json(PRIOR)
    for p, sha in (prior["inputs_sha256"] | parent["inputs_sha256"]).items():
        require(digest(p) == sha, f"Pinned input changed: {p}")
    require(spec["arms"] == list(ARMS) and spec["priority"] == list(PRIORITY), "Unregistered arms")
    cfg = deepcopy(R6["bindings"]["inputs"]())
    cfg["streams"] = spec["streams"]
    require(len(set(spec["streams"].values())) == 5 and not set(spec["streams"].values()) & set(prior["streams"].values()),
            "Synthetic random roles overlap")
    main = Path(__file__).resolve()
    binding = dict(parent=digest(args.parent), protocol=PIN, runner=digest(main), streams=spec["streams"])
    args.out.mkdir(exist_ok=True, parents=True)
    lock = args.out / "execution-lock.json"
    if args.resume:
        require(read_json(lock) == binding, "Execution lock changed during resume")
    else:
        write_json(lock, binding)
    return Operations(R5["sources"](), cfg, prior["loss"], spec), digest(lock)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("parent", "protocol", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    ops, lock = configure(args)
    if args.resume:
        replay, refused = engineering(args, ops, lock)
        write_json(args.scratch / "replay.json", dict(replayed=replay, negative=refused))
        return

    start, wall = process_time(), perf_counter()
    cfg = ops.cfg
    seed = [cfg["streams"]["root"], cfg["streams"]["gram"]]
    gram = R7["certify"](cfg, ops.rules, seed)
    gram.update(protocol=PIN, seed=seed, cpu_seconds=process_time()-start, initialization=init_engineering(ops))
    write_json(args.out / "gram.json", gram)
    print(f"Gram {gram['passed']}, initializer {gram['initialization']['passed']}", flush=True)
    decision = dict(protocol=PIN, gram_passed=gram["passed"], initializer_passed=gram["initialization"]["passed"],
                    engineering_passed=False, development_opened=False, confirmation_opened=False,
                    locked=None, candidate_independently_confirmed=False, d3_allowed=False, held=ops.spec["held"],
                    versions=dict(numpy=np.__version__, torch=torch.__version__, python=sys.version.split()[0]))
    if decision["gram_passed"] and decision["initializer_passed"]:
        with TemporaryDirectory(prefix="tdcii-r8-") as folder:
            args.scratch = Path(folder)
            panels, _ = engineering(args, ops, lock)
            subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()),
                            "--parent", str(args.parent), "--protocol", str(args.protocol), "--out", str(args.out),
                            "--scratch", str(args.scratch), "--resume"], check=True)
            resumed = read_json(args.scratch / "replay.json")
        recovery = {g: {a: x["arms"][a] == resumed["replayed"][g]["arms"][a] for a in ARMS} for g, x in panels.items()}
        passed = len(resumed["negative"]) == 24 and all(all(g.values()) for g in recovery.values())
        archive = strong_archive(ops)
        passed &= all(v["updates"] == 24 and v["guards_passed"]
                      for row in (*panels.values(), *archive.values()) for v in row["arms"].values())
        write_json(args.out / "engineering.json", dict(panels=panels, fresh_process_recovery=recovery,
                   negative_tests=resumed["negative"], checkpoint_step=11, archived_strong=archive, passed=passed))
        print(f"Adam, restart and archived null fixtures {passed}", flush=True)
        if passed:
            result = shadow(ops, args.out)
            decision.update(engineering_passed=result["passed"], shadow_eligible=result["eligible"], shadow_safe=result["safe"])
            print(f"Mixed shadow eligible {result['eligible']}", flush=True)
            if result["passed"]:
                dev, used = sampling(args, ops, "development", ARMS, 2, denylist(panels), lock)
                require(dev["updates"] == 12960, "Changed R8 frozen update count")
                safe = all(v["guards_passed"] for rows in dev["families"].values()
                           for r in rows for v in r["arms"].values())
                measured = {}
                chosen = None
                for arm in PRIORITY:
                    measure = R7["comparison"](dev["families"], cfg["acceptance"], arm)
                    n = R7["planning_n"](cfg["acceptance"], measure)
                    measured[arm] = dict(measure=measure, replicates=n, sensitivity=R6["sensitivity"](dev["families"], arm))
                    if chosen is None and arm in result["eligible"] and safe and measure["passed"] and n is not None:
                        chosen = arm
                selection = args.out / "selection.json"
                dev_sha = digest(args.out / "development.json.gz")
                write_json(selection, dict(protocol=PIN, eligible=result["eligible"], safe=safe, tests=measured,
                                           locked=chosen, dev=dev_sha))
                decision.update(development_opened=True, development_updates=dev["updates"], locked=chosen)
                if chosen:
                    require(read_json(selection)["dev"] == digest(args.out / "development.json.gz"),
                            "Development changed after selection lock")
                    conf, _ = sampling(args, ops, "confirmation", ("baseline", "uniform", chosen),
                                       measured[chosen]["replicates"], denylist(panels) | used, digest(selection))
                    verdict = R7["comparison"](conf["families"], cfg["acceptance"], chosen)
                    safe_conf = all(v["guards_passed"] for rows in conf["families"].values()
                                    for r in rows for v in r["arms"].values())
                    write_json(args.out / "confirmation-assessment.json", dict(assessment=verdict, safe=safe_conf))
                    decision.update(confirmation_opened=True, candidate_independently_confirmed=verdict["passed"] and safe_conf)
    decision.update(files={p.name: digest(p) for p in sorted(args.out.iterdir()) if p.is_file()},
                    cpu_seconds=process_time()-start, wall_seconds=perf_counter()-wall,
                    utc=datetime.now(timezone.utc).isoformat())
    write_json(args.out / "decision.json", decision)


if __name__ == "__main__":
    main()
