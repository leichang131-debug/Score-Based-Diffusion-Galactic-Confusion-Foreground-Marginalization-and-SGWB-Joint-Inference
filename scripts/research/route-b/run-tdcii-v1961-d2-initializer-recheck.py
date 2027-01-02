"""Run the frozen fit-only sparse and shared exact-null D2 initializer recheck."""

import argparse
from copy import deepcopy
import math
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from tdcii_v194_d2_r2_common import digest, read_json, require, write_json

SCRIPTS = Path("scripts/research/route-b")
PLAN = Path("configs/research/route-b/v1961-d2-initializer-recheck/protocol.json")
PRIOR = Path("configs/research/route-b/v1961-jan04-07/d2/protocol.json")
ARCHIVE = Path("results/research/route-b/v1961-jan04-07/d2")
PHASE = "initializer_recheck_development"
PIN = "b64b4098b1648cb1f7b857fe2cc8b20e6baa5227756f84ad53fd0de5a01b2837"
ARMS = ("baseline", "uniform", "reinit")
TARGETS = {"1.57079632679|3e-06|0": .65, "0.49|3e-06|0": .85}
JAN = runpy.run_path(str(SCRIPTS / "run-tdcii-v1961-jan04-d2.py"))
PILOT = runpy.run_path(str(SCRIPTS / "run-tdcii-v1961-d2-variance-pilot.py"))


def lock_plan(protocol):
    require(digest(protocol) == PIN, "Unfrozen follow-up protocol")
    plan = read_json(protocol)
    old = read_json(PRIOR)
    keys = ("arms", "roster", "acceptance", "restrictions", "original_parent_protocol", "original_d2_protocol")
    require(all(plan[k] == old[k] for k in keys), "Changed registered arms, budget, acceptance or scope")
    require(all(plan["sizing"][k] == v for k, v in old["sizing"].items()) and
            not plan["sizing"]["independent_confirmation_authorized"] and
            not plan["restrictions"]["synthetic_confirmation_opened"], "Changed old sizing or scope")
    require(len(set(plan["rng"][k] for k in ("root", "engineering", "development"))) == 3 and
            plan["rng"]["root"] != old["rng"]["root"], "Wrong RNG roles")
    for path, expected in plan["inputs_sha256"].items():
        require(digest(path) == expected, f"Changed frozen input: {path}")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    return plan


def exact_null(settings, panel):
    """Use exact nonnegative synthetic coefficient identities, not interval overlap."""
    n = settings["training"]["fit_centers_per_episode"]
    projections = panel.truth[:n].flatten(1).numpy()
    trace = panel.trace[:n].numpy()
    mass = np.asarray(panel.mass[:n])
    require(mass.shape == projections.shape == (6, 256) and trace.shape == (6,),
            "Missing fit-only null provenance")
    require(all(np.isfinite(a).all() and np.all(a >= 0) for a in (projections, trace, mass)),
            "Invalid fit-only null inputs")
    # A row's total and its unwhitened coefficients are nonnegative and exact
    # in the synthetic inputs. Zero cannot be inferred from a small norm.
    masks = [np.any(a != 0, axis=1) for a in (mass, projections)] + [trace != 0]
    require(np.array_equal(masks[0], masks[1]) and np.array_equal(masks[0], masks[2]),
            "Projected labels, mass and trace disagree on fit nullity")
    return not masks[0].any()


def load_operations(plan):
    previous = read_json(PRIOR)
    r8, ops, _, unchanged = JAN["load_operations"](previous)
    windows = plan["specific_initializer"]["certified_overlap_windows"]
    require(windows == [[0., .05, .65], [.55, .65, .85]], "Wrong overlap or gain")
    alternatives = {}
    for lo, hi, scale in windows:
        variant = deepcopy(previous)
        variant["specific_initializer"]["fitted_mass_fraction"] = scale
        alternatives[(lo, hi, scale)] = JAN["load_operations"](variant)[3]

    def initialize(src, settings, panel, calibration, arm, rules):
        certified = exact_null(settings, panel)
        if certified:
            state, prior = unchanged(src, settings, panel, calibration, arm, rules)
            require(arm != "reinit" or "use_original" not in prior, "Null weak-floor certificate missing")
            cap = np.nextafter(settings["d2"]["delta_cap"], 0.)
            floor = plan["shared_null"]["null_delta_floor"]
            q = (floor / cap)**4
            require(0 < q < 1, "Null floor outside strict support")
            bias = math.log(q) - math.log1p(-q)
            writable = np.ones(256, dtype=bool)
            if arm == "reinit":
                writable &= ~panel.masks["weak"]
            idx = np.flatnonzero(writable) + 2
            with torch.no_grad():
                state.model.output_bias[idx] = bias
                state.ema["output_bias"][idx] = bias
            info = dict(prior or {}, recheck_policy="shared_exact_zero", common_null_delta_floor=floor,
                        shared_floor_axes=int(writable.sum()), fit_full_null=True)
            return state, info

        weak = panel.masks["weak"]
        r = np.flatnonzero(weak[:128])
        # Windows depend on the frozen chart only, not the design label.
        overlap = float(panel.gram.numpy()[r, r + 128].max())
        picked = next(((win, maker) for win, maker in alternatives.items()
                       if win[0] <= overlap <= win[1]), None)
        maker = picked[1] if picked else unchanged
        state, info = maker(src, settings, panel, calibration, arm, rules)
        if arm != "reinit":
            return state, info
        if info["jan04_policy"] == "dominant_pair_shrink":
            scale = picked[0][2] if picked else previous["specific_initializer"]["fitted_mass_fraction"]
            return state, dict(info, recheck_policy="dominant_pair", mass_gain=scale,
                               gram_overlap=overlap, fit_full_null=False)
        return state, dict(info, recheck_policy="inherited", fit_full_null=False)

    r8["train"].__globals__["initialize"] = initialize
    return r8, ops, unchanged, initialize


def get_panels(ops, r8, archive, family):
    grid = {"|".join(f"{x:.12g}" for x in cell): cell
            for cell in ops.src["r3"]["cells"](family, ops.cfg["training"])}
    for row in archive["families"][family]:
        panel, cal = ops.prepare(r8["R5"]["make_panel"](
            ops.src, ops.cfg, grid[row["cell"]], row["episode_seed"]))
        require(panel.fingerprint == row["paired_input_sha256"], "Opened fixture changed")
        yield row, panel, cal


def state(ops, init, panel, cal, arm):
    return init(ops.src, ops.cfg, panel, ops.coefficients(arm, cal), arm, ops.spec["initialization"])


def validate_density(ops, panel, parameters, fit_slice):
    src, cfg = ops.src, ops.cfg
    engine = src["engine"]
    with torch.no_grad():
        mass, delta, pi = src["r3"]["model_masses"](engine, parameters.model, panel, fit_slice, cfg["d2"])
        samples = torch.einsum("nd,grd->ngr", panel.observations[:len(delta)], panel.axes)
        density, score = engine["grouped_axis_torch"](samples, delta, pi, cfg["d2"]["lambda"])
    require(torch.isfinite(mass).all() and torch.isfinite(density).all() and torch.isfinite(score).all()
            and torch.all((delta > 0) & (delta < cfg["d2"]["delta_cap"]))
            and torch.max(torch.abs(pi.exp().sum(1) - 1)) <= 1e-10, "Invalid normalized initialization")
    return float(delta.min()), float(delta.max())


def poison_held(ops, r8, initialize, panel, cal, arm):
    target = panel.readout
    before, evidence = state(ops, initialize, panel, cal, arm)
    snap = [(x, x[target].copy() if isinstance(x, np.ndarray) else x[target].clone())
            for x in (panel.mass, panel.truth, panel.trace, panel.features)]
    try:
        for values, _ in snap:
            values[target] = 99
        after, detail = state(ops, initialize, panel, cal, arm)
    finally:
        for values, saved in snap:
            values[target] = saved
    require(evidence == detail and r8["state_digest"](ops.src, before) == r8["state_digest"](ops.src, after),
            "Held readout leaked into initialization")


def verify_safety(ops, records, verifier):
    limits = read_json(verifier["ACCEPTANCE"])["acceptance"]
    require(all(row["arms"][arm]["guards_passed"] for row in records for arm in ARMS),
            "Failed optimizer guard on null shield")
    metrics = {}
    for metric, cap in limits["zero_absolute_caps"].items():
        checks = verifier["episode_gate"](
            records, f"zero_{metric}", limits["zero_relative_margin"],
            limits["zero_absolute_margins"][metric], cap=cap)
        # The main historical comparator gate remains unchanged. Also audit
        # the equal-weight control's absolute envelope as a shared-rule check.
        checks["uniform_max"] = max(row["arms"]["uniform"][f"zero_{metric}"] for row in records)
        require(checks["passed"] and checks["uniform_max"] <= cap, f"Null known-answer {metric} failed")
        metrics[metric] = checks
    return metrics


def engineering(args, plan, r8, ops, unchanged, initialize):
    archive = r8["LOAD"](ARCHIVE / "development.json.gz")
    verifier = runpy.run_path(str(SCRIPTS / "verify-tdcii-v1961-d2-variance.py"))
    out = args.out
    controls = []
    by_cell = set()
    for row, panel, cal in get_panels(ops, r8, archive, "sparse_weak"):
        cell = row["cell"]
        if cell in by_cell:
            continue
        by_cell.add(cell)
        before, old = state(ops, unchanged, panel, cal, "reinit")
        after, info = state(ops, initialize, panel, cal, "reinit")
        expected = TARGETS.get(cell)
        if expected is None:
            require(r8["state_digest"](ops.src, before) == r8["state_digest"](ops.src, after),
                    "Unregistered sparse initialization changed")
        else:
            require(info["recheck_policy"] == "dominant_pair" and info["mass_gain"] == expected and
                    old["selected_output_coordinates"] == info["selected_output_coordinates"],
                    "Sparse gain or support changed unexpectedly")
            keep = ~np.r_[False, False, panel.masks["weak"]]
            require(r8["same_nonweak_bias"](r8["FIXTURE"]["checkpoint"](after),
                    r8["FIXTURE"]["checkpoint"](before), keep,
                    tuple(name for name, _ in before.model.named_parameters()).index("output_bias")),
                    "Changed parameters outside weak bias")
            poison_held(ops, r8, initialize, panel, cal, "reinit")
        controls.append(dict(cell=cell, evidence=info, held_poison_checked=expected is not None))

    fallbacks = []
    for family in ("mixed_weak", "strong"):
        row, panel, cal = next(get_panels(ops, r8, archive, family))
        require(not exact_null(ops.cfg, panel), "Guard classified a nonnull fixture as null")
        for arm in ARMS:
            orig, _ = state(ops, unchanged, panel, cal, arm)
            act, _ = state(ops, initialize, panel, cal, arm)
            require(r8["state_digest"](ops.src, orig) == r8["state_digest"](ops.src, act),
                    "Nonzero path changed")
        fallbacks.append(row["episode_id"])

    rows = []
    for row, panel, cal in get_panels(ops, r8, archive, "exact_zero"):
        require(exact_null(ops.cfg, panel), "Registered analytic null failed")
        trained = {}
        for arm in ARMS:
            st, info = state(ops, initialize, panel, cal, arm)
            require(info["common_null_delta_floor"] == .015 and
                    info["shared_floor_axes"] == (240 if arm == "reinit" else 256),
                    "Wrong shared null bias or coverage")
            validate_density(ops, panel, st, slice(0, 6))
            if not rows:
                poison_held(ops, r8, initialize, panel, cal, arm)
            replay = r8["train"](ops, panel, arm, cal, {})
            trained[arm] = replay
        rows.append(dict(episode_id=row["episode_id"], cell=row["cell"], episode_seed=row["episode_seed"],
                         paired_input_sha256=panel.fingerprint, arms=trained))
    require(len(rows) == 48, "Missing null fixture denominator")
    null_metrics = verify_safety(ops, rows, verifier)

    _, panel, cal = next(get_panels(ops, r8, archive, "exact_zero"))
    refused = {}
    p, h, m = panel.truth, panel.trace, panel.mass
    for label, slot, new, message in (
        ("isolated_trace", (h, 0), 1e-20, "disagree"),
        ("isolated_projection", (p, (0, 0, 0)), 1e-20, "disagree"),
        ("isolated_mass", (m, (0, 0)), 1e-20, "disagree"),
        ("malformed", (h, 0), float("nan"), "Invalid fit-only"),
    ):
        source, index = slot
        source[index] = new
        try:
            exact_null(ops.cfg, panel)
        except ValueError as error:
            require(message in str(error), "Unexpected hostile-fixture decision")
            refused[label] = str(error)
        else:
            raise ValueError(f"Malformed null fixture passed: {label}")
        finally:
            source[index] = 0.
    p[0, 0, 0], h[0], m[0, 0] = 1e-20, 1e-20, 1e-20
    require(not exact_null(ops.cfg, panel), "Tiny valid nonzero fit was treated as null")
    p[0, 0, 0], h[0], m[0, 0] = 0., 0., 0.
    gram_input = [plan["rng"]["root"], plan["rng"]["engineering"]]
    gram = r8["R7"]["certify"](ops.cfg, ops.rules, gram_input)
    require(gram["passed"], "Original Gram/label cap failed")
    gain_norms = {}
    for expected in TARGETS.values():
        matrix = expected * (.25 * np.eye(8) + .75 * np.full((8, 8), 1 / 8))
        observed = np.linalg.norm(matrix, 2).item()
        require(observed <= expected + 4 * np.finfo(float).eps, "Weak map exceeds analytical norm")
        gain_norms[str(expected)] = observed
    write_json(out / "gram.json", gram)
    write_json(out / "opened-null-replay.json", dict(families={"exact_zero": rows}, metrics=null_metrics))
    with TemporaryDirectory() as temp:
        scratch = Path(temp)
        cli = [sys.executable, "-B", str(Path(__file__)), "--protocol", str(args.protocol), "--out", str(scratch)]
        for mode in ("make-checkpoints", "resume-checkpoints"):
            subprocess.run([*cli, mode], check=True)
        direct = read_json(scratch / "make-checkpoints.json")
        resumed = read_json(scratch / "resume-checkpoints.json")
        require(direct["panels"] == resumed["panels"], "Nonexact step-11 restart")
    write_json(out / "engineering.json", dict(
        protocol_sha256=PIN, runner_sha256=digest(__file__), gram_sha256=digest(out / "gram.json"),
        opened_null_sha256=digest(out / "opened-null-replay.json"),
        gain_norms=gain_norms, sparse_controls=controls, unchanged_fallbacks=fallbacks,
        null_metrics=null_metrics, refusal=refused, tiny_nonzero_fell_back=True,
        restart=direct["panels"], rejected=resumed["rejected"], passed=True))


def checkpoints(args, plan, r8, ops):
    rng = np.random.default_rng(np.random.SeedSequence(
        [plan["rng"]["root"], plan["rng"]["engineering"], 137]))
    cases = (("perpendicular", (math.pi / 2, 3e-6, 0.)), ("rotated", (.49, 3e-6, 0.)),
             ("mixed", (.49, 3e-6, .04)), ("strong", (.2, 0., .04)), ("zero", (.2, 0., 0.)))
    panels, rejected = {}, []
    old_keys, old_inputs = PILOT["previous_units"](plan, r8["LOAD"])
    resume = args.stage == "resume-checkpoints"
    for case, cell in cases:
        key = int(rng.integers(0, 2**63, dtype=np.int64))
        panel, cal = ops.prepare(r8["R5"]["make_panel"](ops.src, ops.cfg, cell, key))
        require(key not in old_keys and panel.fingerprint not in old_inputs, "Reused engineering observation")
        old_keys.add(key)
        old_inputs.add(panel.fingerprint)
        arms = {}
        for arm in ARMS:
            binding = dict(protocol=PIN, runner=digest(__file__), key=key, arm=arm, panel=panel.fingerprint)
            saved = args.out / f"{case}-{arm}.pt"
            record = r8["train"](ops, panel, arm, cal, binding, saved, resume)
            require(record["guards_passed"], "Optimizer guard failed in restart check")
            arms[arm] = record
            if resume:
                for field, changed in (("key", key + 1), ("arm", "wrong"), ("panel", "wrong")):
                    try:
                        r8["train"](ops, panel, arm, cal, dict(binding, **{field: changed}), saved, True)
                    except ValueError as error:
                        require(str(error) == "Wrong R8 checkpoint binding", "Unexpected checkpoint verdict")
                        rejected.append([case, arm, field])
                    else:
                        raise ValueError("Checkpoint accepted with wrong identity")
        panels[case] = dict(key=key, fingerprint=panel.fingerprint, arms=arms)
    write_json(args.out / f"{args.stage}.json", dict(panels=panels, rejected=rejected))


def development(args, plan, r8, ops):
    e = read_json(args.out / "engineering.json")
    require(e["passed"] and e["protocol_sha256"] == PIN and e["runner_sha256"] == digest(__file__) and
            e["gram_sha256"] == digest(args.out / "gram.json") and
            e["opened_null_sha256"] == digest(args.out / "opened-null-replay.json"), "Missing engineering gate")
    require(not (args.out / "development.json.gz").exists(), "Development already completed")

    def denylist(contract, load):
        keys, inputs = PILOT["previous_units"](contract, load)
        old = read_json(contract["disjoint"]["additional_key_and_panel_manifest"])["restart"]
        for panel in (*old.values(), *e["restart"].values()):
            keys.add(panel["key"])
            inputs.add(panel["fingerprint"])
        return keys, inputs

    stage = PILOT["stage"]
    stage.__globals__.update(PIN=PIN, PHASE=PHASE, __file__=__file__, previous_units=denylist)
    stage(args, plan, r8, ops.cfg, ops)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PLAN)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("stage", choices=("engineering", "development", "make-checkpoints", "resume-checkpoints"))
    args = parser.parse_args()
    plan = lock_plan(args.protocol)
    r8, ops, unchanged, initialize = load_operations(plan)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage.endswith("checkpoints"):
        checkpoints(args, plan, r8, ops)
    elif args.stage == "engineering":
        engineering(args, plan, r8, ops, unchanged, initialize)
    else:
        development(args, plan, r8, ops)


if __name__ == "__main__":
    main()
