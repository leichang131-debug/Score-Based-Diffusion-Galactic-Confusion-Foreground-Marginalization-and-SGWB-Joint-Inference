"""Run the January D2 fit-only initializer comparison on the fixed synthetic grid."""

import argparse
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
PLAN = Path("configs/research/route-b/v1961-jan04-07/d2/protocol.json")
ARCHIVE = Path("results/research/route-b/v1961-d2-variance-pilot/d2")
PHASE = "jan04_synthetic_development"
ARMS = ("baseline", "uniform", "reinit")
TARGETS = ("1.57079632679|3e-06|0", "0.49|3e-06|0")


def load_operations(plan):
    r8 = runpy.run_path(str(SCRIPTS / "run-tdcii-v1961-d2-round8.py"))
    original = r8["initialize"]
    cfg = r8["R6"]["bindings"]["inputs"]()
    previous = read_json(r8["PRIOR"])
    spec = read_json(plan["original_d2_protocol"])
    require(cfg["d2"]["lambda"] == .5 and cfg["adam"]["updates"] == 24 and
            cfg["adam"]["interrupt_after"] == 11, "Changed density or optimizer budget")
    ops = r8["Operations"](r8["R5"]["sources"](), cfg, previous["loss"], spec)

    def initialize(src, settings, panel, calibration, arm, rules):
        state, original_info = original(src, settings, panel, calibration, arm, rules)
        if arm != "reinit":
            return state, original_info
        evidence = dict(original_info, jan04_policy="inherited")
        new = plan["specific_initializer"]
        weak, strong = panel.masks["weak"], panel.masks["strong"]
        if not (not strong.any() and "use_original" not in original_info):
            return state, evidence
        fit_h = original_info["fit_H"]
        h_radius = calibration["blocks"]["weak"]["fit_H_radius"]
        if not (new["minimum_fit_H"] < fit_h - h_radius and
                fit_h + h_radius < new["upper_fit_H"]):
            return state, evidence
        gram = panel.gram.numpy()
        labels = panel.truth[:settings["training"]["fit_centers_per_episode"]].flatten(1).numpy()
        g = gram[np.ix_(weak, weak)]
        n = g.shape[0] // 2
        pairs = np.arange(n)
        permitted = np.eye(2 * n, dtype=bool)
        permitted[pairs, n + pairs] = True
        permitted[n + pairs, pairs] = True
        require(not gram[np.ix_(weak, ~weak)].any() and not g[~permitted].any(),
                "Uncertified initializer Gram support")
        leakage = g[pairs, pairs + n]
        if np.max(leakage) > new["maximum_pairwise_leakage"]:
            return state, dict(evidence, fallback="pair_overlap")
        mu = np.array([math.fsum(col) / len(labels) for col in labels[:, weak].T])
        comparison_radius = settings["gram"]["weak_relative_radius"] * max(
            settings["gram"]["abs_limit"], settings["gram"]["relative_limit"] * np.linalg.norm(labels))
        # Difference of the two projections acts along the difference of the atoms.
        pair_uncertainty = np.sqrt(g[pairs, pairs] + g[pairs+n, pairs+n] - 2 * leakage) * comparison_radius
        pair_uncertainty += 64 * np.finfo(float).eps * np.maximum(abs(mu[pairs]), abs(mu[pairs+n]))
        gap = mu[pairs] - mu[pairs + n]
        if np.any(np.abs(gap) <= pair_uncertainty):
            return state, dict(evidence, fallback="ambiguous_support")
        select = pairs + n * (gap < 0)
        active_gram = g[np.ix_(select, select)]
        diagonal = active_gram.diagonal()
        require(not (active_gram - np.diag(diagonal)).any() and
                np.max(np.abs(diagonal - 1)) <= 32 * np.finfo(float).eps,
                "Active initializer atoms must be disjoint and unit-normalized")
        fitted = mu[select] / diagonal
        share = new["empirical_fraction"]
        centers = (share * fitted + (1 - share) * fitted.mean()) * new["fitted_mass_fraction"]
        cap = r8["bounds"](settings)
        mass = np.full(2 * n, rules["mass_floor"])
        mass[select] = np.clip(centers, rules["mass_floor"], cap * rules["probability_upper"])
        p = mass / cap
        bias = np.log(p) - np.log1p(-p)
        require(np.isfinite(bias).all() and np.all((0 < mass) & (mass < cap)),
                "Initializer violates strict density support")
        idx = np.flatnonzero(weak) + 2
        with torch.no_grad():
            state.model.output_bias[idx] = torch.from_numpy(bias)
            state.ema["output_bias"][idx] = torch.from_numpy(bias)
        return state, dict(evidence, jan04_policy="dominant_pair_shrink",
                           selected_output_coordinates=idx[select].tolist(),
                           minimum_dominance_margin=float(np.min(np.abs(gap) - pair_uncertainty)),
                           certified_source_radius=float(comparison_radius),
                           certified_map_slope=float(new["fitted_mass_fraction"] / np.sqrt(diagonal.min())),
                           target_mass_total=float(mass.sum()),
                           target_mass_max=float(mass.max()),
                           target_fit_score=r8["fit_score"](src, settings, panel, state))

    r8["train"].__globals__["initialize"] = initialize
    return r8, ops, original, initialize


def lock_plan(protocol):
    contract = read_json(protocol)
    require(contract["schema"] == "tdcii-v1961-jan04-07-d2-v1", "Wrong D2 scope")
    require(contract["arms"] == list(ARMS) and not contract["sizing"]["independent_confirmation_authorized"]
            and not contract["restrictions"]["synthetic_confirmation_opened"], "Unapproved run phase")
    for path, expected in contract["inputs_sha256"].items():
        require(digest(path) == expected, f"Changed frozen input: {path}")
    old = read_json("configs/research/route-b/v1961-d2-variance-pilot/protocol.json")
    require(contract["acceptance"] == old["acceptance"] and contract["roster"] == old["roster"] and
            contract["restrictions"] == old["restrictions"], "Original acceptance or budget changed")
    for name, value in old["sizing"].items():
        require(contract["sizing"][name] == value, f"Original sizing changed: {name}")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    return contract


def engineering(args, plan, r8, ops, original, initialize):
    prev = r8["LOAD"](ARCHIVE / "development.json.gz")
    rows = []
    # The two named adverse cells and the third original geometry.
    for label in (*TARGETS, "0.2|3e-06|0"):
        old = next(row for row in prev["families"]["sparse_weak"] if row["cell"] == label)
        cell, = [
            cell for cell in r8["R5"]["sources"]()["r3"]["cells"](
                "sparse_weak", ops.cfg["training"])
            if "|".join(f"{x:.12g}" for x in cell) == label
        ]
        panel, cal = ops.prepare(r8["R5"]["make_panel"](ops.src, ops.cfg, cell, old["episode_seed"]))
        require(panel.fingerprint == old["paired_input_sha256"], "Archive fingerprint changed")
        match = ops.coefficients("reinit", cal)
        before, _ = original(ops.src, ops.cfg, panel, match, "reinit", ops.spec["initialization"])
        after, report = initialize(ops.src, ops.cfg, panel, match, "reinit", ops.spec["initialization"])
        require(report["jan04_policy"] == ("dominant_pair_shrink" if label in TARGETS else "inherited"),
                "Unanticipated active-pair branch")
        altered = np.r_[False, False, panel.masks["weak"]]
        same_nonweak = r8["same_nonweak_bias"](
            r8["FIXTURE"]["checkpoint"](after), r8["FIXTURE"]["checkpoint"](before), ~altered,
            tuple(name for name, _ in before.model.named_parameters()).index("output_bias"))
        require(same_nonweak, "Out-of-block initializer write")
        # Changing all held labels, true masses and features cannot change initialized weights.
        held = panel.readout
        held_truth, held_mass, held_features = panel.truth[held].clone(), panel.mass[held].copy(), panel.features[held].clone()
        panel.truth[held] = -25
        panel.mass[held] = 99
        panel.features[held] = -25
        swapped, alternate = initialize(ops.src, ops.cfg, panel, match, "reinit", ops.spec["initialization"])
        panel.truth[held] = held_truth
        panel.mass[held] = held_mass
        panel.features[held] = held_features
        require(report == alternate and r8["state_digest"](ops.src, after) == r8["state_digest"](ops.src, swapped),
                "Held data leaked into initializer")
        rows.append(dict(cell=label, frozen_archive=old["episode_id"], evidence=report,
                         held_rows_independent=True, out_of_block_unchanged=same_nonweak))

    seed = [plan["rng"]["root"], plan["rng"]["engineering"]]
    gram = r8["R7"]["certify"](ops.cfg, ops.rules, seed)
    require(gram["passed"], "Original Gram evidence failed")
    # Independent pointwise check of the linear initializer perturbation bound.
    # The active atoms are orthonormal, and the equal-mass averaging projection
    # has eigenvalues 1 and 0. Mixing it with identity and clipping cannot
    # increase the mass norm. Check adversarial common and contrast directions.
    new = plan["specific_initializer"]
    scale, share = new["fitted_mass_fraction"], new["empirical_fraction"]
    slope = scale * (share * np.eye(8) + (1 - share) * np.full((8, 8), 1 / 8))
    op_norm = float(np.linalg.norm(slope, 2))
    require(op_norm <= np.nextafter(scale, np.inf), "Initializer perturbation exceeds certified slope")
    gram_report = args.out / "gram.json"
    write_json(gram_report, gram)
    with TemporaryDirectory() as directory:
        folder = Path(directory)
        common = [sys.executable, "-B", str(Path(__file__)), "--protocol", str(args.protocol),
                  "--out", str(folder)]
        for mode in ("make-checkpoints", "resume-checkpoints"):
            subprocess.run([*common, mode], check=True)
        direct = read_json(folder / "make-checkpoints.json")
        resumed = read_json(folder / "resume-checkpoints.json")
        require(direct["panels"] == resumed["panels"], "Fresh process restart mismatch")
    out = dict(protocol_sha256=digest(args.protocol), runner_sha256=digest(__file__),
               gram_sha256=digest(gram_report), gram_passed=gram["passed"], known=rows,
               perturbation=dict(op_norm=op_norm, analytic_upper=scale),
               restart=direct["panels"], rejected=resumed["rejected"], passed=True)
    write_json(args.out / "engineering.json", out)


def checkpoints(args, plan, r8, ops):
    rng = np.random.default_rng(np.random.SeedSequence(
        [plan["rng"]["root"], plan["rng"]["engineering"], 137]))
    panels, rejected = {}, []
    resumed = args.stage == "resume-checkpoints"
    for case, cell in (("perpendicular", (math.pi / 2, 3e-6, 0.)), ("rotated", (.49, 3e-6, 0.)),
                       ("mixed", (.49, 3e-6, .04)), ("strong", (.2, 0., .04)), ("zero", (.2, 0., 0.))):
        key = int(rng.integers(0, 2**63, dtype=np.int64))
        panel, cal = ops.prepare(r8["R5"]["make_panel"](ops.src, ops.cfg, cell, key))
        arms = {}
        for arm in ARMS:
            binding = dict(protocol=digest(args.protocol), runner=digest(__file__),
                           key=key, arm=arm, panel=panel.fingerprint)
            saved = args.out / f"{case}-{arm}.pt"
            result = r8["train"](ops, panel, arm, cal, binding, saved, resumed)
            require(result["guards_passed"], "Adam/EMA guard failed on checkpoint fixture")
            arms[arm] = result
            if resumed:
                for field, new in (("key", key + 1), ("arm", "other")):
                    try:
                        r8["train"](ops, panel, arm, cal, dict(binding, **{field: new}), saved, True)
                    except ValueError as exc:
                        require(str(exc) == "Wrong R8 checkpoint binding", "Wrong refusal")
                        rejected.append([case, arm, field])
                    else:
                        raise ValueError("Accepted checkpoint with wrong identity")
        panels[case] = dict(key=key, fingerprint=panel.fingerprint, arms=arms)
    write_json(args.out / f"{args.stage}.json", dict(panels=panels, rejected=rejected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PLAN)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("stage", choices=("engineering", "development", "make-checkpoints", "resume-checkpoints"))
    args = parser.parse_args()
    plan = lock_plan(args.protocol)
    r8, ops, original, initialize = load_operations(plan)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage.endswith("checkpoints"):
        checkpoints(args, plan, r8, ops)
        return
    if args.stage == "engineering":
        engineering(args, plan, r8, ops, original, initialize)
        return
    evidence = read_json(args.out / "engineering.json")
    require(evidence["passed"] and evidence["runner_sha256"] == digest(__file__) and
            evidence["protocol_sha256"] == digest(args.protocol) and
            evidence["gram_sha256"] == digest(args.out / "gram.json"), "Missing verified engineering")
    require(not (args.out / "development.json.gz").exists(), "Development already completed")
    pilot = runpy.run_path(str(SCRIPTS / "run-tdcii-v1961-d2-variance-pilot.py"))
    stage = pilot["stage"]
    stage.__globals__.update(PIN=digest(args.protocol), PHASE=PHASE, __file__=__file__)
    stage(args, plan, r8, ops.cfg, ops)


if __name__ == "__main__":
    main()
