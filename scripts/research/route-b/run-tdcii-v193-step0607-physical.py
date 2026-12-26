#!/usr/bin/env python3
"""Run and replay fixed-target G/P delayed and direct chains for v1.9.3 06.0.7."""

import argparse
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np

from sgwb_diffusion.inference import fixed_delayed_acceptance as da
from tdcii_budget_data import archive, read, sha
from tdcii_item04_grid import independent_density
from tdcii_item05_acc_replay import IndependentACCProposal, mixing
from tdcii_item05_acc_sampler import Moves
from tdcii_item05_acc_screen import metrics
from tdcii_item05_audit import numeric_gap, require
from tdcii_item05_confirm_stats import compare
from tdcii_item05_target import Target
from tdcii_risk_physical import atomic_json
from tdcii_v193_step0607_proxy import CovarianceProxy


PROTOCOL = Path("configs/research/route-b/v193-step0607/protocol.json")
FULL_GATE = import_module("verify-tdcii-item05-formal").formal_diagnostics
LAWS = ("G", "P")
METHODS = ("direct", "delayed")
THREAD_KEYS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def registration(protocol_path):
    protocol = read(protocol_path)
    physical = protocol["physical"]
    cfg = read(physical["target_config"])
    require(all(sha(path) == digest for path, digest in protocol["pinned_sha256"].items()),
            "Frozen 06.0.7 inputs changed")
    require(all(physical[key] == cfg[key] for key in
                ("short", "formal_gates", "extension", "comparison", "acc_focus")),
            "Original pilot, production or comparison limits changed")
    require(list(physical["methods"]) == list(METHODS) and list(physical["laws"]) == list(LAWS)
            and physical["formal_checkpoint_interval"] == 1536
            and cfg["seed"] == 2612692931 and all(protocol["legacy_sampling"].values()),
            "Invalid method, law, checkpoint schedule, target or legacy custody")
    seeds = []
    streams = physical["streams"]
    require(set(streams) == {"short", "formal"}, "Register exactly two new physical phases")
    for phase in streams.values():
        require(set(phase) == set(LAWS), "Random flow missing physical law")
        for law in phase.values():
            require(set(law) == set(METHODS), "Random flow missing sampler method")
            for by_role in law.values():
                require(set(by_role) == set(da.STREAMS), "Random flow missing an acceptance stage")
                for keys in by_role.values():
                    require(len(keys) == 4 and all(type(x) is int and x > 0 for x in keys),
                            "Random flow must contain four independent positive seeds")
                    seeds.extend(keys)
    require(len(seeds) == len(set(seeds)) == 96, "Physical flow seeds are not disjoint")
    require(all(os.environ.get(name) == "1" for name in THREAD_KEYS),
            "Use the registered single-thread comparison environment")
    return protocol, physical, cfg


def load_analytical_receipts(root, protocol_path):
    """Enforce validation order using receipts from the registered analytic runners."""
    ledger = {}
    for name in ("finite-oracle.json", "continuous-oracles.json", "proxy-support.json"):
        path = root / name
        record = read(path)
        require(record["protocol_sha256"] == sha(protocol_path) and record["passed"] is True,
                f"Prerequisite receipt failed: {name}")
        ledger[name] = sha(path)
    return ledger


def load_proposal(cfg, law):
    entry = cfg["proposals"][law]
    require(sha(entry["path"]) == entry["sha256"], "Frozen proposal hash changed")
    body = read(entry["path"])
    require(body["law"] == law and body["target_seed"] == cfg["seed"]
            and body["observation_sha256"] == cfg["observation_sha256"][law],
            "Frozen proposal is registered for a different observed target")
    return body


def benchmark_scope():
    return {"device": "CPU", "machine": platform.machine(), "system": platform.system(),
            "release": platform.release(), "python": platform.python_version(),
            "numpy": np.__version__, "thread_env": {k: os.environ[k] for k in THREAD_KEYS}}


def array_hash(array):
    return sha256(np.ascontiguousarray(array, dtype="<f8").tobytes()).hexdigest()


def identity(protocol_path, cfg, target, proxy, phase, law, method, analytical):
    return {"protocol_sha256": sha(protocol_path), "target_prior_configuration_sha256":
            sha(read(protocol_path)["physical"]["target_config"]),
            "engine_sha256": sha(da.__file__),
            "full_evaluator_source_sha256": sha(sys.modules[target.__class__.__module__].__file__),
            "proposal_code_sha256": sha(sys.modules[Moves.__module__].__file__),
            "proposal_sha256": cfg["proposals"][law]["sha256"], "seed": cfg["seed"],
            "law": law, "method": method, "phase": phase,
            "observation_sha256": target.observation_sha256,
            "prior_bounds_sha256": array_hash(target.bounds),
            "prior": cfg["prior"], "absolute_normalization": "packed stable XYZ",
            "surrogate": None if proxy is None else proxy.metadata,
            "surrogate_code_sha256": None if proxy is None else sha(sys.modules[CovarianceProxy.__module__].__file__),
            "analytic_receipts_sha256": analytical, "environment": benchmark_scope()}


def assert_prefix(before, after):
    prefix = int(before["next_step"])
    for key in da.HISTORY:
        np.testing.assert_array_equal(before[key], after[key][:, :prefix],
                                      err_msg=f"Mutated prefix {key}")
    for key in ("identity_json", "starts", "start_target", "start_proxy"):
        np.testing.assert_array_equal(before[key], after[key], err_msg=f"Changed {key}")


def replay(raw, prefixes, body, cfg, law, method, keys, proxy):
    """Independently reconstruct both gates, all draws and selected density values."""
    reference = IndependentACCProposal(body, cfg["proposal"], cfg["prior_bounds"])
    n_steps = int(raw["next_step"])
    delayed = method == "delayed"
    states = np.concatenate((raw["starts"][:, None], raw["eta"][:, :-1]), axis=1)
    previous_target = np.column_stack((raw["start_target"], raw["target"][:, :-1]))
    previous_proxy = np.column_stack((raw["start_proxy"], raw["proxy"][:, :-1]))
    original = raw["proposal_eta"]
    physical = reference.transform(original)
    inside = np.all((physical > reference.lower) & (physical < reference.upper), axis=-1)
    np.testing.assert_array_equal(raw["inside"], inside)
    finite_proxy = np.isfinite(raw["proposal_proxy"])
    np.testing.assert_array_equal(finite_proxy, inside if delayed else np.zeros_like(inside))
    branch = raw["branch"]
    rebuilt = reference.ratios(states, original, branch)
    np.testing.assert_array_equal(np.isfinite(rebuilt), np.isfinite(raw["log_q_ratio"]))
    finite_q = np.isfinite(rebuilt)
    q_error = numeric_gap(rebuilt[finite_q], raw["log_q_ratio"][finite_q], "Hastings ratio", 1e-8)
    # Re-evaluate transition decisions from independent state bookkeeping and stored log terms.
    delta_proxy = np.zeros_like(previous_target)
    first = inside.copy()
    if delayed:
        delta_proxy[inside] = raw["proposal_proxy"][inside] - previous_proxy[inside]
        first[inside] = raw["log_u1"][inside] <= np.minimum(
            0, delta_proxy[inside] + raw["log_q_ratio"][inside])
    np.testing.assert_array_equal(first, raw["stage_one"])
    np.testing.assert_array_equal(first, np.isfinite(raw["proposal_target"]))
    second = np.zeros_like(first)
    correction = -delta_proxy if delayed else raw["log_q_ratio"]
    log_second = raw["proposal_target"][first] - previous_target[first] + correction[first]
    second[first] = raw["log_u2"][first] <= np.minimum(0, log_second)
    np.testing.assert_array_equal(second, raw["accepted"])
    np.testing.assert_array_equal(raw["eta"], np.where(second[..., None], original, states))
    np.testing.assert_array_equal(raw["target"], np.where(second, raw["proposal_target"], previous_target))
    np.testing.assert_array_equal(raw["proxy"], np.where(second, raw["proposal_proxy"], previous_proxy))

    frames = {}
    max_proposal_error = 0.
    witness = set()
    for frame in (*prefixes, raw):
        count = int(frame["next_step"])
        if count != n_steps:
            assert_prefix(frame, raw)
        expected = {
            "proposed": 4 * count,
            "prior_rejections": 4 * count - int(inside[:, :count].sum()),
            "proxy_initial_calls": 4 if delayed else 0,
            "proxy_proposal_calls": int(inside[:, :count].sum()) if delayed else 0,
            "full_initial_calls": 4,
            "full_proposal_calls": int(first[:, :count].sum()),
            "stage_one_passes": int(first[:, :count].sum()),
            "stage_one_rejections": int(inside[:, :count].sum() - first[:, :count].sum()),
            "stage_two_rejections": int(first[:, :count].sum() - second[:, :count].sum()),
            "accepted": int(second[:, :count].sum()),
        }
        require(expected == json.loads(frame["counts_json"].item()), "Cumulative call ledger changed")
        frames[count] = {key: json.loads(frame[f"{key}_rng_json"].item()) for key in da.STREAMS}
        witness.update((chain, count - 1) for chain in range(4))

    for chain in range(4):
        generators = {key: np.random.Generator(np.random.PCG64(seeds[chain])) for key, seeds in keys.items()}
        # Check the numerical uniforms independently; restore stream states at every checkpoint.
        for key, field in (("stage1", "log_u1"), ("stage2", "log_u2")):
            generator = generators[key]
            previous = 0
            for length, frame in sorted(frames.items()):
                uniforms = np.log1p(-generator.random(length - previous))
                np.testing.assert_array_equal(uniforms, raw[field][chain, previous:length])
                require(generator.bit_generator.state == frame[key][chain], f"{key} RNG state changed")
                previous = length
        proposal_rng = generators["proposal"]
        for step in range(n_steps):
            selected, candidate = reference.draw(states[chain, step], proposal_rng)
            require(selected == branch[chain, step], f"Proposal branch changed at {chain}/{step}")
            max_proposal_error = max(max_proposal_error, float(np.max(np.abs(candidate - original[chain, step]))))
            if step + 1 in frames:
                require(proposal_rng.bit_generator.state == frames[step + 1]["proposal"][chain],
                        "Proposal RNG state changed")
        for kind in range(7):
            seen = np.flatnonzero((branch[chain] == kind) & first[chain])
            if seen.size:
                witness.add((chain, int(seen[0])))
        witness.add((chain, 0))
    require(max_proposal_error <= 1e-8, "Replay proposal displacement too large")

    parent = archive(Path(cfg["observation_path"]))
    y = parent["obs"][cfg["observation_center"], cfg["observation_pair"], LAWS.index(law)][None]
    oracle = independent_density()
    model_index = 1 + list(parent["seeds"]).index(cfg["seed"])

    def score(eta):
        chart = reference.transform(eta)
        prior = -np.sum(np.logaddexp(0., eta) + np.logaddexp(0., -eta), axis=-1)
        return prior + np.array([oracle.at(theta, y)[0, model_index] for theta in chart])

    slots = sorted(witness)
    used = sorted((c, i) for c, i in witness if first[c, i])
    selected = tuple(np.asarray(slots).T)
    candidates = tuple(np.asarray(used).T)
    density_errors = [
        numeric_gap(score(raw["starts"]), raw["start_target"], "Start target", 1e-7),
        numeric_gap(score(raw["eta"][selected]), raw["target"][selected], "Retained target", 1e-7),
        numeric_gap(score(original[candidates]), raw["proposal_target"][candidates], "Evaluated target", 1e-7),
    ]
    proxy_error = None
    if delayed:
        surrogate = sorted((c, i) for c, i in witness if inside[c, i])
        at = tuple(np.asarray(surrogate).T)
        proxy_error = max(
            numeric_gap(proxy.values(raw["starts"]), raw["start_proxy"], "Start proxy", 1e-7),
            numeric_gap(proxy.values(raw["eta"][selected]), raw["proxy"][selected], "Retained proxy", 1e-7),
            numeric_gap(proxy.values(original[at]), raw["proposal_proxy"][at], "Evaluated proxy", 1e-7),
        )
    return {"passed": True, "all_transitions": int(branch.size),
            "exact_registered_rng_states": 12 * len(frames),
            "final_step": n_steps, "absolute_target_error_max_nat": max(density_errors),
            "absolute_proxy_error_max_nat": proxy_error, "independent_hastings_error_max_nat": q_error,
            "proposal_error_max": max_proposal_error, "retained_witnesses": len(slots),
            "target_proposal_witnesses": len(used), "engine_counters_reconciled": True}


def count_report(raw):
    raw_counts = json.loads(raw["counts_json"].item())
    inside, passes, accepted = (int(raw[key].sum()) for key in ("inside", "stage_one", "accepted"))
    return {**raw_counts, "valid_proposals": inside,
            "stage_one_rate_given_inside": passes / inside if inside else None,
            "stage_two_rate_given_stage_one": accepted / passes if passes else None,
            "movement_rate": accepted / raw["accepted"].size,
            "by_chain": [{"proposal_count": raw["inside"].shape[1],
                          "supported": int(raw["inside"][c].sum()),
                          "stage1": int(raw["stage_one"][c].sum()),
                          "accepted": int(raw["accepted"][c].sum())} for c in range(4)]}


def run_segment(directory, name, step, call, restart=None):
    """Retain a chain checkpoint plus separately measured write time."""
    path = directory / f"{name}.npz"
    prior = path.parent / f"{restart}.npz" if restart else None
    receipt_path = path.with_suffix(".json")
    if path.exists():
        record = read(receipt_path)
        require(sha(path) == record["sha256"], "Existing checkpoint bytes changed")
        raw = archive(path)
    else:
        raw = call(step, path, prior)
        record = {"sha256": sha(path), "step": step,
                  "prefix_sha256": sha(prior) if prior else None,
                  "write_seconds": float(raw["checkpoint_write_seconds"])}
        atomic_json(receipt_path, record)
    require(int(raw["next_step"]) == step == record["step"]
            and record["prefix_sha256"] == (sha(prior) if prior else None),
            "Checkpoint step or input-prefix hash changed")
    return raw, record


def sample_run(root, protocol_path, protocol, cfg, physical, law, method, phase, extend):
    spec = root / "physical" / phase / law / method
    spec.mkdir(parents=True, exist_ok=True)
    mode = physical["streams"][phase][law][method]
    # Prepare only the selected algorithm; retain the one-off surrogate setup cost.
    analytic = load_analytical_receipts(root, protocol_path)
    setup_start = perf_counter()
    target = Target(cfg, law)
    body = load_proposal(cfg, law)
    proposal = Moves(body, cfg["proposal"])
    proxy = CovarianceProxy(target, physical["proxy"]) if method == "delayed" else None
    init_seconds = perf_counter() - setup_start
    binding = identity(protocol_path, cfg, target, proxy, phase, law, method, analytic)
    register = spec / "registration.json"
    expected = {**binding, "seed_keys": mode}
    if register.exists():
        require(read(register) == expected, "Requested continuation is outside the frozen registration")
    else:
        require(not extend and not list(spec.glob("*.npz")), "Run lacks its initial registration")
        atomic_json(register, expected)

    def call(steps, destination, previous):
        return da.sample_fixed(
            target.values, None if proxy is None else proxy.values,
            target.valid, proposal.draw, np.asarray(body["start_logits"], dtype=float),
            mode, steps, binding, destination, restart=previous,
        )

    timing_setup = spec / "setup.json"
    if not timing_setup.exists():
        atomic_json(timing_setup, {"setup_seconds": init_seconds,
                                  "proxy_build_seconds": 0. if proxy is None else proxy.build_seconds})

    if phase == "short":
        short = physical["short"]
        terminal = short["steps"]
        full, complete = run_segment(spec, "continuous", terminal, call)
        prefix, split = run_segment(spec, "step-00137", short["split"], call)
        resumed, recovery = run_segment(spec, "resumed", terminal, call, "step-00137")
        exact = da.assert_exact_restart(full, resumed)
        detail = replay(full, [prefix], body, cfg, law, method, mode, proxy)
        theta = target.theta(full["eta"])
        stats = mixing(theta, full["branch"], full["accepted"], short)
        stress = metrics({**full, "theta": theta}, law, short["discard"], cfg["prior_bounds"])
        result = {"passed": bool(exact and stats["passed"]), "exact_checkpoint_recovery": exact,
                  "mixing": stats, "stress": stress, "replay": detail,
                  "calls": count_report(full), "checkpoint_index": {"continuous": complete,
                  "step-00137": split, "resumed": recovery}}
    else:
        limits = physical["formal_gates"]
        increment = physical["formal_checkpoint_interval"]
        first = limits["first_steps"]
        final = limits["limit_steps"] if extend else first
        if extend:
            prior = read(spec / "first-budget-verification.json")
            check = spec / f"step-{first:05d}.npz"
            require(prior["protocol_sha256"] == sha(protocol_path)
                    and prior["extend_eligible"] and not prior["passed"]
                    and prior["replay"]["passed"] and all(prior["formal"]["extension_gates"].values())
                    and sha(check) == prior["checkpoint_index"][f"step-{first:05d}"]["sha256"],
                    "Continuation requires independently verified original extension criteria")
        for candidate_law in LAWS:
            for candidate_method in METHODS:
                receipt = root / "physical" / "short" / candidate_law / candidate_method / "short-verification.json"
                previous = read(receipt)
                require(previous["protocol_sha256"] == sha(protocol_path) and previous["passed"]
                        and previous["exact_checkpoint_recovery"] and previous["replay"]["passed"],
                        "All four pilot quartets must pass before opening formal streams")
        details, frames = {}, []
        prior_name = None
        for n in range(increment, final + 1, increment):
            name = f"step-{n:05d}"
            frame, rec = run_segment(spec, name, n, call, prior_name)
            frames.append(frame)
            details[name] = rec
            prior_name = name
            print(f"{law} {method} formal {n}/{final} per chain", flush=True)
        full = frames[-1]
        detail = replay(full, frames[:-1], body, cfg, law, method, mode, proxy)
        timing = json.loads(full["timing_json"].item())
        net = timing["wall_seconds"]
        elapsed = (net + timing["restart_read_seconds"]
                   + sum(row["write_seconds"] for row in details.values())
                   + read(timing_setup)["setup_seconds"])
        stats = {**full, "theta": target.theta(full["eta"]), "wall_seconds": np.array(elapsed)}
        report = FULL_GATE(stats, cfg, cfg)
        acc = metrics(stats, law, limits["discard"], cfg["prior_bounds"])
        accuracy = acc["accuracy"]
        focus = accuracy["acc_05_ess"] if law == "G" else accuracy["acc_025_mcse"]
        ok = focus is not None and (focus >= 200 if law == "G" else 0 < focus <= cfg["acc_focus"]["p_mcse_cap"])
        short_stats = {**physical["short"], "discard": limits["discard"],
                       "min_crossings": limits["region_crossings_per_chain"]}
        extended_detail = mixing(stats["theta"], stats["branch"], stats["accepted"], short_stats, limits)
        require(report["gates"] == extended_detail["formal_gates_descriptive"],
                "Adding seventh branch changed inherited diagnosis")
        minimum = report["extrema"]["tail"]["value"]
        result = {"passed": bool(report["passed"] and report["finite_parameter_mean_mcse"] and ok),
                  "extend_eligible": bool(report["extend_eligible"]), "formal": report,
                  "acc_precision_passed": bool(ok), "acc_focus": acc,
                  "diagnostic_branches": extended_detail["branches"], "replay": detail,
                  "saved_steps": final, "retained_per_chain": final - limits["discard"],
                  "calls": count_report(full), "checkpoint_index": details,
                  "timing_seconds": {**timing, "algorithm_total_including_setup_and_io": elapsed,
                                     "checkpoint_write_total": sum(row["write_seconds"] for row in details.values()),
                                     **read(timing_setup)},
                  "worst_tail_ess_per_hour": minimum / elapsed * 3600 if minimum is not None else None}
    result.update(method=method, law=law, phase=phase, protocol_sha256=sha(protocol_path), identity=binding,
                  registration_sha256=sha(register), legacy_sampling=protocol["legacy_sampling"])
    label = "short-verification" if phase == "short" else ("extended-verification" if extend else
                                                          "first-budget-verification")
    atomic_json(spec / f"{label}.json", result)
    return result


def compare_formal(root, protocol_path, protocol, cfg, physical):
    results = {}
    for law in LAWS:
        fits, post = {}, {}
        for method in METHODS:
            directory = root / "physical" / "formal" / law / method
            extended = directory / "extended-verification.json"
            record = read(extended if extended.exists() else directory / "first-budget-verification.json")
            require(record["protocol_sha256"] == sha(protocol_path) and record["replay"]["passed"]
                    and record["registration_sha256"] == sha(directory / "registration.json"),
                    "Missing independent production replay")
            end = f"step-{record['saved_steps']:05d}"
            chain = directory / f"{end}.npz"
            require(sha(chain) == record["checkpoint_index"][end]["sha256"],
                    "Formal endpoint changed")
            from scipy.special import expit
            bounds = np.asarray(cfg["prior_bounds"])
            eta = archive(chain)["eta"][:, physical["formal_gates"]["discard"]:]
            post[method] = bounds[:, 0] + np.ptp(bounds, axis=1) * expit(eta)
            fits[method] = record
        equivalent = compare(post["direct"], post["delayed"], physical["comparison"])
        direct, delayed = (fits[method] for method in METHODS)
        de, dl = direct["worst_tail_ess_per_hour"], delayed["worst_tail_ess_per_hour"]
        ratio = dl / de if de and dl else None
        same_device = direct["identity"]["environment"] == delayed["identity"]["environment"]
        same_target = all(direct["identity"][k] == delayed["identity"][k] for k in
                          ("observation_sha256", "prior_bounds_sha256", "target_prior_configuration_sha256",
                           "seed", "full_evaluator_source_sha256", "proposal_sha256", "absolute_normalization"))
        require(same_device and same_target, "Methods did not use the same device and full target")
        require(equivalent["count"] == 38, "Lost registered comparison endpoints")
        all_passed = all(f["passed"] for f in fits.values())
        results[law] = {"all_chains_passed": all_passed,
                        "fit_chain_end_sha256": {m: fits[m]["checkpoint_index"][
                            f"step-{fits[m]['saved_steps']:05d}"]["sha256"] for m in METHODS},
                        "same_target_and_hardware": True, "compared_38_coordinates": equivalent,
                        "worst_tail_ess_per_hour": {"direct": de, "delayed": dl},
                        "delayed_over_direct_tail_efficiency": ratio,
                        "choose_delayed": bool(all_passed and equivalent["passed"] and ratio and ratio > 1.),
                        "method_choices_if_inconclusive": "direct MH"}
    select_delayed = all(row["choose_delayed"] for row in results.values())
    result = {"protocol_sha256": sha(protocol_path), "paired_endpoints_required": 76, "laws": results,
              "higher_efficiency_with_agreement": select_delayed,
              "registered_follow_on_sampler": "delayed" if select_delayed else "direct",
              "legacy_sampling": protocol["legacy_sampling"]}
    atomic_json(root / "physical" / "comparisons.json", result)
    return result


def main():
    from matplotlib.style import core  # Load styles before ArviZ 0.21.

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--phase", choices=("short", "formal", "compare"), required=True)
    parser.add_argument("--law", choices=LAWS)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--extend", action="store_true")
    args = parser.parse_args()
    protocol, physical, cfg = registration(args.protocol)
    if args.phase == "compare":
        require(args.law is None and args.method is None and not args.extend,
                "Formal comparison always uses all four registered quartets")
        result = compare_formal(args.root, args.protocol, protocol, cfg, physical)
        print(json.dumps({"registered_follow_on_sampler": result["registered_follow_on_sampler"]}))
    else:
        require(args.law in LAWS and args.method in METHODS and (not args.extend or args.phase == "formal"),
                "Choose one frozen law and method; only a formal run may extend")
        result = sample_run(args.root, args.protocol, protocol, cfg, physical,
                            args.law, args.method, args.phase, args.extend)
        print(json.dumps({"law": args.law, "method": args.method, "phase": args.phase,
                          "passed": result["passed"], "extend_eligible": result.get("extend_eligible")}))


if __name__ == "__main__":
    main()
