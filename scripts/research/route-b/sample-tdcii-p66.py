#!/usr/bin/env python3
"""Run and audit direct MH on a qualified P6.6 target."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from scipy.special import expit, gammaln, logsumexp

from sgwb_diffusion.inference.p66_evidence import require_receipt, run_streams

M = runpy.run_path(str(Path(__file__).with_name("run-tdcii-p6-mixing.py")))
P = runpy.run_path(str(Path(__file__).with_name("prepare-tdcii-p66.py")))
R5 = runpy.run_path(str(Path(__file__).with_name("run-tdcii-p6-independent-confirmation.py")))
ROOT = P["ROOT"]
SETTINGS = P["PLAN"].with_name("tdcii-p66-sampling.json")
digest = P["digest"]
write = P["S"]["write"]


class Density:
    def __init__(self, posterior, bounds, pool=None):
        self.posterior = posterior
        self.lower, self.upper = np.asarray(bounds).T
        self.calls = {"full": 0, "prior_boundary": 0}
        self.map = map if pool is None else pool.map

    def transform(self, z):
        return self.lower + (self.upper - self.lower) * expit(z)

    def evaluate(self, points):
        self.calls["full"] += len(points)
        values = np.asarray(list(self.map(self.posterior, points)))
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite in-support target")
        return values


def candidates(q, proposal, rngs, local, bank):
    if bank is None:
        return M["draw_transition_candidates"](q, proposal, rngs, *local)
    probability, axes, factor = local
    result = q.copy()
    branch = np.array([rng.random() < probability for rng in rngs])
    for i, rng in enumerate(rngs):
        if not branch[i]:
            result[i] = proposal.draw(rng, 1)[0]
        elif rng.random() < .75:
            a, b = rng.integers(len(bank), size=2)
            # Ordered pairs are equiprobable in both directions.
            result[i] += .8 * (bank[a] - bank[b])
            result[i, axes] += .03 * (factor @ rng.standard_normal(len(axes)))
        else:
            result[i, axes] += factor @ rng.standard_normal(len(axes))
    return result, branch


def slice_transition(p, proposal, rngs, q, values, logq, local):
    """Mix independence MH with a reversible directional slice update."""
    probability, axes, factor = local
    branch = np.array([rng.random() < probability for rng in rngs])
    actions = np.zeros(len(q), dtype=np.uint8)
    for i, rng in enumerate(rngs):
        if not branch[i]:
            cand = proposal.draw(rng, 1)
            actions[i] = M["batch_transition"](
                p, proposal, [rng], q[i:i+1], values[i:i+1], None, logq[i:i+1], cand, np.zeros(1, dtype=bool)
            )[0]
            continue
        direction = factor @ rng.standard_normal(len(axes))
        height = values[i] - rng.exponential()

        def evaluate(offset):
            point = q[i].copy()
            point[axes] += offset * direction
            theta = p.transform(point)
            if not np.all((theta > p.lower) & (theta < p.upper)):
                p.calls["prior_boundary"] += 1
                return point, -np.inf
            return point, p.evaluate(point[None])[0]

        left = -rng.random()
        right = left + 1.
        left_steps = rng.integers(16)
        right_steps = 15 - left_steps
        for _ in range(left_steps):
            if evaluate(left)[1] <= height:
                break
            left -= 1.
        for _ in range(right_steps):
            if evaluate(right)[1] <= height:
                break
            right += 1.
        for _ in range(1024):
            offset = rng.uniform(left, right)
            point, value = evaluate(offset)
            if value >= height:
                q[i], values[i], logq[i] = point, value, proposal.logpdf(point)
                actions[i] = 2
                break
            if offset < 0:
                left = offset
            else:
                right = offset
        else:
            raise RuntimeError("Directional slice failed to find a point at the sampled height")
    return actions, branch


class ConditionalProposal:
    """Condition the frozen multivariate Student-t mixture on the retained axes."""

    def __init__(self, proposal, axes):
        self.axes = np.asarray(axes)
        self.fixed = np.setdiff1d(np.arange(10), axes)
        self.weights = np.log(proposal.weights)
        self.df = np.array([model.df for model in proposal.models])
        means = np.array([model.loc for model in proposal.models])
        shapes = np.array([model.shape for model in proposal.models])
        fixed_cov = shapes[:, self.fixed][:, :, self.fixed]
        cross = shapes[:, self.axes][:, :, self.fixed]
        self.fixed_inv = np.linalg.inv(fixed_cov)
        self.fixed_mean = means[:, self.fixed]
        self.block_mean = means[:, self.axes]
        self.regression = cross @ self.fixed_inv
        covariance = shapes[:, self.axes][:, :, self.axes] - self.regression @ cross.swapaxes(1, 2)
        covariance = (covariance + covariance.swapaxes(1, 2)) / 2
        self.root = np.linalg.cholesky(covariance)
        self.inverse = np.linalg.inv(covariance)
        self.block_logdet = np.linalg.slogdet(covariance)[1]
        self.fixed_logdet = np.linalg.slogdet(fixed_cov)[1]

    @staticmethod
    def log_kernel(mahalanobis, logdet, df, size):
        return (gammaln((df + size) / 2) - gammaln(df / 2)
                - (size * np.log(df * np.pi) + logdet) / 2
                - (df + size) / 2 * np.log1p(mahalanobis / df))

    def draw(self, point, rng):
        delta = point[self.fixed] - self.fixed_mean
        squared = np.einsum("ki,kij,kj->k", delta, self.fixed_inv, delta)
        logweights = self.weights + self.log_kernel(squared, self.fixed_logdet, self.df, len(self.fixed))
        logweights -= logsumexp(logweights)
        df = self.df + len(self.fixed)
        scale = (self.df + squared) / df
        location = self.block_mean + np.einsum("kij,kj->ki", self.regression, delta)
        logdet = self.block_logdet + len(self.axes) * np.log(scale)
        component = rng.choice(len(df), p=np.exp(logweights))
        new = (location[component] + self.root[component] @ rng.standard_normal(len(self.axes))
               * np.sqrt(scale[component] * df[component] / rng.chisquare(df[component])))

        def logpdf(block):
            offset = block - location
            mahalanobis = np.einsum("ki,kij,kj->k", offset, self.inverse, offset) / scale
            return logsumexp(logweights + self.log_kernel(mahalanobis, logdet, df, len(self.axes)))

        result = point.copy()
        result[self.axes] = new
        return result, logpdf(point[self.axes]) - logpdf(new)


def conditional_transition(p, proposal, block, rngs, q, values, logq, probability):
    branch = np.array([rng.random() < probability for rng in rngs])
    proposals, ratios = [], []
    for i, rng in enumerate(rngs):
        if branch[i]:
            candidate, ratio = block.draw(q[i], rng)
        else:
            candidate = proposal.draw(rng, 1)[0]
            ratio = logq[i] - proposal.logpdf(candidate)
        proposals.append(candidate)
        ratios.append(ratio)
    proposals = np.asarray(proposals)
    transformed = p.transform(proposals)
    valid = np.all((transformed > p.lower) & (transformed < p.upper), axis=1)
    p.calls["prior_boundary"] += int((~valid).sum())
    indices = np.flatnonzero(valid)
    proposed = p.evaluate(proposals[valid])
    accepted = np.log([rngs[i].random() for i in indices]) < np.minimum(
        0., proposed - values[valid] + np.asarray(ratios)[valid])
    updated = indices[accepted]
    values[updated] = proposed[accepted]
    q[updated] = proposals[updated]
    if updated.size:
        logq[updated] = proposal.logpdf(q[updated])
    actions = np.where(valid, 1, 3).astype(np.uint8)
    actions[updated] = 2
    return actions, branch


def run(args, pool=None):
    started = perf_counter()
    cfg = M["read"](SETTINGS)
    parent, plan, _, _ = P["registry"]()
    receipt = M["read"](args.receipt)
    spec = receipt["contract"]
    identity = spec["run"]
    key = f"{identity['cell']}-{identity['method']}"
    admission = M["read"](args.admission)
    expected = admission["receipt_sha256"][key]
    if spec["generation_sha256"] != admission["generation_sha256"]:
        raise ValueError("Receipt and admission observation mismatch")
    p = Density(P["load_posterior"](args.receipt, args.observation, expected_sha256=expected),
                plan["prior"]["bounds_code"], pool)
    fit_path = args.proposal or P["S"]["verify_file"](ROOT, cfg["proposal"])
    fit = M["read"](fit_path)
    frozen_default = fit_path.resolve() == (ROOT / cfg["proposal"]["path"]).resolve()
    if frozen_default and digest(fit_path) != cfg["proposal"]["sha256"]:
        raise ValueError("Default proposal checksum changed")
    if not frozen_default and fit.get("target_receipt_sha256") != expected:
        raise ValueError("Adapted proposal belongs to another target")
    proposal = M["Proposal"](fit, M["read"](M["CONFIG"]))
    local = M["local_update"](fit, 10)
    slice_kernel = fit.get("directional_slice", False)
    if slice_kernel and (local[0] <= 0 or "difference_bank" in fit):
        raise ValueError("Directional slice requires a frozen local block and no difference bank")
    conditional = fit.get("conditional_axes")
    if conditional is not None:
        axes = np.asarray(conditional)
        if (local[0] <= 0 or slice_kernel or "difference_bank" in fit or axes.ndim != 1
                or not 0 < len(axes) < 10 or axes.dtype.kind not in "iu"
                or np.any((axes < 0) | (axes >= 10)) or len(set(axes)) != len(axes)):
            raise ValueError("Invalid conditional mixture update")
        conditional = ConditionalProposal(proposal, axes)
    bank = None
    if "difference_bank" in fit:
        bank = np.asarray(fit["difference_bank"], dtype=float)
        if bank.ndim != 2 or bank.shape[1] != 10 or len(bank) < 2 or not np.isfinite(bank).all():
            raise ValueError("Invalid frozen difference bank")
        if not np.array_equal(local[1], np.arange(10)):
            raise ValueError("Difference bank requires a full-dimensional local kernel")
    chain_keys = identity["chain_stream_keys"]
    formal = args.stage == "formal"
    keys = [r["proposal"] if formal else [*r["proposal"], 66] for r in chain_keys]
    initialization = [[*r["initialization"], int(formal)] for r in chain_keys]
    rng_record = {}
    if args.rng_plan:
        streams = run_streams(args.rng_plan, args.stage, args.stream, expected, digest(fit_path))
        if "rng_plan" in fit.get("retry_fit", {}):
            if M["read"](args.rng_plan)["proposal_fit"] != fit["retry_fit"]["rng_plan"]["master_seed"]:
                raise ValueError("RNG plan does not identify the proposal fitting master")
        keys = streams["transition_keys"]
        initialization = streams["initialization_keys"]
        rng_record["rng_plan"] = streams
    elif not args.resume or args.stream != "production":
        raise ValueError("New sampling attempts require --rng-plan")
    rngs = [np.random.default_rng(key) for key in keys]
    budget = parent["first_budget_per_chain"] if formal else cfg["pilot_steps"]
    gate = None
    if formal:
        if not args.pilot:
            raise ValueError("Formal run requires a passing pilot")
        gate = require_receipt(args.pilot)
        pilot_id = gate["identity"]
        if (not gate["passed"] or gate["stage"] != "pilot" or pilot_id["receipt_sha256"] != expected
                or pilot_id["proposal_sha256"] != digest(fit_path)
                or (args.rng_plan and pilot_id.get("rng_plan") !=
                    run_streams(args.rng_plan, "pilot", "production", expected, digest(fit_path)))):
            raise ValueError("Pilot and formal target or proposal differ")
        if args.extend:
            first_audit = args.output.parent / "formal-first-budget/audit.json"
            previous = require_receipt(first_audit)
            if digest(args.output / "audit.json") != previous["audit_sha256"]:
                raise ValueError("Formal extension audit differs from the verified first budget")
            with np.load(first_audit.with_name("checkpoint.npz"), allow_pickle=False) as first, \
                    np.load(args.output / "checkpoint.npz", allow_pickle=False) as current:
                if first["identity"].item() != current["identity"].item():
                    raise ValueError("Extension checkpoint does not match the verified first-budget identity")
                for field in ("draws", "actions", "local"):
                    np.testing.assert_array_equal(first[field], current[field][:, :previous["steps"]])
            if not previous["extend_eligible"]:
                raise ValueError("Formal extension gate failed")
            budget = parent["maximum_budget_per_chain"]
    limit = args.stop_after or budget
    if not 0 < limit <= budget:
        raise ValueError("Stop point outside the registered budget")
    q = []
    for i, seed in enumerate(initialization):
        rng = np.random.default_rng(seed)
        for _ in range(4096):
            z = proposal.draw(rng, 1)[0]
            f = p.transform(z)[9]
            if (f < -2.95 if i < 2 else f > -2.5):
                q.append(z)
                break
        else:
            raise ValueError("Unable to draw a dispersed start")
    q = np.asarray(q)
    initial = p.transform(q)
    run_id = dict(receipt_sha256=expected, generation_sha256=admission["generation_sha256"],
                  admission_sha256=digest(args.admission), proposal_sha256=digest(fit_path),
                  protocol_sha256=digest(SETTINGS), implementation_sha256=(
                      digest(Path(__file__)) if args.rng_plan else
                      "c6f7169d9672d301231c14969ccf8d16bf81f032aa0543afcc28ac5c003771db" if conditional is not None else
                      "8c3c8faaaa2992ae47cd7d123428af3f4edcd84ed058cd36346d240611ea396d" if slice_kernel else
                      "eeb7fc5fbe123b99e28dedc6d81eb9f0f5f9c541035b8eb3f319dec24060b2d0" if bank is not None else
                      "753d7021b5ad98b77ebda7717731b37e4ca5a4365f9b7dc2bdd411f25c552452"),
                  stage=args.stage, rng_keys=keys, starts=initial.tolist(), **identity, **rng_record)
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "checkpoint.npz"
    draws, actions, local_rows = [], [], []
    elapsed = 0.
    if args.resume:
        with np.load(checkpoint, allow_pickle=False) as z:
            previous_id = json.loads(z["identity"].item())
            if previous_id != run_id:
                changed = [key for key in sorted(previous_id.keys() | run_id.keys())
                           if previous_id.get(key) != run_id.get(key)]
                if (changed != ["starts"] or not args.allow_platform_start_roundoff
                        or not np.allclose(previous_id["starts"], run_id["starts"], rtol=0., atol=1e-12)):
                    raise ValueError(f"Checkpoint identity mismatch in {changed}")
                # The stored starts are metadata. Resume restores actual states and RNGs below.
                run_id = previous_id
            q, values, logq = (z[k] for k in ("q", "values", "logq"))
            elapsed = z["wall_seconds"].item()
            p.calls = json.loads(z["calls"].item())
            draws, actions, local_rows = (list(z[k].swapaxes(0, 1)) for k in ("draws", "actions", "local"))
            for rng, state in zip(rngs, json.loads(z["rng"].item()), strict=True):
                rng.bit_generator.state = state
    else:
        if checkpoint.exists():
            raise FileExistsError(checkpoint)
        values = p.evaluate(q)
        logq = proposal.logpdf(q)
    if len(draws) > limit:
        raise ValueError("Requested stop precedes checkpoint")
    for i in range(len(draws), limit):
        try:
            if conditional is not None:
                action, branch = conditional_transition(p, proposal, conditional, rngs, q, values, logq, local[0])
            elif slice_kernel:
                action, branch = slice_transition(p, proposal, rngs, q, values, logq, local)
            else:
                cand, branch = candidates(q, proposal, rngs, local, bank)
                action = M["batch_transition"](p, proposal, rngs, q, values, None, logq, cand, branch)
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as error:
            write(args.output / "failure.json", dict(step=i+1, error=str(error), calls=p.calls,
                  checkpoint_sha256=digest(checkpoint) if checkpoint.is_file() else None))
            raise
        draws.append(p.transform(q))
        actions.append(action)
        local_rows.append(branch)
        if (i + 1) % cfg["checkpoint_every"] == 0 or i + 1 == limit:
            M["atomic_npz"](checkpoint, q=q, values=values, logq=logq, draws=np.asarray(draws).swapaxes(0, 1),
                            actions=np.asarray(actions).T, local=np.asarray(local_rows).T,
                            rng=json.dumps([r.bit_generator.state for r in rngs]),
                            calls=json.dumps(p.calls), identity=json.dumps(run_id),
                            wall_seconds=elapsed + perf_counter() - started)
            print(key, args.stage, i+1, limit, flush=True)
    if limit < budget or args.reference_run:
        return
    warmup = parent["discard"] if formal else cfg["pilot_discard"]
    array = np.asarray(draws).swapaxes(0, 1)
    stat = M["diagnose"](array, warmup, M["REGION"])
    regions = R5["measure_regions"](array[:, warmup:], cfg)
    labels = np.asarray(actions)[warmup:].T
    branches = np.asarray(local_rows)[warmup:].T
    local_rate = float((labels[branches] == 2).mean()) if branches.any() else 0.
    global_rate = float((labels[~branches] == 2).mean()) if (~branches).any() else 0.
    g = plan["acceptance"]["mcmc"]
    rh, bulk, tail = (R5["extrema"](stat[name], func) for name,func in
                      (("rhat_rank",max), ("ess_bulk",min), ("ess_tail",min)))
    crossings = all(min(v["crossings"]) >= cfg["crossings_per_chain"] for v in regions.values())
    reg_ess = R5["extrema"]([v["ess"] for v in regions.values()], min)
    if formal:
        passed = (R5["at_most"](rh,g["rhat_max"]) and R5["at_least"](bulk,g["bulk_ess_min"])
                  and R5["at_least"](tail,g["tail_ess_min"]) and crossings
                  and R5["at_least"](reg_ess,cfg["region_ess_min"])
                  and all(R5["at_most"](v["mcse"],cfg["region_mcse_max"]) for v in regions.values()))
    else:
        if not args.uninterrupted:
            raise ValueError("Pilot audit requires an uninterrupted comparison checkpoint")
        with np.load(checkpoint,allow_pickle=False) as resumed, np.load(args.uninterrupted,allow_pickle=False) as continuous:
            for field in resumed.files:
                if field != "wall_seconds":
                    np.testing.assert_array_equal(resumed[field],continuous[field],err_msg=field)
        passed = (local_rate >= cfg["pilot_min_local_acceptance"]
                  and global_rate >= cfg["pilot_min_global_acceptance"]
                  and min(regions["-2.95"]["crossings"]) >= cfg["pilot_min_crossings_per_chain"])
    near = (formal and not passed and crossings and budget < parent["maximum_budget_per_chain"]
            and R5["at_most"](rh,1.05) and R5["at_least"](bulk,150)
            and R5["at_least"](tail,100) and R5["at_least"](reg_ess,100))
    wall = elapsed + perf_counter()-started
    write(args.output / "audit.json", dict(identity=run_id, passed=bool(passed), extend_eligible=bool(near),
          steps=limit, warmup=warmup, diagnostics=stat, regions=regions, local_acceptance=local_rate,
          global_acceptance=global_rate, calls=p.calls, wall_seconds=wall, checkpoint_sha256=digest(checkpoint),
          **({"local_kernel_type": "conditional_mixture"} if conditional is not None else
             {"local_kernel_type": "directional_slice"} if slice_kernel else {})))
    print(key, "passed", passed, "Rhat", rh, "bulk", bulk, "tail", tail, "acceptance", local_rate, global_rate, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("observation","receipt","admission","output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--stage", choices=("pilot","formal"), required=True)
    for name in ("pilot","proposal","uninterrupted"):
        cli.add_argument(f"--{name}",type=Path)
    cli.add_argument("--rng-plan", type=Path)
    cli.add_argument("--stream", default="production")
    cli.add_argument("--stop-after",type=int)
    cli.add_argument("--resume",action="store_true")
    cli.add_argument("--extend",action="store_true")
    cli.add_argument("--reference-run",action="store_true")
    cli.add_argument("--workers", type=int, choices=range(1, 5), default=1,
                     help="Evaluate independent chain proposals concurrently, in chain order.")
    cli.add_argument("--allow-platform-start-roundoff", action="store_true",
                     help="Keep saved initial-point metadata if cross-platform recomputation differs by at most 1e-12.")
    args=cli.parse_args()
    if args.workers == 1:
        run(args)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            run(args, pool)
