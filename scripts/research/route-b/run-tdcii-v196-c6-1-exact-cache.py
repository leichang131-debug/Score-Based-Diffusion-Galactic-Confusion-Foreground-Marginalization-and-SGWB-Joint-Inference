#!/usr/bin/env python3
"""Same-coordinate projection cache experiment using immutable disclosed inputs."""

import argparse
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import runpy
from statistics import median
import subprocess
import sys
from time import perf_counter

import numpy as np

from tdcii_v193_step062_gaussian import DenseGaussian, native_algebra_probes

SCRIPTS = Path("scripts/research/route-b")
CONFIGS = Path("configs/research/route-b")
RESULTS = Path("results/research/route-b")
PARENT = CONFIGS / "v195-c6-1/protocol.json"
BASE = runpy.run_path(str(SCRIPTS / "run-tdcii-v195-c6-1.py"))
REFERENCE = runpy.run_path(str(SCRIPTS / "verify-tdcii-v195-c6-1.py"))
GATES = runpy.run_path(str(SCRIPTS / "verify-tdcii-v193-step062.py"))
SCHEMA = "tdcii-v196-exact-projection-state-v1"
STATIONARY = [0, 1, 6, 7, 8, 9]
DIRECT_NS = ("ACC", "OMS", "AST", "SW")


def key(theta):
    """Preserve source order and exact binary64 stationary parameter values."""
    return BASE["array_key"](theta[STATIONARY])


def sha(path):
    return BASE["digest"](path)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return BASE["load_json"](Path(path))


def timed(action):
    return BASE["timed"](action)


def stable_key(values):
    return hashlib.sha256(np.ascontiguousarray(values, dtype="<f8")).hexdigest()


def maximum(a):
    return float(np.max(np.abs(a)))


def relative_by_column(x, y):
    """Maximum over RHS columns, so a bad weak column cannot be averaged away."""
    return maximum(np.linalg.norm(x-y, axis=0) /
                   np.maximum(np.linalg.norm(y, axis=0), np.finfo(float).tiny))


class ProjectionCache:
    """Only promote a stationary projection on acceptance. Rebuild all factors."""

    def __init__(self, context):
        self.context = context
        self.accepted = None
        self.pending = None
        self.point = None

    def stage(self, theta):
        check(self.pending is None, "A pending proposal must be settled")
        theta = BASE["as_theta"](theta)
        check(np.all(theta[:2] >= 0), "Noise amplitudes are nonnegative")
        point_key = key(theta)
        hit = self.accepted is not None and self.accepted[0] == point_key
        start = perf_counter()
        phys = self.context.physical
        if hit:
            stationary = self.accepted[1]
        else:
            spectra = self.context.module.stationary_component_psds(phys.spec, theta, phys.h)
            check(tuple(spectra) == DIRECT_NS, "PSD summation order changed")
            stationary = phys.project(sum(spectra.values()))
            stationary.flags.writeable = False
        projected = perf_counter()
        cov = self.context.module.add(stationary.copy(), phys.weights(theta), phys.gb)
        assembled = perf_counter()
        self.pending = point_key, stationary, theta.copy()
        return cov, hit, dict(projection_seconds=projected-start, assembly_seconds=assembled-projected)

    def settle(self, accept):
        check(self.pending is not None, "No pending proposal to settle")
        if accept:
            self.accepted = self.pending[:2]
            self.point = self.pending[2]
        self.pending = None

    def checkpoint(self, scope, position):
        check(self.pending is None and self.point is not None, "No settled cache state")
        payload = dict(schema=SCHEMA, scope=scope, position=position,
                       point=self.point.tolist(), key=self.accepted[0],
                       projection_sha256=stable_key(self.accepted[1]))
        return {"payload": payload, "sha256": BASE["fingerprint"](payload)}

    @classmethod
    def restore(cls, context, scope, packet, position, point):
        payload = packet.get("payload")
        check(isinstance(payload, dict) and BASE["fingerprint"](payload) == packet.get("sha256"),
              "Checkpoint seal failed")
        check(payload.get("schema") == SCHEMA and payload.get("scope") == scope
              and payload.get("position") == position, "Checkpoint context failed")
        theta = BASE["as_theta"](payload["point"])
        check(payload["key"] == key(theta) and BASE["array_key"](point) == BASE["array_key"](theta),
              "Checkpoint accepted key or point differs")
        restored = cls(context)
        cov, _, _ = restored.stage(theta)
        del cov
        restored.settle(True)
        check(payload.get("projection_sha256") == stable_key(restored.accepted[1]),
              "Rebuilt cache content differs")
        return restored


def evaluate(context, covariance, theta, observations):
    factor, factor_s = timed(lambda: DenseGaussian.factor(covariance))
    white, solve_s = timed(lambda: factor.whiten(observations))
    score, head_s = timed(lambda: context.module.head(context.physical.models, theta, white.T))
    quad = np.square(white).sum(axis=0)
    density = -.5*(len(white)*np.log(2*np.pi) + factor.logdet + quad) + len(white)//3*np.log(6.)
    value = {"D":density.tolist(), "rho":score.tolist(), "B":(density[None, :] + score).tolist(),
             "quad":quad.tolist(), "logdet":factor.logdet, "white_sha256":stable_key(white)}
    projected = np.stack([model["axis"] @ white for model in context.physical.models])
    times = dict(factor_seconds=factor_s, whiten_seconds=solve_s, both_heads_seconds=head_s)
    return value, white, projected, times, factor


def negatives(context, cache, scope, packet, point):
    tests = {}

    def rejected(name, operation):
        try:
            operation()
        except (ValueError, KeyError, FileNotFoundError) as err:
            tests[name] = type(err).__name__
        else:
            raise RuntimeError(f"{name}: expected input rejection")

    def changed(name, mutate):
        payload = json.loads(json.dumps(packet["payload"]))
        mutate(payload)
        bad = dict(payload=payload, sha256=BASE["fingerprint"](payload))
        rejected(name, lambda: ProjectionCache.restore(context, scope, bad, 4, point))

    for identity in ("window", "backend", "geometry", "model", "bank", "observation"):
        changed("changed_"+identity, lambda p: p["scope"].update({identity:"other"}))
    changed("wrong_position", lambda p: p.update(position=3))
    changed("wrong_stationary_key", lambda p: p.update(key="00"))
    changed("changed_schema", lambda p: p.update(schema="legacy"))
    changed("changed_current", lambda p: p["point"].__setitem__(2, p["point"][2] + 0.01))
    rejected("bad_seal", lambda: ProjectionCache.restore(
             context, scope, dict(payload=packet["payload"], sha256="0"*64), 4, point))
    rejected("bad_theta_shape", lambda: cache.stage(np.zeros(9)))
    rejected("nonfinite_theta", lambda: cache.stage(np.full(10, np.nan)))
    rejected("negative_noise", lambda: cache.stage(np.r_[-1., point[1:]]))
    rejected("missing_bank_input", lambda: BASE["checked"](Path("nonexistent-foreground-06.npy"), "0"*64))
    rejected("mismatched_bank_fingerprint", lambda: BASE["checked"](PARENT, "0"*64))
    return tests


def transitions(ctx, scope, plan, out, observations, resume):
    steps = plan["controls"]["transition_sequence"]
    cutoff = plan["controls"]["checkpoint_after_proposal"]
    engine = ProjectionCache(ctx)
    rows = []
    output_mode = "continuous"
    if resume:
        packet = read(out / "checkpoint.json")
        engine = ProjectionCache.restore(ctx, scope, packet, cutoff, ctx.points["anchor"])
        output_mode = "resumed"
    for index, (name, accept, hit_expected) in enumerate(steps, 1):
        if resume and index <= cutoff:
            continue
        point = ctx.points[name]
        cov, hit, _ = engine.stage(point)
        check(hit == hit_expected, "Expected cache transition changed")
        answer, _, _, _, _ = evaluate(ctx, cov, point, observations)
        del cov
        before = engine.point
        engine.settle(accept)
        if not accept:
            check(np.array_equal(engine.point, before), "Rejected transition changed accepted point")
        rows.append(dict(index=index, name=name, hit=hit, accept=accept, value=answer,
                         accepted_point=engine.point.tolist(), accepted_key=engine.accepted[0]))
        if index == cutoff:
            packet = engine.checkpoint(scope, cutoff)
            bad = negatives(ctx, engine, scope, packet, ctx.points["anchor"])
            check(packet == engine.checkpoint(scope, cutoff), "Refusal mutated accepted state")
            BASE["atomic_json"](out / "checkpoint.json", packet)
            BASE["atomic_json"](out / "refusals.json", bad)

    if not resume:
        # A stationary hit must still rebuild the full covariance for new GB weights.
        anchor = ctx.points["anchor"]
        alternate = anchor.copy()
        alternate[2:6] = ctx.points["galactic_instrument"][2:6]
        check(not np.array_equal(anchor, alternate), "Missing nontrivial Galactic move")
        engine = ProjectionCache(ctx)
        prime, _, _ = engine.stage(anchor)
        del prime
        engine.settle(True)
        cov, hit, _ = engine.stage(alternate)
        cached, white, _, _, _ = evaluate(ctx, cov, alternate, observations)
        direct, zr, _, _, _ = evaluate(ctx, ctx.physical.direct(alternate), alternate, observations)
        check(hit and cached == direct and np.array_equal(white, zr),
              "Galactic-only move reused stale full state")
        rows.append(dict(name="galactic_only_new_covariance",hit=hit,exact_direct=True,value=cached))
    BASE["atomic_json"](out/(output_mode+".json"), rows)


def panel(ctx, plan, out, extra):
    fp = read(CONFIGS / "v195-first-parallel/fp64-protocol.json")
    original = read(fp["reference_protocol"])
    gp = ctx.physical.y
    source = original["inputs"]["historical_g"]
    history = ctx.module.field(ctx.module.checked(Path(source["archive"]), source["sha256"]), source["key"])
    observations = np.concatenate((history, gp), axis=0).T
    check(observations.shape == (4740, 66), "Changed observation denominator")
    with np.load(fp["solver_witness"], allow_pickle=False) as witness:
        theta = witness["theta"]
        check(np.array_equal(theta[:26], original["panel"]["theta"]), "Panel changed")
    scope = dict(ctx.binding, repair_protocol=sha(extra), implementation_sha256=sha(Path(__file__)))
    engine = ProjectionCache(ctx)
    grid = np.arange(1, len(observations)+1, dtype=float)
    probes = np.stack([np.sin(grid/j)/np.sqrt(len(grid)) for j in (1,3,7,11)], axis=1)
    with (out / "nodes.jsonl").open("x") as records:
        for i in plan["controls"]["panel_node_ids"]:
            p = theta[i]
            miss_cov, was_hit, times = engine.stage(p)
            cold, _, _, cold_eval, _ = evaluate(ctx, miss_cov, p, observations)
            del miss_cov
            engine.settle(True)
            cov, hit, hit_time = engine.stage(p)
            check(hit, "Primed point did not hit")
            engine.settle(False)
            ref_cov, ref_seconds = timed(lambda: ctx.physical.direct(p))
            bits = stable_key(cov) == stable_key(ref_cov)
            cov_difference = relative_by_column(cov, ref_cov)
            ref, zref, projections, _, _ = evaluate(ctx, ref_cov, p, observations)
            oracle, lu_s = timed(lambda: ctx.independent_lu_for_rhs(ref_cov, observations))
            del ref_cov
            val, white, projection, hit_eval, fac = evaluate(ctx, cov, p, observations)
            algebra = native_algebra_probes(fac, cov, probes)
            tri = BASE["algebra"](cov, fac, observations, white)
            scalar_oracle_rho = [REFERENCE["ratio_oracle"](p, white.T, model)
                                 for model in ctx.physical.models]
            zero = maximum(np.asarray(val["D"])-fac.logpdf(observations, raw_xyz_measure=True))
            errors = dict(cov_relative=cov_difference, white_relative=relative_by_column(white,zref),
                          projections_abs=maximum(projection-projections),
                          independent_ratio_nat=maximum(np.asarray(val["rho"])-scalar_oracle_rho),
                          zero_correction_nat=zero)
            errors.update({k+"_nat":maximum(np.asarray(val[k])-ref[k]) for k in ("D","B","rho")})
            row = dict(index=i, covariance_same_bytes=bits, cold_equals_hit=cold==val,
                       cold_hit=was_hit, value=val, reference=ref, independent_lu=oracle,
                       max_errors=errors, original_chart_algebra=algebra, round_trip=tri,
                       timing=dict(first_pass=dict(times, **cold_eval), primed_hit=dict(hit_time, **hit_eval),
                                   independent_direct_assembly_seconds=ref_seconds, independent_lu_seconds=lu_s))
            records.write(json.dumps(row, allow_nan=False)+"\n")
            records.flush()
            print(f"C6.1 {i+1}/30 covariance={'exact' if bits else 'different'}", flush=True)
            del cov, fac, white, zref, projection, projections
    BASE["atomic_json"](out / "scope.json", scope)
    return observations, scope


class Context(BASE["ReplayContext"]):
    def independent_lu_for_rhs(self, cov, rhs):
        from tdcii_v193_step062_gaussian import independent_lu_parts
        quad, det = independent_lu_parts(cov, rhs)
        n = len(rhs)
        return {"quad":quad.tolist(), "logdet":det, "D":
                (-.5*(n*np.log(2*np.pi)+det+quad)+(n//3)*np.log(6.)).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--bank", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    for thread_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        check(os.getenv(thread_var) == "1", "Set "+thread_var+"=1")
    plan = read(args.protocol)
    for file, digest in plan["repo_sha256"].items():
        BASE["checked"](Path(file), digest)
    check(plan["candidate"]["key_indices"]==STATIONARY, "Changed candidate keys")
    ctx = Context(PARENT, args.bank)
    if args.resume:
        scope = read(args.out / "scope.json")
        check(scope == dict(ctx.binding, repair_protocol=sha(args.protocol),
                            implementation_sha256=sha(Path(__file__))), "Changed restart context")
        transitions(ctx, scope, plan, args.out, ctx.physical.y.T, resume=True)
        return
    args.out.mkdir(exist_ok=False)
    obs, scope = panel(ctx, plan, args.out, args.protocol)
    transitions(ctx, scope, plan, args.out, ctx.physical.y.T, resume=False)
    subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"--protocol",str(args.protocol),
                    "--bank",str(args.bank),"--out",str(args.out),"--resume"], check=True)


if __name__ == "__main__":
    main()
