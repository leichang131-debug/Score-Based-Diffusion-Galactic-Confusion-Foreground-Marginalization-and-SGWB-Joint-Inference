#!/usr/bin/env python3
"""Run the pinned two-day, 30-node C6.2a current-bank panel in the original XYZ chart."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from tdcii_v193_step062_gaussian import DenseGaussian, native_algebra_probes

SCRIPTS = Path("scripts/research/route-b")
RESULTS = Path("results/research/route-b")
OLD_STRESS = RESULTS / "v1961-first-parallel/cache"
OLD_PANEL = RESULTS / "v196-first-parallel/cache/raw/nodes.jsonl"
WITNESS = RESULTS / "v193-step062/solver-witness.npz"
PROTOCOL = Path("configs/research/route-b/v193-step062/protocol.json")
PIN = "f2813ab288a4fe6565139a819e01a1f2161cc7aa622bb8fc60ed35ded9341632"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, record, *, matching=False):
    """Publish only a complete node record and permit an identical resumed context."""
    data = json.dumps(record, allow_nan=False, separators=(",", ":")).encode() + b"\n"
    if matching and path.exists():
        require(path.read_bytes() == data, f"Existing context or node differs: {path}")
        return
    temp = path.with_name("." + path.name + ".pending")
    with temp.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def arrays(receipt, nodes):
    by_node = {row["node"]: row for row in receipt["nodes"]}
    return {i: by_node[i] for i in nodes}


def node_record(node, theta, rhs, old, archived, ctx, refinements, previous, dot, spec):
    started = perf_counter()
    cov = ctx.physical.direct(theta)
    assembled = perf_counter()
    original = DenseGaussian.factor(cov)
    z_orig = original.whiten(rhs)
    shape_hash = archived["array_digest"]
    original_white_hash = shape_hash(z_orig)
    require(old["index"] == node and original_white_hash == old["reference"]["white_sha256"],
            f"Wrong frozen original white chart at node {node}")
    reference_done = perf_counter()
    precise, radius = refinements["refined_factor"](cov, spec["refined_tile"])
    factor_delta = precise.lower - original.lower
    fraction = spec["system"]["damping_fraction"]
    selected = DenseGaussian(original.lower + fraction * factor_delta, original.scale)
    require(np.isfinite(selected.lower).all() and np.all(selected.lower.diagonal() > 0)
            and np.array_equal(np.tril(selected.lower), selected.lower),
            f"Invalid lower-triangular candidate at node {node}")
    refined = perf_counter()

    d = selected.logpdf(rhs, raw_xyz_measure=True)
    z = selected.whiten(rhs)
    model = ctx.physical.models
    learned = ctx.module.head(model, theta, z.T)
    oracle = previous["REFERENCE"]["ratio_oracle"]
    independent = np.array([oracle(theta, z.T, m) for m in model])
    reference_ratio = np.array([oracle(theta, z_orig.T, m) for m in model])
    d_reference = original.logpdf(rhs, raw_xyz_measure=True)
    require(np.array_equal(d_reference, old["reference"]["D"]), "Archived and rebuilt Gaussian differ")
    lu = ctx.independent_lu_for_rhs(cov, rhs)
    d_lu = np.asarray(lu["D"])
    b_reference = d_reference + reference_ratio
    b_lu = d_lu + reference_ratio
    quad = np.square(z).sum(axis=0)
    normalization = len(rhs)//3 * math.log(6.) - .5 * (
        len(rhs) * math.log(2 * math.pi) + 2 * math.fsum(np.log(selected.lower.diagonal()))
        + 2 * math.fsum(np.log(selected.scale)))
    scalar_d = np.array([normalization - .5 * math.fsum(col**2) for col in z.T])
    projected = np.array([np.max(np.abs(m["axis"] @ z - m["axis"] @ z_orig), axis=(0, 1)) for m in model])
    candidate = {
        "D": d.tolist(), "B": (d+learned).tolist(), "ratio": learned.tolist(),
        "quad": quad.tolist(), "logdet": selected.logdet, "white_sha256":shape_hash(z),
    }
    reference = {"D": d_reference.tolist(), "B": b_reference.tolist(), "ratio": reference_ratio.tolist(),
                 "white_sha256":original_white_hash}
    oracle_value = dict(lu, B=b_lu.tolist(), ratio=reference_ratio.tolist())
    one_candidate = {"D": scalar_d.tolist(), "B": (scalar_d+independent).tolist(), "ratio": independent.tolist()}
    metrics = {
        "white_relative": archived["relative_columns"](z, z_orig).tolist(),
        "projection_abs": projected.tolist(),
        "zero_correction": (d + np.zeros_like(d) - d).tolist(),
        "absolute_same_chart": {
            "D": (d-d_reference).tolist(), "B": (d+learned-b_reference).tolist(),
            "ratio": (learned-reference_ratio).tolist(),
        },
    }
    density_done = perf_counter()
    raw = cov / selected.scale[:, None] / selected.scale[None, :]
    grid = np.arange(1, len(rhs)+1, dtype=float)
    probes = {
        "original_sin":np.sin(grid[:,None] / spec["system"]["old_probe_divisors"]) / np.sqrt(len(rhs)),
        "r7_cos":np.cos(grid[:,None] / spec["system"]["r7_probe_divisors"]) / np.sqrt(len(rhs)),
    }
    algebra = {
        name: {"vectors_sha256":shape_hash(vec),
               "native":native_algebra_probes(selected, cov, vec),
               "actions":archived["audit_action"](raw, selected.lower, vec, dot)}
        for name, vec in probes.items()
    }
    if node in archived["r8_nodes"]:
        witness = archived["r8_nodes"][node]
        require(candidate["white_sha256"] == witness["white_candidate_sha256"]
                and np.array_equal(d, witness["normalized_D"])
                and np.array_equal(d+learned, witness["normalized_B"]),
                f"R8 five-node unchanged-candidate replay failed at node {node}")
    return dict(
        index=node, theta=theta.tolist(), candidate=candidate, direct_cholesky=reference,
        independent_lu=oracle_value, independent_candidate=one_candidate, coordinate_rows=metrics,
        algebra=algebra, artifact_sha256={"covariance":shape_hash(cov), "native_lower":shape_hash(original.lower),
                                       "refined_lower":shape_hash(precise.lower), "candidate_lower":shape_hash(selected.lower)},
        refinement_radius_max=radius, r8_normalized_identity=node in archived["r8_nodes"],
        elapsed_s=dict(covariance=assembled-started, native_factor_and_white=reference_done-assembled,
                       refined_factor=refined-reference_done, normalized_density_dual_ref=density_done-refined,
                       native_and_compensated_probes=perf_counter()-density_done),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "bank", "rhs", "out"):
        cli.add_argument("--"+name, type=Path, required=True)
    cli.add_argument("--nodes", type=int, nargs="+", default=list(range(30)))
    args = cli.parse_args()
    require(sha(args.protocol) == PIN, "Altered C6.2a panel protocol")
    spec = read(args.protocol)
    require(all(os.getenv(k) == v for k,v in spec["environment"].items()), "Thread check failed")
    require(all(sha(Path(f)) == p for f,p in spec["inputs_sha256"].items()), "Pinned content changed")
    nodes = args.nodes
    require(len(set(nodes)) == len(nodes) and set(nodes) <= set(spec["system"]["nodes"]), "Unknown or repeated node")
    source = read(OLD_STRESS/"source.json")
    require(sha(args.rhs) == source["rhs"], "Unregistered RHS")
    rhs = np.load(args.rhs, allow_pickle=False)
    require(rhs.shape == (spec["system"]["dimension"], spec["system"]["observations"])
            and rhs.dtype == np.dtype("float64") and np.isfinite(rhs).all(), "Malformed RHS")

    previous = runpy.run_path(str(SCRIPTS/"run-tdcii-v196-c6-1-exact-cache.py"))
    ctx = previous["Context"](previous["PARENT"], args.bank)
    require(ctx.binding["bank"] == source["bank"], "Bank does not match R8")
    history = read(PROTOCOL)["inputs"]["historical_g"]
    registered_g = ctx.module.field(ctx.module.checked(Path(history["archive"]), history["sha256"]), history["key"])
    require(np.array_equal(np.concatenate((registered_g, ctx.physical.y), axis=0).T, rhs),
            "Registered observation rows or order differ")
    with np.load(WITNESS, allow_pickle=False) as w:
        theta = w["theta"]
    require(theta.shape == (30, 10) and np.array_equal(theta[:26], read(PROTOCOL)["panel"]["theta"]),
            "Registered parameter panel changed")
    old = [json.loads(line) for line in OLD_PANEL.read_text().splitlines()]
    refinements = runpy.run_path(str(SCRIPTS/"audit-tdcii-v196-c6-1-algebra-refine.py"))
    archived = runpy.run_path(str(SCRIPTS/"audit-tdcii-v1961-r8-c6.py"))
    r8 = read(RESULTS/"v1961-d2-round8/cache/receipt.json")
    archived["r8_nodes"] = arrays(r8, (0,17,18,19,25))
    kernel = runpy.run_path(str(SCRIPTS/"audit-tdcii-v196-c6-1-algebra.py"))
    controls_module = runpy.run_path(str(SCRIPTS/"audit-tdcii-v1961-r7-c6.py"))
    controls = controls_module["controls"](
        dict(control_tolerance=spec["limits"]["original_algebra_relative"],
             numerical_integral_tolerance=spec["limits"]["projection_absolute"]))
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out) as scratch:
        library = Path(scratch)/"dot.dylib"
        subprocess.run(["clang", *spec["compiler_flags"], str(kernel["SRC"]), "-o", str(library)], check=True)
        dot = kernel["OLD"]["CompensatedProduct"](library)
        known = kernel["OLD"]["known_answer"](dot)
        scope = dict(protocol_sha256=PIN, implementation_sha256=sha(Path(__file__)),
                     rhs_sha256=source["rhs"], context=ctx.binding,
                     numerical_controls=controls, compensated_dot_known_answer=known,
                     blocked_historical_scope=True, sealed=spec["sealed"])
        write(args.out/"context.json", scope, matching=True)
        context_sha = sha(args.out/"context.json")
        for i in nodes:
            dest = args.out/f"node-{i:02}.json"
            if dest.exists():
                prior = read(dest)
                require(prior["context_sha256"] == context_sha and prior["index"] == i
                        and np.array_equal(prior["theta"], theta[i]), "Staged node binding changed")
                print(f"Verified existing node {i:02}", flush=True)
                continue
            entry = node_record(i, theta[i], rhs, old[i], archived, ctx, refinements, previous, dot, spec)
            entry["context_sha256"] = context_sha
            write(dest, entry)
            print(f"Node {i:02} complete ({sum(entry['elapsed_s'].values()):.2f} s)", flush=True)


if __name__ == "__main__":
    main()
