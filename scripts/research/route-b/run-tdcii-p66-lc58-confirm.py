#!/usr/bin/env python3
"""Execute the frozen projected LC5.8 confirmation or its independent rehearsal."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
import tempfile
from time import monotonic

import numpy as np

ROOT = Path.cwd()
SCRIPTS = ROOT / "scripts/research/route-b"
HERE = Path(__file__).resolve().parent
PREP = ROOT / "results/research/route-b/p66-tdcii-lc58-prep"
CONFIG = ROOT / "configs/research/route-b/tdcii-p66-lc58-prep.json"
FORMAL_ROOT = ROOT / "runs/research/route-b/tdcii-lc58-confirmation"
PLAN_SHA = "01b7d8de08742ab4b490900ea9543230d6a393d4fe4ac9a1fd21684040a597ae"
PINNED = {
    PREP / "confirmation-plan.json": PLAN_SHA,
    PREP / "confirmation-probes.npz": "3b7196e0d560750787ca088020f080f48d2764f0e90cf98a1cbd73d81ebaafcb",
    PREP / "confirmation-probes.json": "f94993893cebac856154e1aff536fb36d202690056f73d952bf2675064ab3662",
    PREP / "protocol.md": "baf49454847ec72298456a1cc7a4d5b23183bcad7498c99fadb74e398e350f54",
    PREP / "pilot.json": "3412b551437f8b29dc731d02eeccca46eda67fa7ac175e049a3c59559e7b87d4",
    PREP / "chunk-benchmark.json": "03dd5135f6db1d040ff83972252d188158d96db55655e8eaff4cb72eec862d5d",
    ROOT / "results/research/route-a/p3-tdcii-correlated/verification.json":
        "b9d61445c773be7cd07d6ca4628215f12a7032aeaaa12215cd5569d4a62431de",
    SCRIPTS / "run-tdcii-p6-pn.py": "ce05ac16c08f934c52a0aedab77a3f9a4aa48091c08c96073cedef77d284a511",
    PREP / "replay.json": "fcbb7971c4163e26b514c48b779309437d8c72757e702922e459e635e2f308cc",
    CONFIG: "cfbfa6e7d0d7c702522f10218c8f5e090894f857e671e6e6ad480745fd061cbb",
    SCRIPTS / "run-tdcii-p66-lc58-prep.py": "99c011887c5e912d265c11a99c57585f52efa8d7dc025514ad35d0361192cd5f",
}
DEVELOPMENT = {"G": 261268601, "P": 261268602, "mixture": 261268603}
COMPANIONS = ("lc58_confirmation_stages.py", "lc58_confirmation_generate.py",
              "lc58_confirmation_scores.py")
ORDER = ("lc1", "lc2", "lc3", "lc4")
PAYLOAD = {
    "y": (None, 60), "C": (60, 60), "C_score": (3, 60, 60),
    "replicate": (None,), "observation_hash": (None,), "noise_hash": (None,),
    "foreground_hash": (None,), "band_cov_relative_error": (),
    "projection_online_whitened_error": (),
}
SCORE_PAYLOAD = {"analytic": (None, 3, 3), "finite": (2, None, 3, 3),
                 "replicate": (None,), "observation_hash": (None,)}


def check(condition, description):
    if not condition:
        raise ValueError(description)


def digest(path):
    check(path.is_file() and not path.is_symlink(), f"missing or redirected file {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    digest(path)
    return json.loads(path.read_text())


def write(path, value):
    def convert(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        return value.item()

    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False, default=convert)
        stream.write("\n")


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def transaction(destination):
    check(not destination.exists(), f"already committed {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix=".pending-", dir=destination.parent))
    try:
        yield scratch
        for entry in scratch.iterdir():
            if entry.is_file():
                with entry.open("rb") as stream:
                    os.fsync(stream.fileno())
        sync_directory(scratch)
        scratch.rename(destination)
        sync_directory(destination.parent)
    finally:
        if scratch.exists():
            shutil.rmtree(scratch)


def expected_run(mode, plan):
    formal = mode == "formal"
    namespaces = plan["namespace"] if formal else DEVELOPMENT
    check(len(set(namespaces.values())) == 3, "namespace collision")
    if not formal:
        check(not set(namespaces.values()) & (
            set(plan["namespace"].values()) | set(read(CONFIG)["dev_namespaces"].values())
            | {plan["historical_sealed_namespace"]}), "sealed stream collision")
    counts = []
    for cell in plan["controls"]:
        if "projected_count" not in cell:
            continue
        n = cell["projected_count"]
        if not formal:
            n = 516 if (cell["center"], cell["law"]) == (0, "G") else 8
        counts.append(dict(center=cell["center"], name=cell["name"], law=cell["law"], count=n))
    check(len(counts) == 8 and len({(c["center"], c["law"]) for c in counts}) == 8, "cell registration")
    if formal:
        check(sum(c["count"] for c in counts) == plan["formal_count_total"], "frozen denominator")
    tree = [ROOT / "src/sgwb_diffusion", ROOT / "external/triangle-simulator", SCRIPTS.parent]
    source_paths = sorted(p for base in tree for p in base.rglob("*.py") if not p.is_symlink())
    source_hash = hashlib.sha256()
    for p in source_paths:
        source_hash.update(f"{p.relative_to(ROOT)} {digest(p)}\n".encode())
    return dict(mode=mode, source_tree_sha256=source_hash.hexdigest(), plan_sha256=PLAN_SHA, namespaces=namespaces, counts=counts,
                chunk_size=plan["streaming"]["chunk_rows"], order=list(ORDER),
                lc2_physical_G_replicate=0, lc3_ode_witnesses=["first", "maximum_whitened_norm"],
                frozen_inputs={str(k.relative_to(ROOT)): v for k, v in PINNED.items()},
                code={name: digest(HERE / name) for name in (Path(__file__).name, *COMPANIONS)},
                lambda_value=plan["lambda_value"], weights=plan["weights"],
                historical_sealed_namespace=plan["historical_sealed_namespace"],
                formal_confirmation_opened=formal, p66_long_chains_paused=True)


def specs(run, probes=False):
    for cell in run["counts"]:
        center, law, count = (cell[k] for k in ("center", "law", "count"))
        size = run["chunk_size"]
        for start in range(0, 1 if probes else count, size):
            stop = 1 if probes else min(start + size, count)
            yield dict(center=center, law=law, start=start, stop=stop,
                       namespace=run["namespaces"][law])


def chunk_path(root, spec):
    return root / f"{spec['center']}-{spec['law']}-{spec['start']:05d}-{spec['stop']:05d}"


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def row_hashes(a):
    return np.asarray([hashlib.sha256(np.ascontiguousarray(row, dtype="<f8").tobytes()).hexdigest()
                       for row in a])


def validate_arrays(spec, a, scored=False):
    schema = SCORE_PAYLOAD if scored else PAYLOAD
    check(set(a) == set(schema), "payload keys mismatch")
    n = spec["stop"] - spec["start"]
    for key, shape in schema.items():
        value = a[key]
        check(value.shape == tuple(n if x is None else x for x in shape), f"{key} shape mismatch")
        if key.endswith("_hash"):
            check(value.dtype.kind == "U" and all(len(v) == 64 and
                  set(v) <= set("0123456789abcdef") for v in value), f"invalid {key}")
            check(len(np.unique(value)) == len(value), f"duplicate {key}")
        elif key == "replicate":
            check(value.dtype.kind in "iu" and np.array_equal(value, np.arange(spec["start"], spec["stop"])),
                  "replicate range mismatch")
        else:
            check(value.dtype == np.float64 and np.isfinite(value).all(), f"invalid {key}")
    if not scored:
        check(np.array_equal(a["observation_hash"], row_hashes(a["y"])), "row fingerprint mismatch")
        check(0 <= a["band_cov_relative_error"] < 1e-10
              and 0 <= a["projection_online_whitened_error"] < 1e-7, "projection or band covariance mismatch")


def load_chunk(root, spec, run_hash, source=None):
    path = chunk_path(root, spec)
    check(path.is_dir() and not path.is_symlink(), f"missing chunk {path.name}")
    receipt = read(path / "receipt.json")
    data = path / "data.npz"
    check(set(receipt) == {"spec", "run_sha256", "data_sha256", "source_sha256", "wall_seconds"},
          "chunk receipt schema mismatch")
    check(receipt["spec"] == spec and receipt["run_sha256"] == run_hash
          and receipt["source_sha256"] == source, f"chunk identity mismatch {path.name}")
    check(receipt["data_sha256"] == digest(data), f"chunk checksum mismatch {path.name}")
    a = load_npz(data)
    validate_arrays(spec, a, scored=source is not None)
    receipt_hash = digest(path / "receipt.json")
    marker = root.parent / f"{root.name}-committed" / path.name
    check(read(marker / "receipt.json") == {"chunk_receipt_sha256": receipt_hash},
          f"checkpoint receipt mismatch {path.name}")
    return a, receipt_hash


def save_chunk(root, spec, run_hash, values, elapsed, source=None):
    validate_arrays(spec, values, scored=source is not None)
    path = chunk_path(root, spec)
    with transaction(path) as temp:
        data = temp / "data.npz"
        np.savez_compressed(data, **values)
        write(temp / "receipt.json", dict(spec=spec, run_sha256=run_hash, source_sha256=source,
                                         data_sha256=digest(data), wall_seconds=elapsed))
    commit_marker(root, path)


def commit_marker(root, path):
    with transaction(root.parent / f"{root.name}-committed" / path.name) as temp:
        write(temp / "receipt.json", {"chunk_receipt_sha256": digest(path / "receipt.json")})


def inventory(root, run, run_hash, *, probes=False, partial=False, source=None):
    planned = list(specs(run, probes))
    keys = {chunk_path(root, x).name for x in planned}
    if root.exists():
        check(root.is_dir() and not root.is_symlink(), f"invalid chunk directory {root}")
        actual = {p.name for p in root.iterdir() if not p.name.startswith(".pending-")}
        check(actual <= keys, f"unexpected chunk in {root}")
    markers = root.parent / f"{root.name}-committed"
    marked = set()
    if markers.exists():
        check(markers.is_dir() and not markers.is_symlink(), "invalid checkpoint directory")
        marked = {p.name for p in markers.iterdir() if not p.name.startswith(".pending-")}
    actual = actual if root.exists() else set()
    check(marked <= actual, f"missing committed chunk in {root}")
    ordered = [chunk_path(root, x).name for x in planned]
    check(actual == set(ordered[:len(actual)]), f"checkpoint range gap in {root}")
    unmarked = actual - marked
    if partial and len(unmarked) == 1:
        # A process can stop after atomically installing a complete chunk but
        # before installing its marker. Validate the payload before adoption.
        key = ordered[len(actual) - 1]
        check(unmarked == {key}, "checkpoint out of order")
        path = root / key
        spec = planned[len(actual) - 1]
        receipt = read(path / "receipt.json")
        check(receipt["spec"] == spec and receipt["run_sha256"] == run_hash
              and receipt["source_sha256"] == (None if source is None else source[key])
              and receipt["data_sha256"] == digest(path / "data.npz"),
              "unmarked chunk checksum or identity mismatch")
        validate_arrays(spec, load_npz(path / "data.npz"), scored=source is not None)
        commit_marker(root, path)
    else:
        check(not unmarked, f"missing committed checkpoint marker in {root}")
    rows, receipts = [], {}
    seen = {k: set() for k in ("observation_hash", "noise_hash", "foreground_hash")}
    for spec in planned:
        location = chunk_path(root, spec)
        if not location.exists() and partial:
            continue
        a, receipt = load_chunk(root, spec, run_hash, None if source is None else source[location.name])
        for key, expected in seen.items():
            if key in a:
                check(not expected.intersection(a[key]), f"duplicated {key} across chunks")
                expected.update(a[key])
        rows.append((spec, a))
        receipts[location.name] = receipt
    return rows, receipts


def assert_probe_lineage(rows, probe_rows):
    first = {(x["center"], x["law"]): a for x, a in probe_rows}
    for spec, a in rows:
        if spec["start"] != 0:
            continue
        probe = first[(spec["center"], spec["law"])]
        for key in ("y", "observation_hash", "noise_hash", "foreground_hash"):
            check(np.array_equal(a[key][:1], probe[key]), f"registered row reuse mismatch {key}")
        for key in ("C", "C_score"):
            check(np.array_equal(a[key], probe[key]), f"registered covariance mismatch {key}")


def stage_marker(out, stage):
    return out / "stage-committed" / stage


def read_stage(out, stage, bindings, run):
    location = out / stage
    check(location.is_dir() and not location.is_symlink(), f"missing prerequisite {stage}")
    path = location / "receipt.json"
    receipt = read(path)
    receipt_hash = digest(path)
    marker = stage_marker(out, stage) / "receipt.json"
    check(read(marker) == {"stage_receipt_sha256": receipt_hash}, f"{stage} receipt checksum mismatch")
    check(receipt["bindings"] == bindings, f"{stage} input lineage mismatch")
    files = {p.name: digest(p) for p in location.iterdir() if p.name != "receipt.json"}
    check(receipt["artifacts"] == files, f"{stage} artifact checksum mismatch")
    check(not receipt["error"], f"{stage} invalid required evaluation")
    check(type(receipt["result"]["passed"]) is bool, f"{stage} invalid decision")
    if run["mode"] == "formal" or stage in ("lc1", "lc4"):
        check(receipt["result"]["passed"], f"{stage} scientific gate failed")
    else:
        check(receipt["result"]["execution_passed"], f"{stage} rehearsal numerical audit failed")
    return receipt_hash


def budget(P, plan, start, previous=0.):
    seconds = monotonic() - start
    rss = P["R"]["rss"]()
    check(seconds + previous <= plan["resources"]["stage_seconds"], "wall-clock envelope exceeded")
    check(rss <= plan["resources"]["max_rss_gib"] * 2**30, "RSS envelope exceeded")
    return seconds, rss


def committed_seconds(root):
    return sum(read(p / "receipt.json")["wall_seconds"] for p in root.iterdir()
               if not p.name.startswith(".pending-")) if root.is_dir() else 0.


def generation(P, s, plan, out, run, run_hash, probes, maximum):
    root = out / ("probes" if probes else "chunks")
    rows, existing = inventory(root, run, run_hash, probes=probes, partial=True)
    probe_rows = [] if probes else inventory(out / "probes", run, run_hash, probes=True)[0]
    if not probes:
        assert_probe_lineage(rows, probe_rows)
    prior = {(spec["center"], spec["law"]): a for spec, a in probe_rows}
    to_do = [spec for spec in specs(run, probes) if chunk_path(root, spec).name not in existing]
    if not to_do:
        return
    start = monotonic()
    previous = committed_seconds(root)
    gen = runpy.run_path(str(HERE / COMPANIONS[1]))["make_generator"](
        P, s, {law: run["namespaces"][law] for law in ("G", "P")})
    for spec in to_do[:maximum]:
        tick = start if spec is to_do[0] else monotonic()
        center, law, first, last = (spec[k] for k in ("center", "law", "start", "stop"))
        prepend = not probes and first == 0
        a = gen(center, law, 1 if prepend else first, last)
        if prepend:
            probe = prior[(center, law)]
            J = P["J"]
            factor = J.covariance_factor(probe["C"])
            for key in ("C", "C_score"):
                delta = a[key] - probe[key]
                delta = delta[None] if key == "C" else delta
                check(max(np.max(np.abs(J.whiten_covariance(d, *factor))) for d in delta) < 1e-10,
                      f"probe covariance numerically inconsistent: {key}")
                a[key] = probe[key]
            for key in ("replicate", "y", "observation_hash", "noise_hash", "foreground_hash"):
                a[key] = np.concatenate((probe[key], a[key]), axis=0)
        budget(P, plan, start, previous)
        save_chunk(root, spec, run_hash, a, monotonic() - tick)
    saved, _ = inventory(root, run, run_hash, probes=probes, partial=True)
    if not probes:
        assert_probe_lineage(saved, probe_rows)


def scientific(out, stage, bindings, P, s, plan, evaluate):
    start = monotonic()
    error = None
    with transaction(out / stage) as temp:
        try:
            result = evaluate(temp)
            check(type(result["passed"]) is bool, "stage decision absent")
            previous = 0.
            if stage == "lc3":
                previous = committed_seconds(out / "chunks") + committed_seconds(out / "scores")
            seconds, rss = budget(P, plan, start, previous)
        except (OSError, ValueError, AssertionError, RuntimeError, FloatingPointError) as exc:
            result = {"passed": False, "classification": "invalid_required_evaluation"}
            error = str(exc)
            seconds, rss = monotonic() - start, P["R"]["rss"]()
        write(temp / "receipt.json", dict(bindings=bindings, result=result, error=error,
              wall_seconds=seconds, peak_rss_bytes=rss,
              artifacts={p.name: digest(p) for p in temp.iterdir()}))
    # With no valid stage marker, downstream commands must refuse. A process
    # interruption here leaves the scientific attempt available for review.
    with transaction(stage_marker(out, stage)) as temp:
        write(temp / "receipt.json", {"stage_receipt_sha256": digest(out / stage / "receipt.json")})
    check(error is None, f"{stage} invalid required evaluation: {error}")


def score_chunks(out, run, run_hash, plan, P, s, input_rows, input_receipts, maximum):
    root = out / "scores"
    _, existing = inventory(root, run, run_hash, partial=True, source=input_receipts)
    pending = [(spec, a) for spec, a in input_rows if chunk_path(root, spec).name not in existing]
    S = runpy.run_path(str(HERE / COMPANIONS[2]))
    if pending:
        start = monotonic()
        previous = committed_seconds(root) + committed_seconds(out / "chunks")
        op, w = P["models"](s)
        online = P["kernel"]()
        for spec, a in pending[:maximum]:
            tick = start if spec is pending[0][0] else monotonic()
            values = S["score_chunk"](P, s, op, w, online, spec, a)
            check(np.array_equal(values["observation_hash"], a["observation_hash"]),
                  "score-to-observation mismatch")
            budget(P, plan, start, previous)
            save_chunk(root, spec, run_hash, values, monotonic() - tick,
                       input_receipts[chunk_path(out / "chunks", spec).name])
    return len(pending) <= (maximum if maximum is not None else len(pending))


def check_source_scores(input_rows, scores):
    check(len(scores) == len(input_rows), "score denominator mismatch")
    for (spec, a), (scored, b) in zip(input_rows, scores, strict=True):
        check(scored == spec and np.array_equal(b["observation_hash"], a["observation_hash"]),
              "score row lineage mismatch")


def stage_bindings(out, target, run, run_hash):
    probe_rows, probe_receipts = inventory(out / "probes", run, run_hash, probes=True)
    bindings = {"run_sha256": run_hash, "probe_receipts": probe_receipts}
    if target == "lc1":
        return bindings, probe_rows, [], {}
    bindings["lc1"] = read_stage(out, "lc1", dict(bindings), run)
    if target == "lc2":
        return bindings, probe_rows, [], {}
    bindings["lc2"] = read_stage(out, "lc2", dict(bindings), run)
    if target == "generate":
        return bindings, probe_rows, [], {}
    input_rows, inputs = inventory(out / "chunks", run, run_hash)
    assert_probe_lineage(input_rows, probe_rows)
    bindings["chunk_receipts"] = inputs
    if target == "lc3":
        return bindings, probe_rows, input_rows, inputs
    scores, receipts = inventory(out / "scores", run, run_hash, source=inputs)
    check_source_scores(input_rows, scores)
    bindings["score_receipts"] = receipts
    bindings["lc3"] = read_stage(out, "lc3", dict(bindings), run)
    if target == "verify":
        bindings["lc4"] = read_stage(out, "lc4", dict(bindings), run)
    return bindings, probe_rows, input_rows, inputs


def run_command(args, out, run, run_hash, P, s, plan):
    command = args.command
    if command == "probe":
        generation(P, s, plan, out, run, run_hash, True, args.max_chunks)
        return
    bindings, probes, input_rows, inputs = stage_bindings(out, command, run, run_hash)
    if command == "generate":
        generation(P, s, plan, out, run, run_hash, False, args.max_chunks)
        return
    if command == "verify":
        print(json.dumps(bindings, sort_keys=True))
        return
    if command == "lc3":
        if (out / "lc3-failure").exists():
            raise ValueError("prior LC3 required evaluation failed; see lc3-failure/receipt.json")
        try:
            done = score_chunks(out, run, run_hash, plan, P, s, input_rows, inputs, args.max_chunks)
        except (ArithmeticError, np.linalg.LinAlgError) as exc:
            with transaction(out / "lc3-failure") as temp:
                write(temp / "receipt.json", dict(
                    bindings=bindings, classification="invalid_required_evaluation",
                    intended_rows=sum(x["count"] for x in run["counts"]), error=str(exc)))
            raise
        if not done:
            return
        scores, receipts = inventory(out / "scores", run, run_hash, source=inputs)
        check_source_scores(input_rows, scores)
        bindings["score_receipts"] = receipts
        if (out / command).exists():
            read_stage(out, command, bindings, run)
            return
        S = runpy.run_path(str(HERE / COMPANIONS[2]))
        evaluate = lambda temp: S["finish_lc3"](temp, P, s, plan, scores, input_rows,
                                                rehearsal=run["mode"] == "rehearsal")
    else:
        S = runpy.run_path(str(HERE / COMPANIONS[0]))
        observations = {(spec["center"], spec["law"]): a["y"] for spec, a in probes}
        kwargs = {"rehearsal": run["mode"] == "rehearsal"}
        if command == "lc2":
            kwargs["mixture_namespace"] = run["namespaces"]["mixture"]
        if (out / command).exists():
            read_stage(out, command, bindings, run)
            return
        evaluate = lambda temp: S[command](temp, s, observations, **kwargs)
    scientific(out, command, bindings, P, s, plan, evaluate)
    read_stage(out, command, bindings, run)


def resource_preflight(out, plan):
    resource = plan["resources"]
    # Check the bounded process settings before the physical simulator or JAX
    # evaluates a row. The scheduler can further restrict available CPUs.
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        value = os.environ.get(key, "")
        check(value.isdecimal() and 0 < int(value) <= resource["cpu_threads"],
              f"set {key} within registered thread budget")
    existing = next(path for path in (out, *out.parents) if path.exists())
    check(shutil.disk_usage(existing).free >= resource["scratch_minimum_bytes"], "insufficient scratch space")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("init", "probe", "generate", "verify", *ORDER))
    parser.add_argument("--mode", choices=("rehearsal", "formal"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan-sha256")
    parser.add_argument("--max-chunks", type=int)
    args = parser.parse_args()
    out = args.out.resolve()
    check(args.max_chunks is None or (args.max_chunks > 0 and args.command in ("probe", "generate", "lc3")),
          "invalid chunk limit")
    if args.mode == "formal":
        check(out == FORMAL_ROOT and args.out.absolute() == out, "formal run requires registered output path")
        check(args.plan_sha256 == PLAN_SHA, "formal plan SHA-256 required")
    else:
        check(out != FORMAL_ROOT and FORMAL_ROOT not in out.parents, "formal output unavailable to rehearsal")
        check(args.plan_sha256 in (None, PLAN_SHA), "plan SHA-256 mismatch")
    for path, sha256 in PINNED.items():
        check(digest(path) == sha256, f"frozen input checksum mismatch {path}")
    plan = read(PREP / "confirmation-plan.json")
    check(read(PREP / "replay.json")["plan_sha256"] == PLAN_SHA, "upstream plan lineage mismatch")
    if args.command in ("init", "probe", "generate", *ORDER):
        resource_preflight(out, plan)
    run = expected_run(args.mode, plan)
    if args.command == "init":
        check(not out.exists() or (out.is_dir() and (out / "run.json").is_file()),
              "run path already contains unregistered content")
    else:
        check((out / "run.json").is_file(), "missing run registration")
    P = runpy.run_path(str(SCRIPTS / "run-tdcii-p66-lc58-prep.py"))
    s = P["setup"]()
    check(run["weights"] == s["weights"] and run["lambda_value"] == s["cfg"]["lambda"],
          "weight identity mismatch")
    if args.command == "init" and not out.exists():
        with transaction(out) as temp:
            write(temp / "run.json", run)
    run_file = out / "run.json"
    check(read(run_file) == run, "run manifest or executor identity mismatch")
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command != "init":
            run_command(args, out, run, digest(run_file), P, s, plan)
        else:
            print(json.dumps({"registered": True, "mode": run["mode"], "rows": sum(
                c["count"] for c in run["counts"]), "plan_sha256": PLAN_SHA}, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, AssertionError, RuntimeError, KeyError, FloatingPointError) as exc:
        sys.exit(f"LC5.8 refused: {exc}")
