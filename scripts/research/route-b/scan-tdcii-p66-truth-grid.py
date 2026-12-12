#!/usr/bin/env python3
"""Frozen, chain-independent same-observation truth slices of A and B."""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import runpy
import time

import numpy as np

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]
CONFIG = ROOT / "configs/research/route-b/tdcii-p66-truth-grid.json"
PREPARE = runpy.run_path(str(HERE.with_name("prepare-tdcii-p66.py")))


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def register(out):
    cfg = read(CONFIG)
    _, matrix, _, _ = PREPARE["registry"]()
    archive = ROOT / cfg["target_archive"]
    labels = matrix["prior"]["parameter_order"]
    bounds = np.asarray(matrix["prior"]["bounds_code"])
    truth = np.asarray(matrix["fixed_registered_points"][cfg["observation_index"]])
    groups = read(archive / "registry.json")["observations"]
    group, = [g for g in groups if g["id"] == cfg["observation_id"]]
    if group["index"] != cfg["observation_index"] or cfg["locked_test_access"]:
        raise ValueError("Observation identity or locked split mismatch")
    admission = read(archive / "admission.json")
    bindings = {}
    for cell in cfg["cells"]:
        for index, suffix in ((None, "A-matched"), (0, "B-linear"), (1, "B-linear-seed2")):
            key = f"{cell}-{suffix}"
            receipt = archive / "targets" / f"{key}.json"
            report = read(receipt)
            spec = report["contract"]
            if admission["receipt_sha256"][key] != digest(receipt) or not report["qualified"]:
                raise ValueError(f"Unqualified target: {key}")
            bundle = archive / "observation" / f"{cell}-{spec['run']['method']}.npz"
            if digest(bundle) != spec["archive_sha256"]:
                raise ValueError("Observation archive changed")
            if index is not None:
                if spec["weight_index"] != index or digest(ROOT / spec["weights"]["path"]) != spec["weights"]["sha256"]:
                    raise ValueError("Actual model weights changed")
            bindings[key] = {"receipt_path": str(receipt.relative_to(ROOT)), "receipt_sha256": digest(receipt),
                             "contract": spec, "actual_weights": spec.get("weights"), "weight_index": index}
        with np.load(archive / "observation" / f"{cell}-A-matched.npz") as a, np.load(archive / "observation" / f"{cell}-B-linear.npz") as b:
            for field in ("fft_xyz", "frequency_hz"):
                np.testing.assert_array_equal(a[field], b[field])
        a = bindings[f"{cell}-A-matched"]["contract"]
        for suffix in ("B-linear", "B-linear-seed2"):
            b = bindings[f"{cell}-{suffix}"]["contract"]
            for field in ("fft_values_sha256", "prior", "reference_context", "generation_sha256"):
                if a[field] != b[field]:
                    raise ValueError(f"A/B input mismatch: {field}")

    points, memo, axes, surfaces, derivatives = {}, {}, [], [], []

    def add(theta, *, production=False, terminal=False):
        theta = np.asarray(theta, dtype=float)
        if np.any(theta < bounds[:, 0]) or np.any(theta > bounds[:, 1]) or not np.isfinite(theta).all():
            raise ValueError("Out-of-domain coordinate")
        key = tuple(theta)
        if key not in memo:
            pid = f"p{len(points):05d}"
            memo[key] = pid
            points[pid] = {"theta": theta.tolist(), "production_check": False, "terminal_check": False}
        pid = memo[key]
        points[pid]["production_check"] |= bool(production)
        points[pid]["terminal_check"] |= bool(terminal)
        return pid

    anchor = add(truth, production=True, terminal=True)
    for i, label in enumerate(labels):
        half = cfg["local_half_prior_fraction"] * np.diff(bounds[i]).item()
        local = np.unique(np.r_[np.linspace(max(bounds[i, 0], truth[i]-half), min(bounds[i, 1], truth[i]+half), cfg["local_points"]), truth[i]])
        wide = np.unique(np.r_[np.linspace(*bounds[i], cfg["wide_points"]), truth[i]])
        for view, grid in (("local", local), ("wide", wide)):
            ids = []
            for j, value in enumerate(grid):
                theta = truth.copy(); theta[i] = value
                ids.append(add(theta, production=True, terminal=(view == "local" and j in (0, len(grid)-1))))
            axes.append({"parameter": label, "axis": i, "view": view, "x": grid.tolist(), "ids": ids})
        h = 2*half/(cfg["local_points"]-1)
        derivative_ids = {}
        for scale in (1., .5):
            for sign in (-1, 1):
                theta = truth.copy();theta[i] += sign*scale*h
                derivative_ids[f"{sign}:{scale}"] = add(theta, production=True)
        derivatives.append({"parameter": label, "axis": i, "h": h, "ids": derivative_ids})
    one_d_ids = list(points)
    for pair in cfg["pairs"]:
        i, j = [labels.index(x) for x in pair]
        grids = [np.unique(np.r_[np.linspace(*bounds[k], cfg["two_dimensional_points_per_axis"]), truth[k]]) for k in (i, j)]
        selected = [set(np.rint(np.linspace(0, len(v)-1, 5)).astype(int)) | {int(np.flatnonzero(v == truth[k])[0])} for v, k in zip(grids, (i, j))]
        ids = []
        for iy, vy in enumerate(grids[1]):
            line = []
            for ix, vx in enumerate(grids[0]):
                theta = truth.copy(); theta[i] = vx;theta[j] = vy
                corner = ix in (0,len(grids[0])-1) and iy in (0,len(grids[1])-1)
                line.append(add(theta, production=ix in selected[0] and iy in selected[1], terminal=corner))
            ids.append(line)
        surfaces.append({"parameters": pair, "axes": [i,j], "x": grids[0].tolist(), "y": grids[1].tolist(), "ids": ids, "view": "wide"})
    files = {str(HERE.relative_to(ROOT)): digest(HERE), str(CONFIG.relative_to(ROOT)): digest(CONFIG),
             "configs/research/route-b/tdcii-p6-matrix.json": digest(PREPARE["PLAN"])}
    result = {"schema": "tdcii-truth-grid-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
              "protocol": cfg, "files": files, "parameter_order": labels, "bounds": bounds.tolist(),
              "truth": truth.tolist(), "anchor_id": anchor, "points": points, "one_d_ids": one_d_ids,
              "axes": axes, "surfaces": surfaces, "derivatives": derivatives, "bindings": bindings,
              "count": len(points), "one_d_count": len(one_d_ids),
              "production_validation_count": sum(p["production_check"] for p in points.values()),
              "terminal_validation_count": sum(p["terminal_check"] for p in points.values()),
              "solver": matrix["solver"], "observation": matrix["observation"],
              "actual_weight_identity_rule": "Use weight_index and contract.weights. contract.run contains the default registered slot; it does not override the actual second-seed weights."}
    out.mkdir(parents=True, exist_ok=True)
    with (out / "registry.json").open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False);stream.write("\n")
    print({k: result[k] for k in ("count", "one_d_count", "production_validation_count", "terminal_validation_count")}, flush=True)


def check_registry(out):
    path = out / "registry.json"
    r = read(path)
    for name, expected in r["files"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Frozen implementation/configuration changed: {name}")
    return r


def evaluate(out, cell, index, stage):
    registry = check_registry(out)
    archive = ROOT / registry["protocol"]["target_archive"]
    key = f"{cell}-B-linear" + ("-seed2" if index else "")
    binding = registry["bindings"][key]
    spec = binding["contract"]
    if digest(ROOT / binding["receipt_path"]) != binding["receipt_sha256"]:
        raise ValueError("Target receipt changed")
    actual, _, _, _, target = PREPARE["bind"](archive / "observation", registry["protocol"]["observation_id"], cell, "B-linear", spec["generation_sha256"], index)
    if actual != spec:
        raise ValueError("Runtime target differs from frozen qualification")
    a_spec = registry["bindings"][f"{cell}-A-matched"]["contract"]
    actual_a, _, gaussian, _, _ = PREPARE["bind"](archive / "observation", registry["protocol"]["observation_id"], cell, "A-matched", a_spec["generation_sha256"])
    if actual_a != a_spec:
        raise ValueError("A target identity changed")
    rows_path = out / "rows" / f"{cell}-seed{index}.jsonl"
    rows_path.parent.mkdir(parents=True, exist_ok=True)
    registry_hash = digest(out / "registry.json")
    seen = set()
    if rows_path.exists():
        for line in rows_path.read_text().splitlines():
            row = json.loads(line)
            if row["registry_sha256"] != registry_hash or row["cell"] != cell or row["weight_index"] != index:
                raise ValueError("Resume identity mismatch")
            if row["point_id"] in seen or row["theta"] != registry["points"][row["point_id"]]["theta"]:
                raise ValueError("Duplicate/changed resume coordinate")
            seen.add(row["point_id"])
    wanted = set(registry["one_d_ids"]) if stage == "1d" else set(registry["points"])
    settings = {"strict": target.tight, "production": target.fast,
                "middle": replace(target.fast, **registry["solver"]["strict"]),
                "terminal": replace(target.tight, terminal_time=registry["solver"]["terminal_sensitivity_time"])}
    session_start = time.perf_counter()
    count = 0
    with rows_path.open("a", buffering=1) as stream:
        for pid, point in registry["points"].items():
            if pid not in wanted or pid in seen:
                continue
            theta = np.asarray(point["theta"])
            row = {"point_id": pid, "theta": point["theta"], "cell": cell, "weight_index": index,
                   "registry_sha256": registry_hash, "weight_sha256": spec["weights"]["sha256"], "evaluations": {}}
            begin = time.perf_counter()
            try:
                row["log_a"] = float(gaussian(theta))
            except Exception as error:
                row["gaussian_failure"] = f"{type(error).__name__}: {error}"
            for mode, config in settings.items():
                if mode == "production" and not point["production_check"]:
                    continue
                if mode in ("middle", "terminal") and not point["terminal_check"]:
                    continue
                start = time.perf_counter()
                try:
                    value = target.evaluate(theta, config)
                    entry = {"log_a": float(value.log_g), "log_b": float(value.log_b), "log_r": float(value.log_r), "nfe": value.nfe}
                    if not np.isfinite(list(entry.values())).all():
                        raise ValueError("Nonfinite likelihood")
                except Exception as error:
                    entry = {"failure": f"{type(error).__name__}: {error}"}
                entry["seconds"] = time.perf_counter()-start
                row["evaluations"][mode] = entry
            row["seconds"] = time.perf_counter()-begin
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            count += 1
            if count % 25 == 0 or pid == registry["anchor_id"]:
                print(cell, index, stage, pid, "completed", count, "seconds", round(time.perf_counter()-session_start, 2), flush=True)
    write(out / "timing" / f"{cell}-seed{index}-{stage}.json", {"registry_sha256": registry_hash,
          "cell": cell, "weight_index": index, "stage": stage, "new_points": count,
          "process_seconds": time.perf_counter()-session_start,
          "versions": {k: version(k) for k in ("numpy", "scipy", "jax", "jaxlib")},
          "solver_settings": {k: vars(v) for k,v in settings.items()}, "backend": "cpu", "x64": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "1d", "all"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cell", choices=("G", "P"))
    parser.add_argument("--weight-index", type=int, choices=(0, 1))
    args = parser.parse_args()
    if args.stage == "register":
        register(args.output)
    else:
        if args.cell is None or args.weight_index is None:
            parser.error("Evaluation requires cell and weight index")
        evaluate(args.output, args.cell, args.weight_index, args.stage)


if __name__ == "__main__":
    main()
