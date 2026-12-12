#!/usr/bin/env python3
"""Independent, read-only verification of the frozen truth-grid artifacts.

Imports no project/runner code and performs no likelihood evaluation.
Only the requested JSON receipt is written.
"""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


SCHEMA = "tdcii-truth-grid-independent-verification-v1"
EXPECTED_NAMES = ["N_acc_amp", "delta_x_amp", "log_A1", "alpha1", "log_A2", "alpha2",
                  "log_Omega_ast", "alpha_ast", "log_Omega_0", "log_fp"]
EXPECTED_PAIRS = [["alpha2", "alpha_ast"], ["log_Omega_ast", "alpha_ast"],
                  ["log_Omega_0", "log_fp"], ["N_acc_amp", "log_Omega_ast"]]
EXPECTED_SEEDS = [2605683, 2605681]


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def same(left, right, message):
    require(np.array_equal(np.asarray(left), np.asarray(right)), message)


def verify_registry(root, output):
    reg_path = output / "registry.json"
    reg = read(reg_path)
    cfg_path = root / "configs/research/route-b/tdcii-p66-truth-grid.json"
    cfg = read(cfg_path)
    matrix_path = root / "configs/research/route-b/tdcii-p6-matrix.json"
    matrix = read(matrix_path)
    require(reg["schema"] == "tdcii-truth-grid-v1", "Unknown registry schema")
    require(reg["protocol"] == cfg, "Registered protocol differs from configuration")
    require(cfg["observation_id"] == "tdcii-p6-gp-development-000001" and cfg["observation_index"] == 1,
            "Unexpected observation")
    require(cfg["cells"] == ["G", "P"] and cfg["weight_indices"] == [0, 1], "Unexpected cells/seeds")
    require(cfg["pairs"] == EXPECTED_PAIRS, "Unexpected two-dimensional axes")
    require(cfg["truth_explicitly_inserted"] is True and cfg["locked_test_access"] is False,
            "Truth insertion or locked-data scope changed")
    require(cfg["sampling_paused"] is True and cfg["posterior_chain_required"] is False,
            "Grid unexpectedly depends on posterior sampling")
    expected_files = {"scripts/research/route-b/scan-tdcii-p66-truth-grid.py",
                      "configs/research/route-b/tdcii-p66-truth-grid.json",
                      "configs/research/route-b/tdcii-p6-matrix.json"}
    require(set(reg["files"]) == expected_files, "Incomplete frozen implementation/configuration hashes")
    for path, expected in reg["files"].items():
        require(digest(root / path) == expected, f"Changed frozen source: {path}")
    # Bind the full tracked package, including indirect model/physics imports.
    # This is provenance checking only, without importing or executing them.
    tracked = {p for p in subprocess.check_output(
        ["git", "ls-files", "--", "src/sgwb_diffusion"], cwd=root, text=True).splitlines() if p.endswith(".py")}
    frozen_paths = {p for p in subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", cfg["source_commit"], "--", "src/sgwb_diffusion"],
        cwd=root, text=True).splitlines() if p.endswith(".py")}
    require(tracked == frozen_paths and bool(tracked), "Tracked numerical package paths changed from source_commit")
    numerical_paths = ["scripts/research/route-b/prepare-tdcii-p66.py",
                       "scripts/research/route-b/run-tdcii-p6-gp-sampler.py", *sorted(tracked)]
    numerical_hashes = {}
    for path in numerical_paths:
        frozen = subprocess.check_output(["git", "show", cfg["source_commit"] + ":" + path], cwd=root)
        current = (root / path).read_bytes()
        require(current == frozen, f"Numerical implementation changed from source_commit: {path}")
        numerical_hashes[path] = sha256(current).hexdigest()
    require(reg["parameter_order"] == matrix["prior"]["parameter_order"] == EXPECTED_NAMES,
            "Parameter ordering mismatch")
    bounds = np.asarray(matrix["prior"]["bounds_code"], dtype=float)
    truth = np.asarray(matrix["fixed_registered_points"][1], dtype=float)
    same(reg["bounds"], bounds, "Changed registered prior bounds")
    same(reg["truth"], truth, "Registered truth does not equal fixed_registered_points[1]")
    require(reg["observation"] == matrix["observation"] and reg["solver"] == matrix["solver"],
            "Observation/solver contract changed")
    require(reg["observation"]["shape"] == [2, 395, 3] and reg["observation"]["days"] == 2,
            "Observation dimensions/duration changed")
    require(2 * int(np.prod(reg["observation"]["shape"])) == 4740, "Expected 4740 real dimensions")

    # Independently derive the required coordinates and validation flags from the
    # protocol, then check every registered coordinate and membership.
    points = reg["points"]
    require(len(points) == reg["count"], "Incorrect registered point count")
    coords = {pid: np.asarray(p["theta"], dtype=float) for pid, p in points.items()}
    for pid, theta in coords.items():
        require(theta.shape == (10,) and np.isfinite(theta).all(), f"Invalid theta: {pid}")
        require(np.all((theta >= bounds[:, 0]) & (theta <= bounds[:, 1])), f"Outside prior: {pid}")
    require(len({tuple(v) for v in coords.values()}) == len(coords), "Duplicate point coordinates")
    same(coords[reg["anchor_id"]], truth, "Incorrect truth anchor")
    required_ids = {reg["anchor_id"]}
    production = set(required_ids)
    terminal = set(required_ids)

    def check_point(pid, free, values, where):
        require(pid in coords, f"Unknown point ID at {where}: {pid}")
        expected = truth.copy()
        expected[list(free)] = values
        same(coords[pid], expected, f"Changed coordinate/fixed truth at {where}: {pid}")
        required_ids.add(pid)

    expected_axis_keys = {(i, view) for i in range(10) for view in ["local", "wide"]}
    require(len(reg["axes"]) == 20 and {(a["axis"], a["view"]) for a in reg["axes"]} == expected_axis_keys,
            "Missing/duplicate one-dimensional scans")
    axis_dimensions = []
    for axis in reg["axes"]:
        i, view = axis["axis"], axis["view"]
        require(axis["parameter"] == EXPECTED_NAMES[i], "One-dimensional axis label mismatch")
        half = cfg["local_half_prior_fraction"] * (bounds[i, 1] - bounds[i, 0])
        ends = (max(bounds[i, 0], truth[i] - half), min(bounds[i, 1], truth[i] + half)) if view == "local" else bounds[i]
        count = cfg["local_points"] if view == "local" else cfg["wide_points"]
        expected_grid = np.unique(np.append(np.linspace(*ends, count), truth[i]))
        same(axis["x"], expected_grid, f"Changed {view} grid: {EXPECTED_NAMES[i]}")
        require(len(axis["ids"]) == len(expected_grid), "One-dimensional ID/grid length mismatch")
        for pid, value in zip(axis["ids"], expected_grid):
            check_point(pid, [i], [value], f"{view}/{EXPECTED_NAMES[i]}")
        production.update(axis["ids"])
        if view == "local":
            terminal.update([axis["ids"][0], axis["ids"][-1]])
        require(reg["anchor_id"] in axis["ids"], "Truth missing from one-dimensional scan")
        axis_dimensions.append({"axis": EXPECTED_NAMES[i], "view": view, "points": len(expected_grid)})

    require(len(reg["derivatives"]) == 10 and {d["axis"] for d in reg["derivatives"]} == set(range(10)),
            "Missing/duplicate derivative checks")
    for derivative in reg["derivatives"]:
        i = derivative["axis"]
        h = 2 * cfg["local_half_prior_fraction"] * (bounds[i, 1] - bounds[i, 0]) / (cfg["local_points"] - 1)
        require(derivative["parameter"] == EXPECTED_NAMES[i] and derivative["h"] == h,
                "Incorrect derivative label/spacing")
        require(set(derivative["ids"]) == {"-1:1.0", "1:1.0", "-1:0.5", "1:0.5"},
                "Incorrect derivative stencil")
        for label, pid in derivative["ids"].items():
            sign, scale = map(float, label.split(":"))
            check_point(pid, [i], [truth[i] + sign * scale * h], f"derivative/{EXPECTED_NAMES[i]}/{label}")
            production.add(pid)
    one_d = set(required_ids)
    require(len(reg["one_d_ids"]) == len(set(reg["one_d_ids"])) == reg["one_d_count"],
            "Duplicate/wrong one-dimensional point count")
    require(set(reg["one_d_ids"]) == one_d, "One-dimensional point registry is incomplete")

    require(len(reg["surfaces"]) == 4 and [s["parameters"] for s in reg["surfaces"]] == EXPECTED_PAIRS,
            "Missing/reordered two-dimensional surfaces")
    surface_dimensions = []
    for surface in reg["surfaces"]:
        ii = [EXPECTED_NAMES.index(name) for name in surface["parameters"]]
        require(surface["axes"] == ii and surface["view"] == "wide", "Two-dimensional axis/view mismatch")
        grids = [np.unique(np.append(np.linspace(*bounds[i], cfg["two_dimensional_points_per_axis"]), truth[i])) for i in ii]
        same(surface["x"], grids[0], "Incorrect surface x-grid")
        same(surface["y"], grids[1], "Incorrect surface y-grid")
        ids = np.asarray(surface["ids"])
        require(ids.shape == (len(grids[1]), len(grids[0])), "Surface must index [y][x]")
        selected = [{int(round(x)) for x in np.linspace(0, len(g)-1, 5)} | {int(np.where(g == truth[i])[0][0])}
                    for g, i in zip(grids, ii)]
        for iy, y in enumerate(grids[1]):
            for ix, x in enumerate(grids[0]):
                pid = str(ids[iy, ix])
                check_point(pid, ii, [x, y], f"surface/{surface['parameters']}/{iy}/{ix}")
                if ix in selected[0] and iy in selected[1]:
                    production.add(pid)
                if ix in (0, len(grids[0])-1) and iy in (0, len(grids[1])-1):
                    terminal.add(pid)
        require(reg["anchor_id"] in ids, "Truth missing from surface")
        surface_dimensions.append({"parameters": surface["parameters"], "shape_y_x": list(ids.shape)})
    require(set(points) == required_ids, "Registered points are missing or not referenced by any scan")
    for pid, point in points.items():
        require(type(point["production_check"]) is bool and point["production_check"] == (pid in production),
                f"Incorrect production-validation flag: {pid}")
        require(type(point["terminal_check"]) is bool and point["terminal_check"] == (pid in terminal),
                f"Incorrect terminal-validation flag: {pid}")
    require(reg["production_validation_count"] == len(production) and reg["terminal_validation_count"] == len(terminal),
            "Incorrect validation counts")

    archive = root / cfg["target_archive"]
    admission = read(archive / "admission.json")
    generation = read(archive / "observation/generation.json")
    group, = [g for g in read(archive / "registry.json")["observations"] if g["id"] == cfg["observation_id"]]
    require(group["index"] == 1 and group["role"] == "gp_development", "Wrong observation registry group")
    require(generation["realization_id"] == cfg["observation_id"] and generation["truth_is_separate"] is True
            and generation["p5_locked_read"] is False and generation["config_sha256"] == digest(matrix_path),
            "Generation identity/split mismatch")
    expected_bindings = {f"{c}-{m}" for c in ["G", "P"] for m in ["A-matched", "B-linear", "B-linear-seed2"]}
    require(set(reg["bindings"]) == expected_bindings, "Missing/extra target bindings")
    identities = {}
    for key, binding in reg["bindings"].items():
        receipt_path = root / binding["receipt_path"]
        require(digest(receipt_path) == binding["receipt_sha256"] == admission["receipt_sha256"][key],
                f"Receipt/admission hash mismatch: {key}")
        receipt = read(receipt_path)
        spec = receipt["contract"]
        require(receipt["qualified"] is True and binding["contract"] == spec, f"Unqualified/changed target: {key}")
        cell = key[0]
        method = "A-matched" if "A-matched" in key else "B-linear"
        require(spec["run"]["id"] == cfg["observation_id"] and spec["run"]["cell"] == cell
                and spec["run"]["method"] == method and spec["run"]["role"] == "gp_development", "Wrong target identity")
        require(spec["prior"] == matrix["prior"] and spec["solver"] == matrix["solver"]
                and spec["reference_context"] == matrix["reference_context_sha256"], "Target numerical context changed")
        require(spec["matrix_sha256"] == digest(matrix_path)
                and spec["generation_sha256"] == digest(archive / "observation/generation.json"), "Target input hash mismatch")
        bundle = archive / "observation" / f"{cell}-{method}.npz"
        require(digest(bundle) == spec["archive_sha256"], "FFT archive hash mismatch")
        with np.load(bundle, allow_pickle=False) as data:
            fft = data["fft_xyz"]
            require(fft.shape == (2, 395, 3) and fft.dtype == np.complex128 and np.isfinite(fft).all(), "FFT shape/type/finiteness mismatch")
            require(sha256(fft.tobytes()).hexdigest() == spec["fft_values_sha256"], "FFT payload hash mismatch")
        if method == "B-linear":
            index = int(key.endswith("seed2"))
            expected = matrix["models"]["B-linear"][index]
            require(binding["weight_index"] == spec["weight_index"] == index, "Weight index mismatch")
            require(binding["actual_weights"] == spec["weights"] == expected, "Actual weight metadata mismatch")
            weight_path = root / expected["path"]
            require(digest(weight_path) == expected["sha256"], "Actual weight file hash mismatch")
            with np.load(weight_path, allow_pickle=False) as data:
                identity = json.loads(data["identity"].item())
            require(identity["seed"] == EXPECTED_SEEDS[index] and identity["updates"] == 20000
                    and identity["model"] == "B-affine-VP+same-basis-linear"
                    and identity["whitening_sha256"] == spec["whitening_sha256"], "Actual weight identity mismatch")
            identities[key] = {"weight_index": index, "training_seed": identity["seed"], "data_seed": identity["data_seed"],
                               "actual_weights_sha256": expected["sha256"],
                               "historical_slot_weights_sha256": spec["run"]["weights_sha256"]}
        else:
            require(binding["weight_index"] is None and binding["actual_weights"] is None, "A-matched has learned weights")
    for cell in ["G", "P"]:
        with np.load(archive / f"observation/{cell}-A-matched.npz", allow_pickle=False) as a, \
                np.load(archive / f"observation/{cell}-B-linear.npz", allow_pickle=False) as b:
            for field in ["fft_xyz", "frequency_hz"]:
                same(a[field], b[field], f"A/B observation mismatch: {cell}/{field}")
    return reg, {"passed": True, "registry_sha256": digest(reg_path), "count": len(points), "one_d_count": len(one_d),
                 "production_validation_count": len(production), "terminal_validation_count": len(terminal),
                 "real_dimensions": 4740, "axis_dimensions": axis_dimensions,
                 "surface_dimensions": surface_dimensions, "weight_identities": identities,
                 "numerical_source_commit": cfg["source_commit"], "numerical_source_hashes": numerical_hashes,
                 "numerical_source_count": len(numerical_hashes), "numerical_source_scope":
                 "All tracked src/sgwb_diffusion/**/*.py plus prepare-tdcii-p66.py and run-tdcii-p6-gp-sampler.py"}


def verify_rows(root, output, reg, scope):
    cfg = reg["protocol"]
    wanted = set(reg["one_d_ids"] if scope == "1d" else reg["points"])
    registry_hash = digest(output / "registry.json")
    expected_modes = lambda pid: {"strict"} | ({"production"} if reg["points"][pid]["production_check"] else set()) | \
        ({"middle", "terminal"} if reg["points"][pid]["terminal_check"] else set())
    paths = {f"{cell}-seed{index}.jsonl" for cell in ["G", "P"] for index in [0, 1]}
    require({p.name for p in (output / "rows").glob("*.jsonl")} <= paths, "Unknown row file")
    targets, indexed, bound_hashes = {}, {}, {}
    failures = []
    for cell in ["G", "P"]:
        for index in [0, 1]:
            name = f"{cell}-seed{index}"
            path = output / "rows" / (name + ".jsonl")
            binding = reg["bindings"][f"{cell}-B-linear" + ("-seed2" if index else "")]
            values, local_failures, identity_errors, base_errors = {}, [], [], []
            if path.exists():
                raw = path.read_bytes()
                require(not raw or raw.endswith(b"\n"), f"Incomplete JSONL row: {name}")
                bound_hashes[str(path.relative_to(output))] = sha256(raw).hexdigest()
                for lineno, line in enumerate(raw.splitlines(), 1):
                    row = json.loads(line)
                    pid = row["point_id"]
                    require(pid in reg["points"] and pid not in values, f"Unknown/duplicate ID: {name}:{lineno}")
                    same(row["theta"], reg["points"][pid]["theta"], f"Changed row theta: {name}/{pid}")
                    require(row["registry_sha256"] == registry_hash and row["cell"] == cell
                            and row["weight_index"] == index and row["weight_sha256"] == binding["actual_weights"]["sha256"],
                            f"Row binding mismatch: {name}/{pid}")
                    require(set(row["evaluations"]) == expected_modes(pid), f"Missing/extra evaluation modes: {name}/{pid}")
                    require(np.isfinite(row["seconds"]) and row["seconds"] >= 0, "Invalid row runtime")
                    if "gaussian_failure" in row:
                        local_failures.append({"point_id": pid, "mode": "A", "failure": row["gaussian_failure"]})
                    else:
                        require(np.isfinite(row["log_a"]), "Nonfinite A likelihood")
                    for mode, value in row["evaluations"].items():
                        require(np.isfinite(value["seconds"]) and value["seconds"] >= 0, "Invalid evaluation runtime")
                        if "failure" in value:
                            local_failures.append({"point_id": pid, "mode": mode, "failure": value["failure"]})
                            continue
                        require(np.isfinite([value[k] for k in ["log_a", "log_b", "log_r", "nfe"]]).all(), "Nonfinite evaluation")
                        require(type(value["nfe"]) is int and value["nfe"] > 0, "Invalid NFE")
                        identity_errors.append(abs(value["log_b"] - (value["log_a"] + value["log_r"])))
                        if "log_a" in row:
                            base_errors.append(abs(value["log_a"] - row["log_a"]))
                    values[pid] = row
            indexed[name] = values
            retained = {pid: row for pid, row in values.items() if pid in wanted}
            missing = sorted(wanted - set(values))
            comparisons = {}
            for mode, threshold, exclusive in [("production", cfg["pair_error_nat_max"], False),
                                                ("middle", cfg["strict_pair_error_nat_lt"], True),
                                                ("terminal", cfg["terminal_pair_sensitivity_nat_lt"], True)]:
                expected_ids = {pid for pid in wanted if mode in expected_modes(pid)}
                errors = {pid: row["evaluations"][mode]["log_r"] - row["evaluations"]["strict"]["log_r"]
                          for pid, row in retained.items() if mode in row["evaluations"]
                          and "log_r" in row["evaluations"][mode] and "log_r" in row["evaluations"]["strict"]}
                if errors:
                    imin, imax = min(errors, key=errors.get), max(errors, key=errors.get)
                    span = errors[imax] - errors[imin]
                    gate = span < threshold if exclusive else span <= threshold
                    comparisons[mode + "_vs_strict"] = {"pair_error_nat": span, "threshold_nat": threshold,
                        "exclusive": exclusive, "min_id": imin, "max_id": imax,
                        "max_absolute_error_nat": max(map(abs, errors.values())), "expected_count": len(expected_ids),
                        "observed_count": len(errors), "complete": set(errors) == expected_ids,
                        "passed": set(errors) == expected_ids and bool(gate)}
                else:
                    comparisons[mode + "_vs_strict"] = {"expected_count": len(expected_ids), "observed_count": 0,
                                                          "complete": False, "passed": False}
            identity_max = max(identity_errors, default=None)
            base_max = max(base_errors, default=None)
            identity_pass = identity_max is not None and base_max is not None and max(identity_max, base_max) <= cfg["density_identity_abs_nat_max"]
            scope_failures = [f for f in local_failures if f["point_id"] in wanted]
            result = {"model_seed": EXPECTED_SEEDS[index], "expected_count": len(wanted), "observed_count": len(retained),
                      "total_file_count": len(values), "missing_count": len(missing), "missing_ids": missing,
                      "failed_evaluations": scope_failures, "comparisons": comparisons,
                      "density_identity_max_abs_nat": identity_max, "a_base_max_abs_nat": base_max,
                      "density_identity_passed": bool(identity_pass), "complete": not missing,
                      "passed": not missing and not scope_failures and bool(identity_pass) and all(c["passed"] for c in comparisons.values())}
            targets[name] = result
            failures.extend({"target": name, **failure} for failure in scope_failures)
    cross_seed = {}
    for cell in ["G", "P"]:
        a, b = indexed[f"{cell}-seed0"], indexed[f"{cell}-seed1"]
        ids = wanted & a.keys() & b.keys()
        deltas = [abs(a[pid]["log_a"]-b[pid]["log_a"]) for pid in ids if "log_a" in a[pid] and "log_a" in b[pid]]
        maximum = max(deltas, default=None)
        cross_seed[cell] = {"compared_count": len(deltas), "expected_count": len(wanted), "maximum_A_difference_nat": maximum,
                            "passed": len(deltas) == len(wanted) and maximum is not None and maximum <= cfg["density_identity_abs_nat_max"]}
    return {"scope": scope, "raw_files": bound_hashes, "targets": targets, "cross_seed_A_identity": cross_seed,
            "complete": all(t["complete"] for t in targets.values()), "failure_count": len(failures),
            "passed": all(t["passed"] for t in targets.values()) and all(t["passed"] for t in cross_seed.values())}


def summarize_axes(output, reg):
    """Descriptive summaries only; no physical or calibration acceptance gate."""
    result = {"schema": "tdcii-truth-grid-axis-summary-v1", "registry_sha256": digest(output / "registry.json"),
              "interpretation": "Fixed-truth conditional likelihood slices; grid maxima, not continuous optima or marginal posterior estimates.",
              "G_control_scope": "G uses Gaussian source amplitudes and Gaussian time-domain stationary draws. A-matched is a day/frequency proper-complex block reference, not the full G joint distribution; B=A or R=1 is not imposed.",
              "correction": "log_R(theta)-log_R(truth), equivalent to truth-relative B minus truth-relative A",
              "derivative_units": "nat per code-coordinate unit; h and h/2 central differences are descriptive",
              "targets": {}}
    for cell in ["G", "P"]:
        for index in [0, 1]:
            key = f"{cell}-seed{index}"
            path = output / "rows" / (key + ".jsonl")
            rows = {r["point_id"]: r for r in map(json.loads, path.read_text().splitlines())} if path.exists() else {}
            target = {"training_seed": EXPECTED_SEEDS[index], "axes": [], "derivatives": [], "surfaces": []}
            result["targets"][key] = target
            needed = set(reg["one_d_ids"])
            good = lambda pid: pid in rows and "log_a" in rows[pid] and "log_r" in rows[pid]["evaluations"]["strict"]
            target["one_d_complete"] = all(good(pid) for pid in needed)
            if not good(reg["anchor_id"]):
                continue
            anchor = rows[reg["anchor_id"]]
            a0 = anchor["log_a"]
            b0 = anchor["evaluations"]["strict"]["log_b"]
            r0 = anchor["evaluations"]["strict"]["log_r"]
            target["truth_log_a"] = a0
            target["truth_log_b"] = b0
            target["truth_log_r"] = r0
            for axis in reg["axes"]:
                if not all(good(pid) for pid in axis["ids"]):
                    continue
                x = np.asarray(axis["x"])
                a = np.asarray([rows[pid]["log_a"] - a0 for pid in axis["ids"]])
                b = np.asarray([rows[pid]["evaluations"]["strict"]["log_b"] - b0 for pid in axis["ids"]])
                correction = np.asarray([rows[pid]["evaluations"]["strict"]["log_r"] - r0 for pid in axis["ids"]])
                entry = {"parameter": axis["parameter"], "axis": axis["axis"], "view": axis["view"],
                         "grid_points": len(x), "truth": reg["truth"][axis["axis"]],
                         "correction_min_nat": float(correction.min()), "correction_max_nat": float(correction.max())}
                for name, values in [("A", a), ("B", b)]:
                    imax = int(np.argmax(values))
                    entry[name] = {"grid_peak_coordinate": float(x[imax]), "gain_over_truth_nat": float(values[imax]),
                                   "peak_minus_truth": float(x[imax] - entry["truth"]),
                                   "peak_at_grid_edge": imax in (0, len(x)-1),
                                   "tied_maximum_count": int(np.count_nonzero(values == values[imax]))}
                    if name == "B":
                        entry[name].update(delta_A_nat_at_peak=float(a[imax]),
                                           delta_R_nat_at_peak=float(correction[imax]),
                                           decomposition_error_nat=float(b[imax] - a[imax] - correction[imax]))
                target["axes"].append(entry)
            for derivative in reg["derivatives"]:
                if not all(good(pid) for pid in derivative["ids"].values()):
                    continue
                values = {label: rows[pid]["evaluations"]["strict"]["log_r"] for label, pid in derivative["ids"].items()}
                h = derivative["h"]
                slope_h = (values["1:1.0"] - values["-1:1.0"])/(2*h)
                slope_h2 = (values["1:0.5"] - values["-1:0.5"])/h
                curvature_h = (values["1:1.0"] - 2*r0 + values["-1:1.0"])/(h*h)
                curvature_h2 = (values["1:0.5"] - 2*r0 + values["-1:0.5"])/((h/2)**2)
                target["derivatives"].append({"parameter": derivative["parameter"], "h": h,
                    "correction_slope_h": slope_h, "correction_slope_h_over_2": slope_h2,
                    "slope_absolute_difference": abs(slope_h2-slope_h),
                    "correction_curvature_h": curvature_h, "correction_curvature_h_over_2": curvature_h2})
            for surface in reg["surfaces"]:
                ids = np.asarray(surface["ids"])
                if not all(good(str(pid)) for pid in ids.ravel()):
                    continue
                entry = {"parameters": surface["parameters"], "shape_y_x": list(ids.shape)}
                for name, values in [("A", [rows[str(pid)]["log_a"] - a0 for pid in ids.ravel()]),
                                     ("B", [rows[str(pid)]["evaluations"]["strict"]["log_b"] - b0 for pid in ids.ravel()])]:
                    imax = int(np.argmax(values))
                    iy, ix = np.unravel_index(imax, ids.shape)
                    peak = [surface["x"][ix], surface["y"][iy]]
                    entry[name] = {"grid_peak_coordinates": peak, "gain_over_truth_nat": float(values[imax]),
                        "peak_minus_truth": [peak[k] - reg["truth"][i] for k, i in enumerate(surface["axes"])],
                        "peak_at_grid_edge": int(ix) in (0, ids.shape[1]-1) or int(iy) in (0, ids.shape[0]-1)}
                    if name == "B":
                        peak_row = rows[str(ids[iy, ix])]
                        delta_a = peak_row["log_a"] - a0
                        delta_r = peak_row["evaluations"]["strict"]["log_r"] - r0
                        entry[name].update(point_id=str(ids[iy, ix]), delta_A_nat_at_peak=delta_a,
                                           delta_R_nat_at_peak=delta_r,
                                           decomposition_error_nat=float(values[imax] - delta_a - delta_r))
                target["surfaces"].append(entry)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scope", choices=["registry", "1d", "all"], default="all")
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--axis-summary", type=Path)
    args = parser.parse_args()
    report = {"schema": SCHEMA, "created_utc": datetime.now(timezone.utc).isoformat(), "scope": args.scope,
              "verifier_sha256": digest(Path(__file__)), "likelihood_evaluations_performed": False,
              "independent_of_main_runner_import": True, "passed": False}
    try:
        reg, report["registry"] = verify_registry(args.root.resolve(), args.output.resolve())
        if args.scope != "registry":
            report["results"] = verify_rows(args.root.resolve(), args.output.resolve(), reg, args.scope)
            if args.axis_summary:
                summary = summarize_axes(args.output.resolve(), reg)
                args.axis_summary.parent.mkdir(parents=True, exist_ok=True)
                args.axis_summary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
                report["axis_summary_sha256"] = digest(args.axis_summary)
        report["passed"] = report["registry"]["passed"] and (args.scope == "registry" or report["results"]["passed"])
    except Exception as error:
        report["verification_error"] = f"{type(error).__name__}: {error}"
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    summary = {k: report[k] for k in ["scope", "passed"]}
    if "verification_error" in report:
        summary["verification_error"] = report["verification_error"]
    if "results" in report:
        summary["complete"] = report["results"]["complete"]
        summary["targets"] = {k: {f: v[f] for f in ["observed_count", "expected_count", "passed"]}
                              for k, v in report["results"]["targets"].items()}
    print(json.dumps(summary))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
