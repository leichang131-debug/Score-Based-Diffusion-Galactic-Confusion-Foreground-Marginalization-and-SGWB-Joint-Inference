#!/usr/bin/env python3
"""Extend the TDC II scale check with independent draws and published XYZ controls."""

import argparse
import csv
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import runpy
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from sgwb_diffusion.data.route_b_features import fft_real_covariance
from sgwb_diffusion.data.tdcii_preprocessing import tdcii_spectra
from sgwb_diffusion.data.tdcii_windows import tdcii_window
from sgwb_diffusion.likelihoods.gaussian import covariance_xyz
from sgwb_diffusion.likelihoods.tdcii_null_basis import channel_congruence

BASE = Path("results/research/route-b/p4-tdcii-scale-benchmark")
CONFIG = Path("configs/research/route-b/tdcii-p4-scale-followup.json")
DRIVER = Path("scripts/research/route-b/benchmark-tdcii-p4-scale.py")
ORBIT_EVIDENCE = Path("results/research/route-a/p2-tdcii-calibration/controlled.json")
SIMULATOR = ROOT / "external/triangle-simulator"


def timing_audit(report, gate):
    """Read back every original timing row against phase and component contracts."""
    with (ROOT / BASE / "timings.csv").open() as stream:
        records = list(csv.DictReader(stream))
    with (ROOT / BASE / "numeric-cases.csv").open() as stream:
        numeric = list(csv.DictReader(stream))
    timing_names = ("wall_seconds", "covariance_seconds", "reference_preparation_seconds", "flow_seconds",
                    "score_divergence_seconds", "terminal_seconds", "flow_other_seconds")
    if len(records) != len(numeric) or len(records) != report["total_calls"]:
        raise ValueError("Original timing and numeric rows disagree")
    max_unattributed = 0.
    for a, b in zip(records, numeric, strict=True):
        if any(a[k] != b[k] for k in b):
            raise ValueError("Timing rows and numerical rows are misaligned")
        v = {k: float(a[k]) for k in timing_names}
        if min(v.values()) < 0 or not np.isfinite(list(v.values())).all():
            raise ValueError("Invalid component time")
        remainder = v["wall_seconds"] - sum(v[k] for k in timing_names[1:4])
        flow_remainder = v["flow_seconds"] - sum(v[k] for k in timing_names[4:])
        if remainder < -gate or abs(flow_remainder) > gate:
            raise ValueError("Timing components do not reconcile")
        if a["method"] == "direct" and (int(a["nfe"]) or v["flow_seconds"]):
            raise ValueError("Direct timing contains ODE work")
        max_unattributed = max(max_unattributed, remainder)
    disk_groups = {}
    for row in records:
        group = tuple(row[k] for k in ("window", "method", "control"))
        disk_groups.setdefault(group, []).append(row)
    coldest = 0.
    for group in report["benchmark_groups"]:
        key = tuple(group[k] for k in ("window", "method", "control"))
        rows = disk_groups.pop(key)
        by_phase = {phase: [r for r in rows if r["phase"] == phase]
                    for phase in ("cold", "warmup", "steady")}
        if [len(v) for v in by_phase.values()] != [1, 8, 24]:
            raise ValueError("Original cold/warm/steady counts are incomplete")
        times = np.array([float(r["wall_seconds"]) for r in by_phase["steady"]])
        np.testing.assert_allclose(np.quantile(times, (.1, .5, .9)),
                                   list(group["steady_wall_seconds"].values()), rtol=1e-13, atol=1e-15)
        if group["peak_rss_after_calls_bytes"] < group["rss_before_calls_bytes"]:
            raise ValueError("Process high-water RSS decreased")
        coldest = max(coldest, group["setup_seconds"] + float(by_phase["cold"][0]["wall_seconds"]))
    if disk_groups:
        raise ValueError("Unmanifested timing groups")
    return {"checked_workers": len(report["benchmark_groups"]), "checked_calls": len(records),
            "max_wall_minus_instrumented_seconds": max_unattributed,
            "max_setup_plus_first_call_seconds_excluding_interpreter_imports": coldest}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    result = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def official_tables(cfg, output):
    """Use real published XYZ and new window-specific midpoint response matrices."""
    sys.path.insert(0, str(SIMULATOR))
    from Triangle.Orbit import Orbit
    from sgwb_diffusion.physics.tdcii_detector import midpoint_sensitivity, snapshot_xyz_tables
    from sgwb_diffusion.physics.tdcii_sgwb import POLARIZATION_AVERAGE_TO_SUM

    orbit_evidence = read(ROOT / ORBIT_EVIDENCE)
    orbit_dir = SIMULATOR / "OrbitData/TaijiEqualArmOrbit"
    for directory, key in ((orbit_dir, "orbit_sha256"), (SIMULATOR, "triangle_source_sha256")):
        for name, expected in orbit_evidence[key].items():
            if digest(directory / name) != expected:
                raise ValueError(f"P2-pinned orbit or source changed: {name}")
    orbit = Orbit(OrbitDir=str(orbit_dir), tstart=0, pn_order=0)
    windows = read(ROOT / "configs/research/shared/tdcii-observation-windows.json")
    obs = read(ROOT / "configs/research/shared/observation.json")
    layouts = {label: tdcii_window(windows, preset, obs["nominal_arm_length_m"],
                                  obs["speed_of_light_m_per_s"])
               for label, preset in (("four_day", "p3_four_day"), ("eight_day_wide", "p3_eight_day"))}
    raw_file = ROOT / "data/raw/tdcii-training/TDCII2.8_EQ.h5"
    manifest = read(ROOT / "results/research/shared/tdcii-training-inputs/manifest.json")["files"][raw_file.name]
    if digest(raw_file) != manifest["sha256"]:
        raise ValueError("Published input fingerprint changed")
    approved = read(ROOT / BASE / "input-audit.json")["windows"]
    nodes, weights = np.polynomial.legendre.leggauss(8)
    sky = [(2 * np.pi * i / 16, np.arcsin(x), w / 32)
           for i in range(16) for x, w in zip(nodes, weights)]
    arrays = {}
    with h5py.File(raw_file, "r") as f:
        for label in ("four_day", "eight_day_wide"):
            layout = layouts[label]
            count, cadence = layout["raw_samples_per_segment"], layout["cadence_s"]
            starts = layout["raw_start_indices"]
            for start in starts:
                np.testing.assert_array_equal(f["data/time"][start:start + count], (start + np.arange(count)) * cadence)
            spec = tdcii_spectra(np.stack([f["data/XYZ"][:, a:a + count].T for a in starts]), layout)
            if sha256(np.ascontiguousarray(spec.fft_xyz, dtype="<c16").tobytes()).hexdigest() != approved[label]["official_fft_sha256"]:
                raise ValueError("Recomputed official FFT differs from the accepted P4.6 window")
            tables = []
            for start in starts:
                table = snapshot_xyz_tables(midpoint_sensitivity(orbit, start * cadence, count * cadence),
                                            spec.frequency, sky)
                table["response"] *= POLARIZATION_AVERAGE_TO_SUM
                tables.append(table)
            arrays.update({f"{label}_{k}": np.stack([table[k] for table in tables])
                           for k in ("response", "acc_transfer", "oms_transfer")})
            arrays.update({f"{label}_frequency": spec.frequency, f"{label}_packed": spec.packed_xyz,
                           f"{label}_factor": spec.fft_psd_factor})
    narrow, wide = arrays["four_day_frequency"], arrays["eight_day_wide_frequency"]
    np.testing.assert_array_equal(narrow, wide[:len(narrow)])
    errors = {}
    for name in ("response", "acc_transfer", "oms_transfer"):
        a = arrays[f"four_day_{name}"]
        b = arrays[f"eight_day_wide_{name}"][:len(a), :len(narrow)]
        defect = float(np.max(np.abs(a - b)) / np.max(np.abs(a)))
        if defect > cfg["gates"]["response_narrow_overlap_relative"]:
            raise ValueError(f"Same-day midpoint responses disagree: {name}")
        errors[name] = defect
    packed = arrays["eight_day_wide_packed"]
    left = packed[:3, :, :len(narrow)]
    right = packed[3:, :, :len(narrow)]
    native_narrow = np.moveaxis(left - 1j * right, 0, -1)
    if sha256(np.ascontiguousarray(native_narrow, dtype="<c16").tobytes()).hexdigest() != approved["eight_day_narrow"]["official_fft_sha256"]:
        raise ValueError("Wide-to-narrow published FFT restriction differs from the accepted narrow window")
    arrays.update({
        "eight_day_narrow_frequency": narrow,
        "eight_day_narrow_packed": packed[..., :len(narrow)],
        "eight_day_narrow_factor": arrays["eight_day_wide_factor"],
        **{f"eight_day_narrow_{key}": arrays[f"eight_day_wide_{key}"][:, :len(narrow)]
           for key in ("response", "acc_transfer", "oms_transfer")},
    })
    for key in tuple(arrays):
        if not np.isfinite(arrays[key]).all():
            raise ValueError(f"Nonfinite official control fixture: {key}")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    np.savez_compressed(output, **arrays)
    write(output.with_suffix(".json"), {"release_sha256": manifest["sha256"],
        "input_role": "published_XYZ_with_window_specific_A_original_analytic_control",
        "archive_sha256": digest(output), "response_overlap_relative_error": errors,
        "code_sha256": {str(p.relative_to(ROOT)): digest(p) for p in (
            Path(__file__).resolve(), ROOT / "src/sgwb_diffusion/physics/tdcii_detector.py")},
        "orbit_sha256": orbit_evidence["orbit_sha256"], "triangle_source_sha256": orbit_evidence["triangle_source_sha256"]})


def published_model(archive, window, affine, anchor, vp_cfg, h0):
    """Build A-original conditioned blocks for native frequencies and days."""
    with np.load(archive, allow_pickle=False) as f:
        keys = {label: f[f"{window}_{label}"] for label in (
            "frequency", "packed", "factor", "response", "acc_transfer", "oms_transfer")}
    tables = [channel_congruence(keys[k]) for k in ("response", "acc_transfer", "oms_transfer")]
    factor, frequency = keys["factor"].item(), keys["frequency"]

    def cov_at(theta):
        c = covariance_xyz(frequency, theta, *tables, h0)
        return fft_real_covariance(c, factor)

    packed = keys["packed"]
    shape = (*packed.shape[1:], 6)
    white = affine("day_frequency", cov_at(anchor), shape, vp_cfg)
    return cov_at, white, white.apply(packed)


def audit_group(label, control, model, registry, candidates, methods, strict_labels,
                scenario, cfg, driver, budget_driver, helper):
    cov_at, white, x, mean, lift, undo, log_jac, schedule = model
    shift_scale = (cfg["mean_shift_in_marginal_sd"] if control == "known_mean_shift" else np.zeros(6))
    gates = cfg["gates"]
    points = {key: np.asarray(registry["candidates"][key]) for key in candidates}
    reference, results, records = {}, {}, []
    for key, point in points.items():
        root = lift @ np.linalg.cholesky(cov_at(point))
        delta = x - mean - shift_scale * np.sqrt(np.sum(root**2, axis=-1))
        reference[key] = helper["oracle"](delta, root, 1., 0.)[2] + log_jac
    for name, settings in methods.items():
        active = strict_labels if name == "strict" else candidates
        estimates = {}
        for candidate in active:
            for repeat in range(cfg["replay_passes"]):
                point = points[candidate]
                row = driver["timed"](point, cov_at, white, x, mean, lift, undo, log_jac,
                                      schedule, shift_scale, name, settings, budget_driver)
                if row["status"] != "ok" or not np.isfinite(row["logpdf"]):
                    raise ValueError(f"Solver failed: {label}/{control}/{name}/{candidate}/{row['status']}")
                current = (row["logpdf"], row["nfe"], row["accepted_steps"])
                if repeat == 0:
                    estimates[candidate] = current
                elif current != estimates[candidate]:
                    raise ValueError(f"Nonidentical evaluation replay: {label}/{control}/{name}/{candidate}")
                records.append({"scenario": scenario, "window": label, "control": control,
                                "solver": name, "candidate": candidate, "repeat": repeat,
                                "direct_oracle": reference[candidate], **row})
        numerical = {key: value[0] for key, value in estimates.items()}
        maximum = max(abs(numerical[key] - reference[key]) for key in active)
        pair = driver["pair_error"](numerical, reference, list(combinations(active, 2)))
        passing = pair["maximum_absolute_error"] < gates["pair_absolute"]
        if name == "strict" and maximum >= gates["strict_absolute"]:
            raise ValueError(f"Strict sentinel check failed: {label}/{control}: {maximum}")
        if name == "direct" and maximum >= gates["direct_absolute"]:
            raise ValueError(f"Direct QR density check failed: {label}/{control}: {maximum}")
        results[name] = {"checked_candidates": len(active), "max_abs_vs_qr": maximum,
                         "pair_vs_qr": pair, "passed_pair_gate": passing}
        if name == "strict":
            strict = numerical
        elif name != "direct":
            audit = driver["pair_error"](numerical, strict, list(combinations(strict_labels, 2)))
            results[name]["sentinel_pair_vs_strict"] = audit
            results[name]["passed_pair_gate"] &= audit["maximum_absolute_error"] < gates["pair_absolute"]
    passing = [name for name in methods if name not in ("direct", "strict") and results[name]["passed_pair_gate"]]
    print(f"Follow-up {scenario}/{label}/{control}: {passing}", flush=True)
    return {"shape": list(x.shape), "solvers": results, "passing_tiers": passing}, records


def audit(args, cfg):
    driver = runpy.run_path(str(ROOT / DRIVER))
    helper = runpy.run_path(str(ROOT / driver["VP_DRIVER"]))
    budget_driver = runpy.run_path(str(ROOT / driver["BUDGET_DRIVER"]))
    revision = cfg["source_revision"]
    base_report = helper["pinned"](BASE / "verification.json", revision)
    base_cfg = helper["pinned"](driver["CONFIG"], revision)
    if args.official is None:
        cfg = {**cfg, "scenario": "independent_synthetic_seed"}
    else:
        cfg = {**cfg, "scenario": "official_release_A_original"}
        meta = read(args.official.with_suffix(".json"))
        if digest(args.official) != meta["archive_sha256"]:
            raise ValueError("Official-window fixture fingerprint changed")
    for path, sha in (base_report["input_sha256"] | base_report["code_sha256"]).items():
        if digest(ROOT / path) != sha:
            raise ValueError(f"Original benchmark dependency changed: {path}")
    for name, sha in base_report["outputs_sha256"].items():
        if digest(ROOT / BASE / name) != sha:
            raise ValueError(f"Original benchmark artifact changed: {name}")
    checks = timing_audit(base_report, cfg["gates"]["timing_partition_absolute_seconds"])
    values, budget, vp_cfg, _ = driver["load_inputs"](base_cfg, helper)
    if digest(args.fixture) != base_report["fixture_sha256"]:
        raise ValueError("Frozen fixture fingerprint changed")
    registry = values[driver["P4_1"] / "candidate-registry.json"]
    shape_cfg = {**base_cfg, "synthetic_seed": cfg["synthetic_seed"]}
    cfg["mean_shift_in_marginal_sd"] = np.asarray(values[driver["BUDGET_CFG"]]["mean_shift_in_marginal_sd"])
    summary, rows = {}, []
    from sgwb_diffusion.likelihoods.tdcii_route_b_reference import CHANNEL_BASIS
    for window in cfg["windows"]:
        _, cov_at, white, x, mean, lift, undo, log_jac, schedule, source = driver["fields"](
            shape_cfg, helper, budget_driver, values, budget, vp_cfg, window, args.fixture)
        if args.official is None:
            order = registry["candidate_order"]
            strict = cfg["strict_sentinels"]
            selected = base_report["selected_by_window"][window]
        else:
            anchor = np.array(registry["candidates"][registry["anchor"]])
            with np.load(args.fixture, allow_pickle=False) as f:
                h0 = f["hubble_si"].item()
            cov_at, white, x = published_model(args.official, window, helper["affine_for_mode"], anchor, vp_cfg, h0)
            mean = -(white.matrix @ white.center[..., None])[..., 0]
            lift = np.linalg.solve(CHANNEL_BASIS.T, white.matrix.swapaxes(-2, -1)).swapaxes(-2, -1)
            undo = CHANNEL_BASIS @ np.linalg.inv(white.matrix)
            log_jac = white.log_abs_det
            order = cfg["official_candidates"]
            strict = order
            selected = base_report["selected_by_window"][window]
            source = {"input": "TDCII2.8_EQ.h5 official XYZ with day-specific A-original midpoint tables",
                      "archive_sha256": digest(args.official)}
        if set(strict) - set(order):
            raise ValueError("Unknown strict sentinel")
        method_cfg = {k: v["settings"] for k, v in budget["trial_solvers"].items()}
        method_cfg.update(base_cfg["fallback_solvers"])
        tier = cfg["extra_tier"]
        available = [selected, tier["label"]]
        method_cfg[tier["label"]] = {k: v for k, v in tier.items() if k != "label"}
        flow = driver["FlowSettings"]
        methods = {"direct": None, "strict": flow(**budget["reference"]["refined_settings"]),
                   **{name: flow(**method_cfg[name]) for name in available}}
        model = (cov_at, white, x, mean, lift, undo, log_jac, schedule)
        controls = {}
        for control in base_cfg["controls"]:
            controls[control], records = audit_group(window, control, model, registry, order, methods,
                                                     strict, cfg["scenario"], cfg, driver, budget_driver, helper)
            rows.extend(records)
        passing = [name for name in available if all(name in v["passing_tiers"] for v in controls.values())]
        summary[window] = {"source": source, "controls": controls, "passing_both_controls": passing,
                           "selected_passing_tier": passing[0] if passing else None}
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    with (out / "cases.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report = {"status": "pass" if all(x["selected_passing_tier"] for x in summary.values()) else "failed_pair_gate",
              "scenario": cfg["scenario"], "source_revision": revision, "windows": summary,
              "original_timing_reconciliation": checks, "cases": len(rows),
              "gates": cfg["gates"], "original_benchmark_sha256": digest(ROOT / BASE / "verification.json"),
              "fixture_sha256": digest(args.fixture),
              "official_fixture_manifest": None if args.official is None else meta,
              "config_sha256": digest(ROOT / CONFIG), "driver_sha256": digest(ROOT / DRIVER),
              "script_sha256": digest(Path(__file__)), "cases_csv_sha256": digest(out / "cases.csv")}
    write(out / "verification.json", report)
    if report["status"] != "pass":
        raise SystemExit("Follow-up pair gate failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-official", type=Path)
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--official", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg = read(ROOT / CONFIG)
    if args.build_official is not None:
        official_tables(cfg, args.build_official)
    elif args.fixture is not None and args.output is not None:
        audit(args, cfg)
    else:
        parser.error("Supply --build-official or --fixture and --output")
