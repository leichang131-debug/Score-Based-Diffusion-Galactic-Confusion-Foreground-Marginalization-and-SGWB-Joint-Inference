#!/usr/bin/env python3
"""Build a nested high-frequency catalogue completion and measure outer guards."""

import argparse
from dataclasses import replace
import importlib
import json
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np

from pilot_inputs import ROOT, UPSTREAM, digest, read_json, require
from sgwb_diffusion.data.preprocessing import frequency_grid_and_mask, td_segment_spectra
from sgwb_diffusion.physics.dwd import SangriaBinary, simulate_td_dwd_xyz
from sgwb_diffusion.physics.foreground import frequency_band_indices
from sgwb_diffusion.physics.phase_basis import DailyPhaseBasis

RUN = importlib.import_module("run-p3-6-injections")
FIT = RUN.FIT
SCALE = importlib.import_module("run-p3-6-scale")
AUDIT = importlib.import_module("run-p3-6-audit-refit")
CONFIG = AUDIT.CONFIG
PREVIOUS = AUDIT.PREVIOUS / "scale"
ENSEMBLE = SCALE.ENSEMBLE
SELECT = SCALE.SELECT


def scale_inputs():
    report = read_json(PREVIOUS / "verification.json")
    archive = PREVIOUS / report["artifact"]["name"]
    require(digest(archive) == report["artifact"]["sha256"], "Expanded reference hash changed")
    return report, FIT.read_npz(archive)


def prepare(out):
    out.mkdir(parents=True, exist_ok=False)
    cfg = read_json(CONFIG)
    baseline, cache = scale_inputs()
    cat = read_json(FIT.SHARED / "catalogue.json")
    catalogue = ROOT / cat["local_path"]
    require(digest(catalogue) == cat["sha256"] == baseline["catalogue_sha256"], "Catalogue checksum mismatch")
    edges = np.asarray(cfg["expanded_source_edges_hz"])
    core = cache["rows_zero_based"][:baseline["base_source_count"]]
    groups = [[] for _ in edges[:-1]]
    with h5py.File(catalogue) as h5:
        dataset = h5[cat["dataset"]]
        for start in range(0, len(dataset), 262144):
            frequency = dataset.fields("Frequency")[start:start+262144, 0]
            selected = np.flatnonzero((frequency >= edges[0]) & (frequency < edges[-1]))
            ids = selected + start
            keep = ~np.isin(ids, core)
            for k, group in enumerate(groups):
                group.extend(ids[keep & (frequency[selected] >= edges[k]) & (frequency[selected] < edges[k+1])].tolist())
    ranked = []
    for group in groups:
        rows = np.asarray(group, dtype=np.int64)
        ranked.append(rows[np.lexsort((rows, SELECT.rank_rows(rows, cfg["extension_rank_seed"])))].tolist())
    require(all(rows[:32] == item["rows"] for rows, item in zip(ranked[:4], baseline["source_extension"], strict=True)),
            "32-source selections do not replay the previous study")
    manifest = {"status": "prepared", "config_sha256": digest(CONFIG), "catalogue_sha256": cat["sha256"],
                "reference_sha256": baseline["artifact"]["sha256"], "core": core.tolist(), "groups": ranked,
                "edges_hz": edges.tolist(), "days": baseline["days"]}
    (out / "selection.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(f"Prepared {len(core)} core sources and {[len(g) for g in ranked]} extension sources", flush=True)


def build_day_basis(day, obs, frequency, mask, sources, recipe):
    from Triangle.Orbit import Orbit

    start = perf_counter()
    case = obs["cases"]["fit_081"]
    path = UPSTREAM / case["orbit_dir_template"].format(chunk1=day)
    orbit = Orbit(OrbitDir=str(path), pn_order=case["pn_order"])
    t0 = (day - 1) * obs["segment_seconds"]
    response = DailyPhaseBasis(orbit, obs, t0)
    basis = np.empty((len(sources), 2, 1, int(mask.sum()), 3), dtype=complex)
    batch = recipe["source_batch_size"]
    for i in range(0, len(sources), batch):
        xyz = response.project(sources[i:i+batch])
        if i == 0:
            phase = np.array([0.31, 1.48, 4.32])
            shifted = [replace(b, initial_phase=b.initial_phase + d)
                       for b,d in zip(sources,phase)]
            direct = simulate_td_dwd_xyz(orbit, shifted, t0, obs)
            combined = np.einsum("tsc,s->tc", xyz[:,:len(phase)], np.exp(-1j*phase)).real
            error = float(np.max(np.abs(combined-direct)) / np.max(np.abs(direct)))
            require(error <= recipe["response_reference_tolerance"], "Direct phase check disagrees")
        for j in range(xyz.shape[1]):
            for k, quad in enumerate((xyz[:,j].real, xyz[:,j].imag)):
                grid, z, _ = td_segment_spectra(quad, obs)
                np.testing.assert_array_equal(grid, frequency)
                basis[i+j,k,0] = z[mask]
    return basis, perf_counter() - start, error


def day_worker(out, day):
    start = perf_counter()
    cfg, selection = read_json(CONFIG), read_json(out / "selection.json")
    require(selection["config_sha256"] == digest(CONFIG) and day in selection["days"], "Changed scale design")
    reference, cache = scale_inputs()
    require(selection["reference_sha256"] == reference["artifact"]["sha256"], "Changed scale archive")
    core, groups = selection["core"], selection["groups"]
    rows = np.asarray(core + [x for shell in groups for x in shell])
    require(len(rows) == len(set(rows)), "Source row overlap")
    cat = read_json(FIT.SHARED / "catalogue.json")
    require(cat["sha256"] == selection["catalogue_sha256"], "Inconsistent catalogue")
    with h5py.File(ROOT / cat["local_path"]) as h5:
        order = np.argsort(rows)
        records = h5[cat["dataset"]][rows[order], 0][np.argsort(order)]
    edges = cache["band_edges_hz"]
    band = frequency_band_indices(records["Frequency"], edges)
    bands = np.unique(band)
    obs = read_json(FIT.SHARED / "observation.json")
    manifest = read_json(UPSTREAM / "reference/data_manifest.json")
    orbit = obs["cases"]["fit_081"]["orbit_dir_template"].format(chunk1=day)
    for prefix in ("SCP", "SCV"):
        for craft in (1, 2, 3):
            path = f"{orbit}/{prefix}{craft}.dat"
            require(digest(UPSTREAM / path) == manifest[path]["sha256"] == reference["orbit_sha256"][path],
                    "Changed orbit")
    f, keep, _ = frequency_grid_and_mask(obs)
    grid = f[keep]
    indices = np.searchsorted(grid, cache["frequency_hz"])
    np.testing.assert_array_equal(grid[indices], cache["frequency_hz"])
    mask = np.zeros(len(grid), dtype=bool)
    mask[indices] = True
    recipe = read_json(FIT.CONFIG.with_name("p2.6-ensemble-validation.json"))
    basis, wall, direct = build_day_basis(day, obs, grid, mask, list(map(SangriaBinary.from_record, records)), recipe)
    # First four extension groups cover 5.6–8.6 mHz. The last two form the
    # outer-guard tests; they enter only the two final covariance variants.
    offsets = np.cumsum([len(core), *map(len, groups)])
    labels = [f"n{n}" for n in cfg["nested_per_interval"]] + ["full8p6", "full9p2", "full10p4"]
    subset = [np.concatenate((np.arange(len(core)), *[
        np.arange(a, min(a+n, b)) for a, b in zip(offsets[:4], offsets[1:5], strict=True)
    ])) for n in cfg["nested_per_interval"]]
    subset.extend(np.arange(x) for x in offsets[4:7])
    q = np.stack([np.stack([ENSEMBLE.analytic_csd(basis[i[band[i] == b]])[0] for b in bands]) for i in subset])
    require(np.isfinite(q).all(), "Nonfinite covariance")
    expected = np.zeros_like(q[0])
    positions = np.searchsorted(bands, cache["populated_band_index"])
    expected[positions] = cache["unweighted_left_csd_by_band"][:, selection["days"].index(day)]
    err = float(np.max(np.abs(expected - q[0])) / np.max(np.abs(expected)))
    require(err < recipe["response_reference_tolerance"], "512-source reference did not replay")

    # Produce four independent foreground realizations. The same source
    # latent vectors replay on every day, and all rows use the full outer guard.
    calibrated = read_json(FIT.ROUTE.parent / "shared/p1.5-foreground-reweighting/verification.json")
    weights = np.asarray(calibrated["scaling_checks"]["figure_8_injection"]["amplitude_weights"])[band]
    root = read_json(RUN.CONFIG)["root_seed"]
    p, g = [], []
    for number in range(cfg["expanded_injections"]):
        phase = RUN.rng_for(root, 4, number, 5).uniform(0, 2*np.pi, len(rows))
        latent = RUN.rng_for(root, 4, number, 6).normal(0, 1/np.sqrt(2), (len(rows),2))
        circle = np.column_stack((np.cos(phase), np.sin(phase)))
        for target, a in ((p, circle),(g, latent)):
            target.append(np.einsum("sq,sqfc->fc", a * weights[:,None], basis[:,:,0], optimize=True))
    path = out / f"day-{day:02d}.npz"
    np.savez_compressed(path, q=q, bands=bands, labels=labels, rows_count=[len(i) for i in subset], p=p, g=g)
    status = {"day": day, "wall_seconds": perf_counter() - start, "response_seconds": wall,
              "direct_phase_relative_error": direct, "overlap_relative_error": err,
              "archive_sha256": digest(path), "shape": list(basis.shape), "selection_sha256": digest(out/"selection.json")}
    (out / f"day-{day:02d}.json").write_text(json.dumps(status,indent=2,allow_nan=False)+"\n")
    print(f"Finished day {day}", flush=True)


def combine(out):
    cfg, selection = read_json(CONFIG), read_json(out / "selection.json")
    base, cache = scale_inputs()
    values, timings = [], []
    for day in selection["days"]:
        record = read_json(out / f"day-{day:02d}.json")
        path = out / f"day-{day:02d}.npz"
        require(record["archive_sha256"] == digest(path) and record["selection_sha256"] == digest(out/"selection.json"),
                "Wrong day cache")
        values.append(FIT.read_npz(path))
        timings.append(record)
    for v in values[1:]:
        for key in ("bands","labels","rows_count"):
            np.testing.assert_array_equal(v[key], values[0][key])
    q = np.stack([v["q"] for v in values], axis=2)
    bands, labels = values[0]["bands"], values[0]["labels"].tolist()
    f = cache["frequency_hz"]
    regions = {"original_band": f <= 0.0056, "added_band": f > 0.0056, "above_peak": f > 10**(-2.25)}
    p15 = read_json(FIT.ROUTE.parent / "shared/p1.5-foreground-reweighting/verification.json")
    errors = {}
    for case in ("figure_8_injection", "numerator_amplitude", "turnover_slope"):
        w = np.asarray(p15["scaling_checks"][case]["amplitude_weights"])[bands] ** 2
        model = np.einsum("b,vbdfij->vdfij", w, q)
        errors[case] = {}
        for label, use in regions.items():
            block = model[:, :, use].reshape(len(labels), len(values), -1)
            ref = np.linalg.norm(block[-1], axis=-1)
            errors[case][label] = {
                "vs_full10p4": {name: float(np.max(np.linalg.norm(a-block[-1],axis=-1)/ref))
                                for name,a in zip(labels,block,strict=True)},
                "guard_8p6_to_9p2": float(np.max(np.linalg.norm(block[-2]-block[-3],axis=-1)/ref)),
                "guard_9p2_to_10p4": float(np.max(np.linalg.norm(block[-1]-block[-2],axis=-1)/ref)),
            }
    guards_pass = all(r["guard_8p6_to_9p2"] <= cfg["guard_relative_tolerance"]
                      and r["guard_9p2_to_10p4"] <= cfg["guard_relative_tolerance"]
                      for c in errors.values() for r in c.values())
    final = out / "completed-high-band-response.npz"
    np.savez_compressed(final, frequency_hz=f, days_one_based=cache["days_one_based"],
                        band_edges_hz=cache["band_edges_hz"], populated_band_index=bands,
                        unweighted_left_csd_by_band=q[-1], **{k: cache[k] for k in ("response","acc_transfer","oms_transfer")},
                        population=np.stack([v["p"] for v in values],axis=1),
                        gaussian=np.stack([v["g"] for v in values],axis=1))
    result = {"status": "measured_high_band_catalogue_completion", "config_sha256": digest(CONFIG),
              "implementation_sha256": digest(Path(__file__)), "selection_sha256": digest(out/"selection.json"),
              "base_scale_sha256": base["artifact"]["sha256"], "days": selection["days"], "frequency_bins": len(f),
              "sources_by_variant": dict(zip(labels, values[0]["rows_count"].tolist(), strict=True)),
              "daily": timings, "convergence_by_case": errors, "guard_pass": guards_pass,
              "guard_relative_tolerance": cfg["guard_relative_tolerance"],
              "artifact": {"name": final.name, "sha256": digest(final), "size": final.stat().st_size}}
    (out / "verification.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("High-band convergence assembled",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--days", type=int, nargs="+")
    mode.add_argument("--combine", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.output)
    elif args.days:
        for day in args.days:
            day_worker(args.output, day)
    else:
        combine(args.output)


if __name__ == "__main__":
    main()
