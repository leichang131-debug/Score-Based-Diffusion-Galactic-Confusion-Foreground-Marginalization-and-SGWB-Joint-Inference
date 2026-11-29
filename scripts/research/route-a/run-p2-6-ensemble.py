#!/usr/bin/env python3
"""Compare exact phase moments to independent DWD and matched Gaussian draws."""

import argparse
from contextlib import redirect_stdout
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import hashlib
import importlib
import json
from pathlib import Path
import platform
import resource
import sys
import time

import h5py
import numpy as np

from pilot_inputs import MANIFEST, ROOT, UPSTREAM, digest, elapsed, read_json, require
from sgwb_diffusion.data.preprocessing import td_segment_spectra
from sgwb_diffusion.physics.dwd import SangriaBinary, simulate_td_dwd_xyz
from sgwb_diffusion.physics.foreground import frequency_band_indices, source_power
from sgwb_diffusion.physics.phase_basis import DailyPhaseBasis


CONFIG = ROOT / "configs/research/route-a/p2.6-ensemble-validation.json"
SHARED = ROOT / "configs/research/shared"
RESULTS = ROOT / "results/research"
GUARD = RESULTS / "route-a/p2.4-frequency-guard"
PAIR = RESULTS / "route-a/p2.5-paired-observations"
ELEMENTS = {"auto": ([0, 1, 2], [0, 1, 2]), "cross": ([0, 0, 1], [1, 2, 2])}


def load_inputs(args, config):
    p21 = read_json(MANIFEST)
    p24 = read_json(GUARD / "verification.json")
    p25 = read_json(PAIR / "verification.json")
    p15 = read_json(RESULTS / "shared/p1.5-foreground-reweighting/verification.json")
    shared_names = {"catalogue": "catalogue", "foreground": "foreground-reweighting", "observation": "observation"}
    for key, file in shared_names.items():
        require(digest(SHARED / f"{file}.json") == p21["shared_config_sha256"][key], f"Changed {file} config")
    require(digest(GUARD / "verification.json") == p25["inputs"]["guard_report_sha256"],
            "P2.4 guard report changed")
    require(p25["inputs"]["p2_1_manifest_sha256"] == digest(MANIFEST) == p24["p2_1_manifest_sha256"],
            "P2.1 manifest mismatch")
    require(p25["scope"]["days"] == config["days_one_based"], "Day range mismatch")
    guard_file = GUARD / p24["artifact"]["file"]
    require(digest(guard_file) == p24["artifact"]["sha256"] == p25["inputs"]["guard_archive_sha256"],
            "Guard archive hash mismatch")
    with np.load(guard_file, allow_pickle=False) as f:
        grid, mask = f["frequency_hz"], f["recommended_mask"]
    require(hashlib.sha256(np.flatnonzero(mask).astype("<i8").tobytes()).hexdigest()
            == p24["recommended_index_sha256"] == p25["inputs"]["pilot_mask_index_sha256"],
            "Shared mask mismatch")
    pair_file = PAIR / "paired-coefficients.npz"
    require(digest(pair_file) == p25["artifacts"][pair_file.name]["sha256"], "Paired spectra hash mismatch")
    with np.load(pair_file, allow_pickle=False) as f:
        np.testing.assert_array_equal(grid[mask], f["frequency_hz"])
        reference = f["galactic_population"]

    cat = read_json(SHARED / "catalogue.json")
    path = args.catalogue or ROOT / cat["local_path"]
    require(digest(path) == cat["sha256"] == p21["catalogue_sha256"] == p15["catalogue_sha256"],
            "Catalogue hash mismatch")
    edges = np.asarray(read_json(SHARED / "foreground-reweighting.json")["calibration_band_edges_hz"])
    base_ids = p25["inputs"]["guarded_rows"]
    require(len(set(base_ids)) == len(base_ids) == 384 and base_ids == sorted(base_ids),
            "Unexpected P2.5 base sources")
    guard_cfg = read_json(ROOT / "configs/research/route-a/p2.4-frequency-guard.json")
    lo, hi = guard_cfg["base_source_carrier_range_microhz"]
    first, last = config["guard_half_widths_microhz"]
    require(first == guard_cfg["guard_half_widths_microhz"][-1] and last > first, "Invalid guard extension")
    shell_edges = np.array([[[lo-last, lo-first], [hi+first, hi+last]]]) / 1e6
    require(shell_edges.min() >= edges[0] and shell_edges.max() <= edges[-1], "Outside source calibration support")
    guard = importlib.import_module("run-p2-4-frequency-guard")
    ranked = p15["scaling_checks"]["figure_8_injection"]["amplitude_weights"]
    shells = guard.select_shells(path, cat, edges, np.asarray(ranked), shell_edges,
                                 config["additional_shell_sources_per_side"])
    shell_ids = [int(row) for ids, _, _ in shells for row in ids]
    rows = base_ids + shell_ids
    require(len(rows) == len(set(rows)), "Source overlap")
    with h5py.File(path, "r") as data:
        order = np.argsort(rows)
        sorted_rows = np.asarray(rows)[order]
        records = data[cat["dataset"]][sorted_rows, 0][np.argsort(order)]
    binaries = list(map(SangriaBinary.from_record, records))
    band_id = frequency_band_indices(records["Frequency"], edges)
    return p21, cat, grid, mask, reference, p15, edges, rows, binaries, band_id, len(base_ids), shells


def build_basis(config, obs, frequencies, mask, binaries):
    with redirect_stdout(sys.stderr):
        from Triangle.Orbit import Orbit
    orbit_case = obs["cases"]["fit_081"]
    hashes = read_json(RESULTS / "route-a/p2.3-256-source-multiday/verification.json")["input"]["orbit_file_sha256"]
    for key, expected in hashes.items():
        require(digest(UPSTREAM / key) == expected, f"Orbit hash mismatch for {key}")
    basis = np.empty((len(binaries), 2, len(config["days_one_based"]), int(mask.sum()), 3), complex)
    durations = []
    phase_probe_error = None
    for i, day in enumerate(config["days_one_based"]):
        start = time.perf_counter()
        orbit = Orbit(OrbitDir=str(UPSTREAM / orbit_case["orbit_dir_template"].format(chunk1=day)),
                      pn_order=orbit_case["pn_order"])
        response = DailyPhaseBasis(orbit, obs, (day - 1) * obs["segment_seconds"])
        batch_size = config["source_batch_size"]
        for j in range(0, len(binaries), batch_size):
            xyz = response.project(binaries[j:j + batch_size])
            if i == 0 and j == 0:
                delta = np.array([0.31, 1.48, 4.32])
                rotated = [replace(b, initial_phase=b.initial_phase + shift)
                           for b, shift in zip(binaries, delta)]
                with redirect_stdout(sys.stderr):
                    direct = simulate_td_dwd_xyz(orbit, rotated, 0, obs)
                buffered = np.einsum("tsc,s->tc", xyz[:, :len(delta)], np.exp(-1j*delta)).real
                phase_probe_error = float(np.max(np.abs(buffered-direct)) / np.max(np.abs(direct)))
                require(phase_probe_error <= config["response_reference_tolerance"],
                        "Nonzero phase rotation differs from direct TDI")
            for k in range(xyz.shape[1]):
                for q, data in enumerate((xyz[:, k].real, xyz[:, k].imag)):
                    f, coeff, _ = td_segment_spectra(data, obs)
                    np.testing.assert_array_equal(f, frequencies)
                    basis[j+k, q, i] = coeff[mask]
        durations.append(time.perf_counter() - start)
        print(f"Phase response basis day {day}: {durations[-1]:.1f} s", file=sys.stderr, flush=True)
    require(np.isfinite(basis).all(), "Nonfinite response quadratures")
    return basis, durations, phase_probe_error


def outer(z):
    return z.conj()[..., :, None] * z[..., None, :]


def analytic_csd(basis):
    return 0.5 * np.einsum("sqdfi,sqdfj->dfij", basis.conj(), basis, optimize=True)


def moments(draws):
    avg = draws.mean(axis=0)
    mcse = np.sqrt(np.sum(np.abs(draws - avg)**2, axis=0) / (len(draws) * (len(draws)-1)))
    return avg, mcse


def checks_by_region(mean, exact, mcse, regions):
    result = {}
    for region, mask in regions.items():
        groups = {}
        for label, (ix, jx) in ELEMENTS.items():
            m, e, s = (x[:, mask][:, :, ix, jx] for x in (mean, exact, mcse))
            error = np.linalg.norm(m-e, axis=(1, 2))
            se = np.linalg.norm(s, axis=(1, 2))
            scale = np.linalg.norm(e, axis=(1, 2))
            require(np.min(se) > 0 and np.min(scale) > 0, "Zero statistical scale")
            groups[label] = {"max_relative_error": float(np.max(error / scale)),
                             "max_relative_mcse": float(np.max(se / scale)),
                             "max_mean_error_over_pooled_mcse": float(np.max(error / se))}
        result[region] = groups
    return result


def guard_checks(core_exact, wide_exact, differences, regions):
    result = {}
    for region, mask in regions.items():
        groups = {}
        for label, (ix, jx) in ELEMENTS.items():
            a, b = (x[:, mask][:, :, ix, jx] for x in (core_exact, wide_exact))
            paired_mean, paired_mcse = moments(differences[:, :, mask][..., ix, jx])
            scale = np.linalg.norm(b, axis=(1, 2))
            groups[label] = {"max_relative_change_exact": float(np.max(np.linalg.norm(a-b, axis=(1,2)) / scale)),
                             "max_relative_change_mc": float(np.max(np.linalg.norm(paired_mean, axis=(1,2)) / scale)),
                             "max_relative_paired_mcse": float(np.max(np.linalg.norm(paired_mcse, axis=(1,2)) / scale))}
        result[region] = groups
    return result


def source_checks(binaries, weights, band, edges, phase, target):
    amp = np.array([b.amplitude for b in binaries]) * weights
    inc = np.array([b.inclination for b in binaries])
    phase0 = np.array([b.initial_phase for b in binaries])
    hp = amp * (1 + np.cos(inc)**2) * np.cos(phase0 + phase)
    hc = 2 * amp * np.cos(inc) * np.sin(phase0 + phase)
    estimates = (hp**2 + hc**2) / 2
    expected = source_power(amp, inc)
    rows = []
    for k in np.unique(band):
        inside = band == k
        samples = estimates[:, inside].sum(axis=1)
        avg, mse = moments(samples)
        truth = float(expected[inside].sum())
        rows.append({"band_hz": edges[k:k+2].tolist(), "count": int(inside.sum()),
                     "exact_selected_power": truth, "mc_mean": float(avg), "mcse": float(mse),
                     "error_over_mcse": float(abs(avg-truth) / mse),
                     "full_catalogue_target_power": float(target[k])})
    return rows


def power_variance_probe(weighted, pop, gaussian, exact, frequency):
    """A diagnostic at the largest expected day-1 XX bin, fixed without the draws."""
    k = int(np.argmax(exact[0, :, 0, 0].real))
    c, s = weighted[:, :, 0, k, 0].T
    v = (abs(c)**2 + abs(s)**2) / 2
    p = (c**2 + s**2) / 2
    var_gauss = v.sum()**2 + abs(p.sum())**2
    individual_variance = (((abs(c)**2 - abs(s)**2)/2)**2 + (c.conj()*s).real**2) / 2
    var_pop = var_gauss + np.sum(individual_variance - v**2 - abs(p)**2)
    return {"day": 1, "channel": "X", "frequency_hz": float(frequency[k]),
            "analytic_population_to_gaussian_power_variance_ratio": float(var_pop / var_gauss),
            "sample_population_to_gaussian_power_variance_ratio": float(
                np.var(abs(pop[:, 0, k, 0])**2, ddof=1) / np.var(abs(gaussian[:, 0, k, 0])**2, ddof=1))}


def plot_results(out, f, diagrams, source, bands):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.array([np.sqrt(a*b)*1000 for a,b in bands])
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.plot(x, [r["full_catalogue_target_power"] for r in source], "k--", label="Full catalogue target")
    ax.plot(x, [r["exact_selected_power"] for r in source], "s", color="#1a496c", label="Pilot subset analytic power")
    ax.errorbar(x, [r["mc_mean"] for r in source], yerr=[r["mcse"] for r in source],
                fmt=".", capsize=3, color="#bf4f27", label="Pilot phase average ± MCSE")
    ax.set(xlabel="Band centre (mHz)", ylabel="Source-frame strain power", xscale="log", yscale="log")
    ax.legend()
    fig.savefig(out / "a1-source-power.png", dpi=165)
    plt.close(fig)

    exact, pop, gaussian, _, wide = diagrams
    figure, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, layout="constrained")
    for ax, i, j, label in [(axes[0], 0, 0, "XX auto"), (axes[1], 0, 1, "XY complex cross magnitude")]:
        for values, style, color, name in [(exact, "-", "#202020", "Analytic, ±600 μHz"),
                                           (pop, "--", "#bf4f27", "Population mean"),
                                           (gaussian, ":", "#1a496c", "Matched Gaussian mean"),
                                           (wide, "-.", "#52783f", "Analytic, ±900 μHz")]:
            ax.semilogy(f*1000, np.abs(values[..., i, j].mean(axis=0)), style, color=color, label=name)
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
    axes[0].legend(ncol=2)
    axes[-1].set_xlabel("Frequency (mHz)")
    figure.savefig(out / "a2-xyz-moments.png", dpi=165)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalogue", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = read_json(CONFIG)
    elapsed_start = time.perf_counter()
    stamp = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    p21, cat, grid, mask, ref, p15, edges, rows, sources, band, n0, shells = load_inputs(args, config)
    obs = read_json(SHARED / "observation.json")
    basis, daily, phase_probe = build_basis(config, obs, grid, mask, sources)
    labels = config["theta_labels"]
    require(labels[0] == "figure_8_injection", "Expected injection for first case")
    by_case = {label: p15["scaling_checks"][label] for label in labels}
    w0 = np.asarray(by_case[labels[0]]["amplitude_weights"])[band]
    reference_error = float(np.max(abs(np.einsum("s,sdfc->dfc", w0[:n0], basis[:n0,0]) - ref))
                            / np.max(abs(ref)))
    require(reference_error <= config["response_reference_tolerance"], "Batched response mismatches P2.5")
    freq = grid[mask]
    reg = read_json(ROOT / "configs/research/route-a/p2.4-frequency-guard.json")["regions_microhz"]
    regions = {name: (freq*1e6 >= lo) & (freq*1e6 < hi) for name, (lo,hi) in reg.items()}
    n = config["draws_per_model"]
    require(n >= 32, "Insufficient ensemble")
    phase = np.random.default_rng(config["phase_seed"]).uniform(0, 2*np.pi, (n, len(rows)))
    circular = np.stack([np.cos(phase), np.sin(phase)], axis=-1)
    normal = np.random.default_rng(config["gaussian_seed"]).normal(0, 1/np.sqrt(2), circular.shape)
    products = {"frequency_hz": freq}
    reports = {}
    gate = config["mean_error_over_pooled_mcse_limit"]
    guard_limit = config["guard_relative_tolerance"]
    for label, values in by_case.items():
        w = np.asarray(values["amplitude_weights"])[band]
        weighted = basis * w[:, None, None, None, None]
        def project(latent, count):
            return np.einsum("rsq,sqdfc->rdfc", latent[:,:count], weighted[:count], optimize=True)
        pop = project(circular, n0)
        gaussian = project(normal, n0)
        wider = project(circular, len(rows))
        exact, wide = analytic_csd(weighted[:n0]), analytic_csd(weighted)
        pop_csd, gaussian_csd = outer(pop), outer(gaussian)
        mu_pop, se_pop = moments(pop_csd)
        mu_gauss, se_gauss = moments(gaussian_csd)
        pstat = checks_by_region(mu_pop, exact, se_pop, regions)
        gstat = checks_by_region(mu_gauss, exact, se_gauss, regions)
        guards = guard_checks(exact, wide, outer(wider) - pop_csd, regions)
        rescaled_power = source_checks(sources[:n0], w[:n0], band[:n0], edges, phase[:,:n0],
                                       values["target_power"])
        require(max(m["error_over_mcse"] for m in rescaled_power) <= gate, f"Source power MCSE gate: {label}")
        require(max(v["max_mean_error_over_pooled_mcse"] for stat in (pstat,gstat)
                    for region in stat.values() for v in region.values()) <= gate, f"CSD MCSE gate: {label}")
        guard_pass = all(max(v["max_relative_change_exact"], v["max_relative_change_mc"]) <= guard_limit
                         for region in guards.values() for v in region.values())
        reports[label] = {"theta_code": values["theta_code"], "source_band_power": rescaled_power,
                          "population_csd": pstat, "matched_gaussian_csd": gstat,
                          "guard_change_600_to_900": guards, "guard_pass": guard_pass,
                          "power_variance_probe": power_variance_probe(weighted[:n0], pop, gaussian, exact, freq)}
        for name, array in (("analytic",exact), ("population_mean",mu_pop), ("population_mcse",se_pop),
                            ("matched_gaussian_mean",mu_gauss), ("matched_gaussian_mcse",se_gauss), ("wide_analytic",wide)):
            products[f"{label}__{name}"] = array
        if label == labels[0]:
            plot_results(out, freq, (exact,mu_pop,mu_gauss,se_pop,wide),
                         rescaled_power, [r["band_hz"] for r in rescaled_power])

    archive = out / "ensemble-moments.npz"
    np.savez_compressed(archive, **products)
    with np.load(archive, allow_pickle=False) as data:
        for name, values in products.items():
            np.testing.assert_array_equal(data[name], values)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report = {"status": "pass_ensemble_moments",
              "guard_status": "pass" if all(r["guard_pass"] for r in reports.values()) else "fails_1pct_gate",
              "started_asia_shanghai": stamp, "execution": {"system": platform.system(), "machine": platform.machine(),
              "backend": "cpu_numpy_scipy_csr"}, "config_sha256": digest(CONFIG),
              "catalogue_sha256": cat["sha256"], "p2_5_report_sha256": digest(PAIR/"verification.json"),
              "base_rows": rows[:n0], "extended_shells": [meta for _,_,meta in shells],
              "sources": {"base": n0, "wider_guard": len(rows)}, "draws_per_model_per_theta": n,
              "rng_seeds": {"phase": config["phase_seed"], "matched_gaussian": config["gaussian_seed"]},
              "coefficient_shape": list(ref.shape), "basis_replay_max_relative_peak": reference_error,
              "nonzero_phase_probe_max_relative_peak": phase_probe,
              "cases": reports, "timings": {"basis_seconds_by_day": daily,
                                            "wall_seconds": time.perf_counter()-elapsed_start},
              "peak_rss_mib": rss / (2**20 if platform.system() == "Darwin" else 2**10),
              "artifacts": {p.name: {"sha256": digest(p), "bytes": p.stat().st_size}
                            for p in (archive,out/"a1-source-power.png",out/"a2-xyz-moments.png")}}
    (out/"verification.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(f"PASS: {out}/verification.json")


if __name__ == "__main__":
    main()
