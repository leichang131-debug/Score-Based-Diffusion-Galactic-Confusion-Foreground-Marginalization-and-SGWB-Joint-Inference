#!/usr/bin/env python3
"""Reconstruct registered TDIFlyGB and heterodyned quadratures at the same epochs."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from Triangle.Constants import C
from Triangle.Orbit import Orbit
from Triangle.TDIFly import TDIFlyGB

from sgwb_diffusion.data.tdcii_preprocessing import tdcii_spectra
from sgwb_diffusion.data.tdcii_windows import tdcii_window
from sgwb_diffusion.physics.tdcii_cw_response import EqualArmCW, fft_branches, frozen_samples
from sgwb_diffusion.physics.tdcii_detector import xyz2_p_strings
from sgwb_diffusion.physics.tdcii_gb import tdifly_parameters


CONFIG = Path("configs/research/route-b/v193-step0602/protocol.json")
WINDOWS = Path("configs/research/shared/tdcii-observation-windows.json")
INPUTS = Path("configs/research/shared/tdcii-p1-input-contract.json")
CAL = Path("results/research/route-a/p2-tdcii-calibration/controlled.json")
SUPPORT = Path("runs/route-a/tdcii-p2-convergence/spectral-levels.npz")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def array_sha(values, dtype):
    return hashlib.sha256(np.ascontiguousarray(values, dtype=dtype)).hexdigest()


def inputs(protocol):
    layout_cfg = protocol["observational_layout"]
    p1 = read(INPUTS)
    orbit_path = (Path(p1["data_roots"]["local_orbits"])
                  / p1["configurations"]["equal_arm_td"]["orbit_subdirectory"])
    detector = read(Path(protocol["detector_contract"]))
    cal = read(CAL)
    checks = {
        **protocol["pinned_repository_sha256"],
        **protocol["local_input_sha256"],
        **{str(orbit_path / name): value for name, value in cal["orbit_sha256"].items()},
        **{str(Path("external/triangle-simulator") / name): value
           for name, value in cal["triangle_source_sha256"].items()},
    }
    for name, expected in checks.items():
        if sha(Path(name)) != expected:
            raise ValueError(f"Input fingerprint changed: {name}")
    orbit = Orbit(str(orbit_path), tstart=0, pn_order=detector["time_domain"]["equal_arm_td"]["pn_order"])
    layout = tdcii_window(read(WINDOWS), "p2_two_day", detector["static_fd"]["nominal_arm_length_m"], C)
    np.testing.assert_array_equal(layout["raw_start_indices"] * layout_cfg["cadence_s"],
                                  layout_cfg["raw_day_starts_tcb_s"])
    np.testing.assert_array_equal(layout["rfft_bin_indices"], np.arange(87, 482))
    np.testing.assert_equal(layout["fft_samples"], layout_cfg["fft_samples"])
    times = frozen_samples(layout_cfg)
    catalogue = Path(p1["data_roots"]["local_training"]) / "ComponentParameters" / p1["catalogue_members"]["full"]
    data = np.load(catalogue, allow_pickle=False, mmap_mode="r")
    with np.load(SUPPORT, allow_pickle=False) as cache:
        canonical = cache["recommended_guarded_row_ids"]
    canonical_sha = array_sha(canonical, "<i8")
    if (len(canonical) != protocol["canonical_guard_pool"]["row_count"] or len(np.unique(canonical)) != len(canonical)
            or canonical_sha != protocol["canonical_guard_pool"]["source_ids_sha256"]):
        raise ValueError("Wrong guarded pool, duplicate or reordered IDs")
    carriers = data[canonical, 1]
    bin_width = 1 / (layout["fft_samples"] * layout["cadence_s"])
    selected = []
    for target in protocol["direct_waveform_cases"]["carrier_bin_candidates"]:
        permutation = np.lexsort((canonical, np.abs(carriers / bin_width - target)))
        selected.append(next(int(canonical[k]) for k in permutation if int(canonical[k]) not in selected))
    ids = np.asarray(selected)
    return layout, times, ids, data[ids], orbit, checks


def relative(actual, expected, *, peak=False):
    if peak:
        return float(np.max(np.abs(actual - expected)) / np.max(np.abs(expected)))
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


def triangle_waveforms(orbit, paths, rows, times, phases):
    # Triangle zeroes one sample at either edge. Padding makes every raw
    # sample an interior point while retaining the exact native sample spacing.
    step = times[1] - times[0]
    padded = np.r_[times[0] - step, times, times[-1] + step]
    generator = TDIFlyGB(orbit, paths, padded, Nsparse=len(padded), drop_points=1)
    direct = []
    for phase in phases:
        copy = rows.copy()
        copy[:, 5] = phase
        signal = generator(tdifly_parameters(copy), domain="time")
        direct.append(signal[..., 1:-1].transpose(1, 2, 0))
    return direct


def sparse_wave(orbit, paths, rows, times, intervals, halo):
    count = 17280
    dt = times[1] - times[0]
    wave = np.empty((len(rows), len(times), 3), dtype=np.complex128)
    writes = np.zeros(len(times), dtype=int)
    reports = []
    # A path has at most seven delays plus the emission light time. Near
    # the start, cap the halo at the earliest raw-grid point with this guard.
    low = max(v[0] for v in orbit.LTT_time_int.values())
    lmax = max(float(np.max(v)) for v in orbit.LTT_data_int.values())
    path_depth = max(len(path) for link in paths for terms in link.values() for _, path in terms)
    earliest = times[0] + np.ceil((low + (path_depth + 1) * lmax - times[0]) / dt) * dt
    for start in range(0, len(times), count):
        stop = min(start + count, len(times))
        left = max(earliest, times[start] - halo * dt)
        right = times[stop - 1] + halo * dt
        nodes = np.linspace(left, right, intervals + 1, endpoint=True)
        response = EqualArmCW(orbit, paths, nodes, C)
        slow = response.interpolate(rows, times[start:stop])
        wave[:, start:stop] = response.remodulate(slow, rows[:, 1], times[start:stop])
        writes[start:stop] += 1
        reports.append(dict(first_s=float(left), final_s=float(right), span_s=float(right-left),
                            min_orbit_query_s=response.minimum_orbit_query_s,
                            max_orbit_query_s=response.maximum_orbit_query_s,
                            additive_nested_delay_s=response.additive_nested_gap_s,
                            left_halo_samples=int((times[start]-left)/dt),
                            right_halo_samples=int((right-times[stop-1])/dt)))
    if not (writes == 1).all():
        raise ValueError("Core has duplicate or missing writes")
    return wave, dict(by_day=reports, core_write_count_min=int(writes.min()),
                      core_write_count_max=int(writes.max()))


def probe(out, protocol):
    started = perf_counter()
    if out.exists():
        raise ValueError("Refusing to overwrite waveform evidence")
    layout, times, ids, rows, orbit, checks = inputs(protocol)
    count, length, bins = (layout[name] for name in ("raw_samples_per_segment", "fft_samples", "rfft_bin_indices"))
    paths = xyz2_p_strings()
    quad = rows.copy()
    quad[:, 5] = 0
    direct_a, direct_b, direct_nominal = triangle_waveforms(
        orbit, paths, quad, times, (0.0, np.pi / 2, rows[:, 5])
    )
    # Re(iH)=−Im(H) and the original catalogue phase is checked separately.
    direct = direct_a - 1j * direct_b
    dense_solver = EqualArmCW(orbit, paths, times, C)
    slow = dense_solver.envelope(quad)
    dense = dense_solver.remodulate(slow, rows[:, 1], times)

    def rfft(wave):
        return np.stack([tdcii_spectra(row.reshape(len(times) // count, count, 3), layout).fft_xyz for row in wave])

    def branches(wave):
        positive, negative = fft_branches(wave, count, length, bins)
        return positive + negative, 1j * (positive - negative)

    raw_a, raw_b = rfft(direct.real), rfft(-direct.imag)
    a, b = branches(dense)
    fft_error = max(relative(a, rfft(dense.real)), relative(b, rfft(-dense.imag)))
    demodulated = direct * np.exp(-2j * np.pi * (rows[:, 1, None] * times))[..., None]
    roundtrip_error = relative(dense_solver.remodulate(demodulated, rows[:, 1], times), direct)
    # Power at and above the envelope-grid Nyquist on the independently
    # evaluated dense envelope, Hann-tapered for the boundary diagnostic.
    envelope_fft = np.fft.fft(
        demodulated.reshape(len(rows), -1, count, 3) * np.hanning(count)[None, None, :, None], axis=2
    )
    envelope_freq = np.abs(np.fft.fftfreq(count, layout["cadence_s"]))
    dense_power = abs(envelope_fft)**2
    denominator = dense_power.sum(axis=(2,3))
    alias = {
        str(n): dict(
            nominal_nyquist_hz=float(n / (2 * count * layout["cadence_s"])),
            max_source_day_tail_fraction=float(np.max(dense_power[:,:,
                envelope_freq >= n / (2 * count * layout["cadence_s"])].sum(axis=(2,3)) / denominator))
        ) for n in protocol["direct_waveform_cases"]["slow_envelope_intervals_per_day"]
    }
    case_indexes = {
        "single": [4], "nearby_pair": [2, 3],
        "low_outer_edge": [0, 1], "internal_boundary": [2, 3], "high_outer_edge": [6, 7],
    }
    seams = {
        "TCB_midnight_86400": int(np.searchsorted(times, 86400)),
        "raw_day_join_86580": count,
    }
    case_phasors = np.exp(1j * rows[:, 5])[:, None, None]
    pulse_comparisons = np.stack((raw_a, raw_b), axis=1)

    def errors(wave):
        spectra_a, spectra_b = branches(wave)
        cases = {}
        for name, subset in case_indexes.items():
            simulated = np.sum(wave[subset] * case_phasors[subset], axis=0)
            reference = direct_nominal[subset].sum(axis=0)
            spectral_simulated = (
                spectra_a[subset] * np.cos(rows[subset, 5])[:, None, None, None]
                + spectra_b[subset] * np.sin(rows[subset, 5])[:, None, None, None]
            ).sum(axis=0)
            spectral_reference = rfft(reference[None])[0]
            cases[name] = dict(
                source_ids=ids[subset].tolist(), waveform_l2=relative(simulated.real, reference.real),
                waveform_peak=relative(simulated.real, reference.real, peak=True),
                sft_l2=relative(spectral_simulated, spectral_reference),
                seams_peak={seam: relative(simulated[j-16:j+16].real, reference[j-16:j+16].real, peak=True)
                            for seam, j in seams.items()}
            )
        return dict(
            cases=cases,
            worst_source_quadrature_l2=max(relative(x, y) for x, y in zip(wave, direct, strict=True)),
            worst_source_xyz_sft_l2=max(relative(x, y) for x, y in zip(
                np.stack((spectra_a, spectra_b), axis=1), pulse_comparisons, strict=True)),
            worst_source_waveform_peak=max(relative(x, y, peak=True) for x, y in zip(wave, direct, strict=True)),
        )

    exact = errors(dense)
    sparse, halos = {}, {}
    portions = protocol["direct_waveform_cases"]
    intervals = portions["slow_envelope_intervals_per_day"]
    halo_samples = portions["time_halo_samples"]
    sparse_waves = []
    for points in intervals:
        wave, info = sparse_wave(orbit, paths, quad, times, points, halo_samples[0])
        current = errors(wave)
        current.update(info)
        if sparse:
            current["max_source_change_relative_to_previous_level"] = max(
                relative(x, y) for x, y in zip(sparse_waves[-1], wave, strict=True)
            )
        sparse_waves.append(wave)
        sparse[str(points)] = current
    selected = sparse_waves[-1]
    halo_waves = []
    for halo in halo_samples:
        wave, info = sparse_wave(orbit, paths, quad, times, intervals[-1], halo)
        current = errors(wave)
        current.update(info)
        if halos:
            current["max_source_change_relative_to_previous_level"] = max(
                relative(x, y) for x, y in zip(halo_waves[-1], wave, strict=True)
            )
        halo_waves.append(wave)
        halos[str(halo)] = current
    final_a, final_b = branches(selected)
    carrier = rows[:, 1]
    reset_error = relative(
        selected[:, count:] * np.exp(-2j * np.pi * carrier * times[count])[:, None, None],
        direct[:, count:],
    )
    positive_branch, negative_branch = fft_branches(dense, count, length, bins)
    phase_check = quad.copy()
    phase_check[:, 5] = rows[:, 5]
    rotation_error = relative(dense_solver.envelope(phase_check), slow * case_phasors)
    wrong_branch = relative(1j * (positive_branch + negative_branch), raw_b)
    direct_phase_error = max(relative(x, y) for x, y in zip(
        (direct * case_phasors).real, direct_nominal, strict=True
    ))

    def worst(source):
        return max(
            source["worst_source_quadrature_l2"], source["worst_source_xyz_sft_l2"],
            source["worst_source_waveform_peak"],
            source.get("max_source_change_relative_to_previous_level", 0),
            *(val[name] for val in source["cases"].values() for name in ("waveform_l2", "sft_l2")),
            *(v for val in source["cases"].values() for v in val["seams_peak"].values())
        )

    worst_exact = max(worst(exact), rotation_error, direct_phase_error)
    envelope_worst = max(worst(v) for v in sparse.values())
    halo_worst = max(worst(v) for v in halos.values())
    out.mkdir(parents=True)
    file = out / "waveform-quadratures.npz"
    seam_idx = np.array([np.arange(j-16,j+16) for j in seams.values()])
    np.savez_compressed(file, source_ids=ids, source_rows=rows, source_frequency_hz=carrier,
                        frequencies_hz=layout["frequency_grid_hz"][bins], fft_bins=bins,
                        a=final_a, b=final_b, direct_a=raw_a, direct_b=raw_b, dense_a=a, dense_b=b,
                        plus_branch=positive_branch, minus_branch=negative_branch,
                        seam_tcb=times[seam_idx], direct_seams=direct[:, seam_idx], dense_seams=dense[:, seam_idx],
                        sparse_seams=selected[:, seam_idx], direct_catalogue_seams=direct_nominal[:, seam_idx])
    match = protocol["acceptance"]
    report = dict(
        schema="TDC II v1.9.3 06.0.2 coherent CW direct response", protocol_sha256=sha(CONFIG), source_ids=ids.tolist(),
        source_sha256=array_sha(rows, "<f8"), inputs_sha256=checks,
        raw_times_tcb_s=[float(times[0]), float(times[count]), float(times[-1])],
        source_epoch_tcb_s=protocol["phase_epoch_tcb_s"],
        equal_arm_min_light_time_s=dense_solver.light_time_min_s, equal_arm_max_light_time_s=dense_solver.light_time_max_s,
        orbit_query_bounds_s=dense_solver.bounds_s, max_additive_nested_delay_s=dense_solver.additive_nested_gap_s,
        measured_query_bounds_s=[dense_solver.minimum_orbit_query_s,dense_solver.maximum_orbit_query_s],
        direct_reconstruction=exact, envelope=sparse, time_halos=halos,
        wrong_carrier_day_reset_relative_error=reset_error, wrong_negative_branch_sign_relative_error=wrong_branch,
        phase_rotation_l2=rotation_error, triangle_catalogue_phase_recomposition_l2=direct_phase_error,
        carrier_round_trip_relative_error=roundtrip_error, fft_branch_roundtrip_relative_error=fft_error,
        envelope_alias_diagnostics=alias,
        max_reconstruction_error=worst_exact,
        source_negative_branch_min_l2_fraction=min(float(np.linalg.norm(n)/np.linalg.norm(p))
                                                  for n, p in zip(negative_branch, positive_branch, strict=True)),
        worst_envelope_sft_and_refinement_relative=envelope_worst, worst_time_halo_sft_and_refinement_relative=halo_worst,
        gates=dict(
            unthinned=worst_exact <= match["full_rate_round_trip_max_relative"],
            roundtrip=max(fft_error, roundtrip_error) <= match["full_rate_round_trip_max_relative"],
            envelope=envelope_worst <= match["consecutive_expansion_limit"],
            halos=halo_worst <= match["consecutive_expansion_limit"],
        ),
        quadratures_sha256=sha(file), wall_seconds=perf_counter()-started,
    )
    (out / "waveform-verification.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: report[k] for k in ("source_ids", "gates", "max_reconstruction_error",
          "worst_envelope_sft_and_refinement_relative", "worst_time_halo_sft_and_refinement_relative", "wall_seconds")}))
    return all(report["gates"].values())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    raise SystemExit(0 if probe(args.out, read(CONFIG)) else 1)
