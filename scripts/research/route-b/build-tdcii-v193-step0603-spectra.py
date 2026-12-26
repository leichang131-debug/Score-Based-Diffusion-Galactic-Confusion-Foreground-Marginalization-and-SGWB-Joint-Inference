#!/usr/bin/env python3
"""Rebuild the two-day equal-arm spectrum and compare each archived component."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from Triangle.Orbit import Orbit
from sgwb_diffusion.likelihoods.tdcii_stationary_spectrum import (
    COMPONENTS, TABLE_NAMES, build_stationary_tables, stationary_component_psds,
)
from sgwb_diffusion.physics.tdcii_finite_window import stationary_real_covariance


PROTOCOL = Path("configs/research/route-b/v193-step0603/protocol.json")
PAIR = Path("configs/research/route-a/tdcii-p2-paired.json")
FIT = Path("configs/research/route-b/tdcii-p6-matrix.json")
P62 = Path("configs/research/route-b/tdcii-p6-oms-verification.json")
P3 = Path("results/research/route-a/p3-tdcii-correlated/finite-window-cache.npz")
LC2 = Path("results/research/route-b/p66-tdcii-lc2")
TRIANGLE = Path("external/triangle-simulator")
ORBIT = TRIANGLE / "OrbitData/TaijiEqualArmOrbit"
POINT_NAMES = ("truth", "acc_oms_zero")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def relative(a, b):
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))


def build(protocol_path, out, expanded):
    protocol = read(protocol_path)
    for path in (PAIR, FIT, P62, P3):
        if sha(path) != protocol["pinned_sha256"][path.as_posix()]:
            raise ValueError(f"Changed registered spectral input {path}")
    p62 = read(P62)
    for base, record in ((TRIANGLE, p62["triangle_sha256"]), (ORBIT, p62["orbit_sha256"])):
        for file, expected in record.items():
            path = base/file
            if sha(path) != expected or expected != protocol["pinned_sha256"][path.as_posix()]:
                raise ValueError(f"Changed registered orbit or Triangle code {path}")
    oracle_path = LC2/"oracle.npz"
    if sha(oracle_path) != read(LC2/"oracle.json")["archive_sha256"]:
        raise ValueError("Changed accepted LC2 dense component archive")
    layout = protocol["layout"]
    length = layout["raw_samples_per_day"]*layout["days"]
    cadence = layout["cadence_s"]
    start = layout["raw_day_starts_tcb_s"][0]
    point = np.asarray(protocol["physical_theta"], dtype=float)
    np.testing.assert_array_equal(point, read(FIT)["fixed_registered_points"][1])
    stress = point.copy()
    stress[:2] = 0
    theta = np.stack((point, stress))
    quad = read(PAIR)["sky_quadrature"]
    orbit = Orbit(OrbitDir=str(ORBIT), tstart=0, pn_order=0)
    before = perf_counter()
    tables = build_stationary_tables(orbit, start, length, cadence, **quad)
    table_seconds = perf_counter()-before

    with np.load(P3, allow_pickle=False) as p3, np.load(oracle_path, allow_pickle=False) as oracle:
        hubble = p3["hubble_si"].item()
        np.testing.assert_equal(length, p3["length"].item())
        np.testing.assert_equal(cadence, p3["cadence_s"].item())
        np.testing.assert_array_equal(tables["frequency_hz"][1:-1], p3["stationary_frequency_hz"])
        np.testing.assert_array_equal(layout["raw_day_starts_tcb_s"], p3["day_start_tcb_s"])
        np.testing.assert_array_equal(point, oracle["theta"][0])
        if oracle["names"][0] != "truth":
            raise ValueError("Missing LC2 dense truth reference")
        blocks = [stationary_component_psds(tables, t, hubble) for t in theta]
        err = {"summed_response_vs_p3": relative(2*tables["response"][1:-1], p3["summed_response"])}
        for index, name in enumerate(COMPONENTS):
            cov = stationary_real_covariance(p3["transfer"], blocks[0][name][1:-1], length, cadence)
            err[name+"_dense_60d_vs_lc2"] = relative(cov, oracle["components"][0, index+1])
            if name in ("ACC", "OMS"):
                err[name+"_unit_60d_vs_p3"] = relative(
                    cov/point[index]**2, p3[f"{name.lower()}_real_for_code_unit"])

    # Reject an erroneous physical endpoint even if mean removal suppresses it.
    spectra = np.asarray([[b[name] for name in COMPONENTS] for b in blocks])
    if np.any(spectra[:, :, [0, -1]]) or np.any(spectra[1, :2]):
        raise ValueError("Changed stationary endpoint or zero-noise convention")
    np.testing.assert_array_equal(spectra[0, 2:], spectra[1, 2:])
    minima, hermitian = {}, {}
    for name, spectrum in zip(COMPONENTS, spectra[0], strict=True):
        max_abs = float(np.max(np.abs(spectrum)))
        normalized = spectrum / max_abs
        adjoint = normalized.conj().swapaxes(-1, -2)
        hermitian[name] = float(np.linalg.norm(normalized-adjoint)/np.linalg.norm(normalized))
        minima[name] = float(np.linalg.eigvalsh((normalized+adjoint)/2).min())
    if (max(err.values()) > protocol["acceptance"]["matrix_relative_frobenius_max"]
            or max(hermitian.values()) > protocol["acceptance"]["normalized_symmetry_max"]
            or min(minima.values()) < -1e-12):
        raise ValueError(f"Physical spectrum validation failed: {err}, {hermitian}, {minima}")

    payload = dict(tables, theta=theta, point_names=POINT_NAMES, component_names=COMPONENTS,
                   hubble_si=hubble, raw_length=length, cadence_s=cadence, start_tcb_s=start)
    archive = out/"spectral-tables.npz"
    with archive.open("xb") as stream:
        np.savez_compressed(stream, **payload)
    if expanded is not None:
        with expanded.open("xb") as stream:
            np.savez_compressed(stream, **payload, left_psds=spectra)
    report = dict(
        passed=True, protocol_sha256=sha(protocol_path), archive_sha256=sha(archive),
        replay_code_sha256=sha(Path(__file__)),
        lc2_oracle_sha256=sha(oracle_path), p3_cache_sha256=sha(P3),
        time_length=length, frequencies_including_endpoints=len(tables["frequency_hz"]),
        cadence_s=cadence, stage_midpoint_tcb_s=start+length*cadence/2, sky_quadrature=quad,
        physical_frequency_units="Hz", psd_units="fractional-frequency squared per Hz",
        orientation="left-conjugated E[conj(Z_i) Z_j]",
        physical_endpoints="DC and even Nyquist zero for each component",
        overlap_frobenius_errors=err, hermitian_residuals=hermitian,
        minimum_eigenvalues_scaled_by_component_peak=minima, spectral_table_seconds=table_seconds,
        stationary_blocks=list(COMPONENTS), foreground="separate coherent source term",
        independent_physical_confirmation_opened=False,
    )
    with (out/"spectral-validation.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expanded", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = build(args.protocol, args.out, args.expanded)
    print(json.dumps(report, indent=2, allow_nan=False))
