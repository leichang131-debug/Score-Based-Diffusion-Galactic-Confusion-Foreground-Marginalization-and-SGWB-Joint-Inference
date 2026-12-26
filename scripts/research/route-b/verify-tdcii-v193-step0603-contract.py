#!/usr/bin/env python3
"""Check production preprocessing parity and reject invalid covariance inputs."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from sgwb_diffusion.data.tdcii_preprocessing import tdcii_spectra
from sgwb_diffusion.likelihoods.tdcii_null_basis import XYZ_BASIS
from sgwb_diffusion.likelihoods.tdcii_stationary_operator import (
    EmbeddedTimeCovariance, ObservationOperator, PeriodicTimeCovariance, one_sided_multiplier,
)
from sgwb_diffusion.likelihoods.tdcii_stationary_spectrum import stationary_component_psds


PROTOCOL = Path("configs/research/route-b/v193-step0603/protocol.json")


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def rejected(call):
    try:
        call()
    except ValueError:
        return True
    raise ValueError("Invalid input was accepted")


def main(protocol, output, archive):
    cfg = json.loads(protocol.read_text())
    for name, expected in cfg["pinned_sha256"].items():
        if sha(Path(name)) != expected:
            raise ValueError(f"Frozen input changed: {name}")
    parent = json.loads(Path(cfg["parent_decision"]).read_text())
    if (not parent["passed"] or not parent["eligible_for_06_0_3"]
            or parent["preexisting_sampler_pause_flags"] != cfg["legacy_sampling"]):
        raise ValueError("Missing 06.0.2 admission")
    spec = cfg["layout"]
    days = spec["days"]
    nraw = spec["raw_samples_per_day"]
    nfft = spec["fft_samples"]
    n = days*nraw
    dt = spec["cadence_s"]
    bins = np.arange(spec["full_fft_bin_inclusive"][0], spec["full_fft_bin_inclusive"][1]+1)
    starts = np.arange(days)*nraw
    obs = ObservationOperator(n,nfft,starts+spec["crop_each_side"],bins)
    rng = np.random.default_rng(np.random.SeedSequence([
        cfg["development_rng"]["root"],cfg["development_rng"]["roles"]["timing"]]))
    x = rng.standard_normal((n,3))
    layout = dict(raw_samples_per_segment=nraw, fft_samples=nfft,
                  frequency_grid_hz=np.fft.rfftfreq(nfft,dt), rfft_bin_indices=bins,
                  cadence_s=dt, raw_start_indices=starts+int(spec["raw_day_starts_tcb_s"][0]/dt))
    old = tdcii_spectra(x.reshape(days,nraw,3),layout)
    stable = old.fft_xyz @ XYZ_BASIS.T
    expected = np.concatenate((stable.real,-stable.imag),axis=-1).ravel()
    parity = float(np.linalg.norm(obs.forward(x)-expected)/np.linalg.norm(expected))
    if parity > cfg["acceptance"]["vector_relative_l2_max"]:
        raise ValueError("Existing preprocessing changed")
    small = 12
    eye = np.broadcast_to(np.eye(3), (small//2+1,3,3)).copy().astype(complex)
    broken_hermitian = eye.copy()
    broken_hermitian[2, 1, 0] = 0.5j
    broken_endpoint = eye.copy()
    broken_endpoint[0, 0, 1] = 0.2j
    broken_endpoint[0, 1, 0] = -0.2j
    broken_psd = eye.copy()
    broken_psd[2, 0, 0] = -1.
    bad_lag = np.zeros((small,3,3))
    bad_lag[0, 0, 1] = 1.
    guards = dict(
        nonhermitian=rejected(lambda: one_sided_multiplier(broken_hermitian,dt,small)),
        nonreal_endpoint=rejected(lambda: one_sided_multiplier(broken_endpoint,dt,small)),
        negative_spectral_eigenvalue=rejected(lambda: one_sided_multiplier(broken_psd,dt,small)),
        invalid_grid=rejected(lambda: one_sided_multiplier(eye,dt,small+2)),
        nonfinite_spectrum=rejected(lambda: PeriodicTimeCovariance(small,np.full_like(eye,np.nan))),
        complex_time=rejected(lambda: obs.forward(x.astype(complex))),
        nonfinite_coordinates=rejected(lambda: obs.adjoint(np.full(obs.dimension,np.nan))),
        duplicate_fft_bin=rejected(lambda: ObservationOperator(n,nfft,starts,[87,87])),
        nonsymmetric_zero_lag=rejected(lambda: EmbeddedTimeCovariance(bad_lag)),
    )
    with np.load(archive,allow_pickle=False) as file:
        tables = {name:file[name] for name in ("frequency_hz","response","acc_transfer","oms_transfer")}
        package = stationary_component_psds(tables,np.array(cfg["physical_theta"]),file["hubble_si"].item())
    psd = sum(package.values())
    # White finite-window covariance checks use /dt at the endpoints and /2dt
    # at the doubled interior bins. For the physical generator endpoints are zero.
    endpoint_psd = eye.copy()
    endpoint_psd[1:-1] *= 2
    standard = one_sided_multiplier(endpoint_psd,dt,small)
    continuation = one_sided_multiplier(2*eye,dt,small,endpoint_convention="interior_continuation")
    np.testing.assert_array_equal(standard,continuation)
    np.testing.assert_array_equal(standard,eye/dt)
    process = PeriodicTimeCovariance(n,one_sided_multiplier(psd,dt,n))
    y = rng.standard_normal(obs.dimension)
    source = obs.adjoint(y)
    total = lambda: obs.forward(process.matvec(obs.adjoint(y)))
    stages = {"A_forward": lambda: obs.forward(x), "A_adjoint": lambda: obs.adjoint(y),
              "global_Ft_S_F": lambda: process.matvec(source), "projected_stationary_matvec": total}
    durations = {}
    for name, call in stages.items():
        call()
        samples = []
        for _ in range(9):
            start = perf_counter()
            value = call()
            samples.append(perf_counter()-start)
            if not np.isfinite(value).all():
                raise ValueError(f"Nonfinite output: {name}")
        durations[name] = {"samples_s": samples, "median_s": float(np.median(samples))}
    result = dict(
        passed=True, protocol_sha256=sha(protocol), spectral_tables_sha256=sha(archive),
        raw_observation_parity_relative=parity, existing_local_flat_psd_factor=old.fft_psd_factor,
        multiplied_by_local_flat_factor=False, physical_multiplier_endpoints_exact_zero=not bool(np.any(process.multiplier[[0,-1]])),
        endpoint_known_answer=True, input_rejections=guards, timings=durations,
        timings_scope="Prebuilt two-day periodic equal-arm stationary CPU operator; excludes spectral build, solve, determinant and inference",
        platform=[platform.system(),platform.machine()], numpy=np.__version__,
        legacy_sampling=cfg["legacy_sampling"], independent_physical_confirmation_opened=False,
    )
    with output.open("x") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print("PASS historical preprocessing, normalization, rejection tests and timed matrix-free actions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=PROTOCOL)
    parser.add_argument("--spectra",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    main(args.protocol,args.output,args.spectra)
