#!/usr/bin/env python3
"""Regenerate every observation component via the time-domain pilot response."""

import argparse
from contextlib import redirect_stdout
import importlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from pilot_inputs import ROOT, UPSTREAM, digest, read_json, require
from sgwb_diffusion.data.preprocessing import td_segment_spectra
from sgwb_diffusion.likelihoods.gaussian import make_gaussian_loglike
from sgwb_diffusion.likelihoods.matched_gaussian import make_matched_gaussian
from sgwb_diffusion.physics.tdi import simulate_daily_xyz

RUN = importlib.import_module("run-p3-6-injections")
FIT = RUN.FIT


def generate_common(handoff, theta, root_seed):
    sys.path.insert(0, str(UPSTREAM))
    from Triangle.Orbit import Orbit
    from Triangle.Constants import SACC_nominal, SOMS_nominal
    from py_code.lisa_generate import generate_TDI_data

    obs = read_json(FIT.SHARED / "observation.json")
    orbit_report = read_json(FIT.ROUTE / "p2.3-256-source-multiday/verification.json")["input"]["orbit_file_sha256"]
    for name, sha in orbit_report.items():
        require(digest(UPSTREAM / name) == sha, f"Changed orbit: {name}")
    np.testing.assert_allclose(theta[:2] * [1e-15,1e-12], [SACC_nominal,SOMS_nominal], rtol=1e-15)
    orbit = obs["cases"]["fit_081"]
    components = {name: [] for name in RUN.COMPONENTS[:4]}
    seeds, wall = [], []
    indices = handoff["original_retained_bin_indices"]
    for day in handoff["days_one_based"]:
        start = perf_counter()
        directory = UPSTREAM / orbit["orbit_dir_template"].format(chunk1=day)
        daily = Orbit(OrbitDir=str(directory), pn_order=orbit["pn_order"])
        for i, name in enumerate(components, 1):
            stream = [root_seed, 2, int(day), i]
            seed = int(np.random.SeedSequence(stream).generate_state(1)[0])
            np.random.seed(seed)
            seeds.append({"day": int(day), "component": name, "stream": stream, "seed": seed})
            with redirect_stdout(sys.stderr):
                if i <= 2:
                    xyz = simulate_daily_xyz(daily, None, obs, acc_noise=i == 1, oms_noise=i == 2)
                else:
                    isolated = theta.copy()
                    isolated[[2, 6, 8]] = -np.inf
                    keep = 6 if i == 3 else 8
                    isolated[keep] = theta[keep]
                    sim = generate_TDI_data(noise=False, signal_type="noise+dwd+ast+sw", day_number=1,
                                            fsample=obs["sample_rate_hz"], orbit_type="equal",
                                            orbit_dir=str(directory), parameters=isolated)
                    xyz = np.column_stack([sim.measurements[key] for key in obs["tdi_measurements"]])
            f, coeff, _ = td_segment_spectra(xyz, obs)
            np.testing.assert_array_equal(f[indices], handoff["frequency_hz"])
            components[name].append(coeff[indices])
        wall.append(perf_counter() - start)
        print(f"Time-domain common components generated for day {day}", flush=True)
    return {key: np.stack(value) for key, value in components.items()}, seeds, wall


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--quadratures", type=Path)
    args = parser.parse_args()
    start = perf_counter()
    cfg = read_json(RUN.CONFIG)
    quad = args.quadratures or ROOT / read_json(FIT.CONFIG.with_name("p3.4-matched-likelihood.json"))["local_source_quadratures"]
    handoff, source, cache, cal, quad_hash = RUN.prepare(quad)
    theta = handoff["injection_code"]
    f, factor, h0 = handoff["frequency_hz"], float(handoff["likelihood_factor"]), float(handoff["hubble_s_inv"])
    tables = {key: handoff[key] for key in ("response", "acc_transfer", "oms_transfer")}
    root = cfg["root_seed"]
    phase = RUN.draw_observation(theta, root, 2, 0, handoff, source, RUN.spectral_roots(tables), cal)
    components, seeds, wall = generate_common(handoff, theta, root)
    for name in RUN.COMPONENTS[4:]:
        components[name] = phase[name]
    shared = sum(components[name] for name in RUN.COMPONENTS[:4])
    components["P"] = shared + components["population_phase"]
    components["G_matched"] = shared + components["matched_gaussian_latent"]
    require(all(np.isfinite(x).all() and np.any(x != 0) for x in components.values()), "Invalid bridge coefficient")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    data = out / "time-domain-coefficients.npz"
    np.savez_compressed(data, frequency_hz=f, days_one_based=handoff["days_one_based"], **components)
    for method in ("P_original", "P_matched"):
        csd = RUN.left_csd(components["P"])
        packed = {"frequency": f, "data/obs_csd_star": csd,
                  **{f"tables/{key}": value for key, value in tables.items()}}
        original = method == "P_original"
        evaluate = (make_gaussian_loglike(packed, factor, h0) if original
                    else make_matched_gaussian(packed, factor, h0, **RUN.matched_options(cache, cal)).loglike)
        seed = int(RUN.rng_for(root, 2, 0, 10+int(not original)).integers(0, 2**32, dtype=np.uint32))
        FIT.run_fit(out, method, seed, handoff,
                    ({"id": method, "likelihood": "A-original" if original else "A-matched"},
                     "td-bridge-00:P", evaluate, float(evaluate(theta)), csd),
                    {**cfg, "absolute_loglike_tolerance": read_json(FIT.CONFIG)["absolute_loglike_tolerance"]})
    info = {
        "status": "pass_one_time_domain_paired_observation_and_two_fits", "config_sha256": digest(RUN.CONFIG),
        "implementation_sha256": digest(Path(__file__)), "source_quadratures_sha256": quad_hash,
        "component_time_domain_streams": seeds, "foreground_streams": {"population": [root,2,0,5], "gaussian": [root,2,0,6]},
        "coefficient_archive_sha256": digest(data), "coefficients_sha256": {key: RUN.array_hash(x) for key,x in components.items()},
        "daily_generation_seconds": wall, "wall_seconds": perf_counter() - start,
        "fit_summary_sha256": {name: digest(out / name / "summary.json") for name in ("P_original", "P_matched")},
    }
    (out / "verification.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print("Time-domain bridge passed", flush=True)


if __name__ == "__main__":
    main()
