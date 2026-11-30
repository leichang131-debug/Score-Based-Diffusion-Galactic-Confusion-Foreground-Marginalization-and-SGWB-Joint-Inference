#!/usr/bin/env python3
"""Fit independent population observations on the eight-day completed high band."""

import argparse
import importlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from pilot_inputs import digest, read_json, require

SOURCE = importlib.import_module("run-p3-6-source-convergence")
RUN, FIT = SOURCE.RUN, SOURCE.FIT
CONFIG = SOURCE.CONFIG


def draw_coefficients(cache, truth, factor, h0, root, index):
    f = cache["frequency_hz"]
    tables = {key: cache[key] for key in ("response", "acc_transfer", "oms_transfer")}
    roots = RUN.spectral_roots(tables)
    conv = 3 * h0**2 / (4 * np.pi**2 * f**3)
    ast, sw = RUN.spectrum_components(f, truth)[1:]
    scale = ((truth[0]*1e-15)**2, (truth[1]*1e-12)**2, conv*ast, conv*sw)
    size = (len(cache["days_one_based"]),len(f),3)
    data = {}
    for stream, (name, table, amp) in enumerate(
        zip(RUN.COMPONENTS[:4], ("acc_transfer", "oms_transfer", "response", "response"), scale, strict=True), 1
    ):
        rng = RUN.rng_for(root,4,index,stream)
        z = (rng.normal(size=size) + 1j*rng.normal(size=size))/np.sqrt(2)
        data[name] = np.einsum("fij,dfj->dfi",roots[table],z).conj()*np.sqrt(factor*amp)[...,None]
    shared = sum(data.values())
    data["population_phase"] = cache["population"][index]
    data["matched_gaussian_latent"] = cache["gaussian"][index]
    data["P"] = shared + data["population_phase"]
    data["G_matched"] = shared + data["matched_gaussian_latent"]
    require(all(np.isfinite(x).all() for x in data.values()), "Invalid expanded coefficients")
    return tables, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True, type=Path)
    parser.add_argument("--index", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    start = perf_counter()
    cfg = read_json(CONFIG)
    require(0 <= args.index < cfg["expanded_injections"], "Unknown expanded injection index")
    design = read_json(args.source_run / "verification.json")
    archive = args.source_run / design["artifact"]["name"]
    require(digest(CONFIG) == design["config_sha256"] and digest(archive) == design["artifact"]["sha256"],
            "Unexpected response archive")
    require(design["guard_pass"], "Outer frequency guards failed numerical acceptance")
    cache = FIT.read_npz(archive)
    available, _ = FIT.preflight(read_json(FIT.CONFIG),read_json(FIT.MATRIX))
    ref = read_json(RUN.CONFIG)
    ref["absolute_loglike_tolerance"] = read_json(FIT.CONFIG)["absolute_loglike_tolerance"]
    theta = available["injection_code"]
    f, factor, h0 = cache["frequency_hz"],float(available["likelihood_factor"]),float(available["hubble_s_inv"])
    tables, components = draw_coefficients(cache,theta,factor,h0,ref["root_seed"],args.index)
    out = args.output / f"expanded-{args.index:02d}"
    out.mkdir(parents=True,exist_ok=False)
    coeff_path = out / "coefficients.npz"
    np.savez_compressed(coeff_path,frequency_hz=f,days_one_based=cache["days_one_based"],**components)
    cal = read_json(FIT.SHARED / "foreground-reweighting.json")
    table = read_json(FIT.ROUTE.parent / "shared/p1.5-foreground-reweighting/verification.json")["calibrated_bands"]
    cal["catalogue_power"] = np.asarray([x["source_power"] for x in table])
    results = {}
    methods = RUN.METHODS if args.index == 0 else RUN.METHODS[:2]
    for i, method in enumerate(methods):
        data = "G_matched" if method == "G_matched_control" else "P"
        csd = RUN.left_csd(components[data])
        packed = {"frequency": f, "data/obs_csd_star": csd, **{f"tables/{k}":v for k,v in tables.items()}}
        original = method == "P_original"
        evaluator = (RUN.make_gaussian_loglike(packed,factor,h0) if original else
                     RUN.make_matched_gaussian(packed,factor,h0,**RUN.matched_options(cache,cal)).loglike)
        seed = int(RUN.rng_for(ref["root_seed"],4,args.index,10+i).integers(0,2**32,dtype=np.uint32))
        entry = ({"id": method,"likelihood": "A-original" if original else "A-matched"},
                 f"{out.name}:{data}", evaluator,float(evaluator(theta)),csd)
        row = FIT.run_fit(out, method,seed,available,entry,ref)
        results[method] = {"ess_pass": row["weighted_posterior_ess"] >= ref["minimum_weighted_ess"],
                           "summary_sha256": digest(out/method/"summary.json")}
    report = {"status": "completed_expanded_population_injection", "config_sha256": digest(CONFIG),
              "implementation_sha256": digest(Path(__file__)), "source_archive_sha256": digest(archive),
              "observation": out.name, "streams": {name:[ref["root_seed"],4,args.index,i]
                                                    for i,name in enumerate(RUN.COMPONENTS,1)},
              "coefficients_sha256": {key:RUN.array_hash(x) for key,x in components.items()},
              "archive_sha256": digest(coeff_path), "fits": results, "wall_seconds": perf_counter()-start}
    (out/"verification.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(f"Finished {out.name}",flush=True)


if __name__ == "__main__":
    main()
