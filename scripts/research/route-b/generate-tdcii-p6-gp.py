#!/usr/bin/env python3
"""Generate a registered P6 G/P pair and emit observation-only bundles."""

import argparse
import json
from pathlib import Path
import runpy

import numpy as np

from sgwb_diffusion.data.tdcii_p6_contract import build_registry, save_fft_bundle
from sgwb_diffusion.data.tdcii_preprocessing import tdcii_spectra
from sgwb_diffusion.physics.tdcii_detector import midpoint_sensitivity, snapshot_xyz_tables
from sgwb_diffusion.physics.tdcii_pair import draw_stationary_xyz

HERE = Path(__file__).resolve().parent
PN = runpy.run_path(str(HERE/"run-tdcii-p6-pn.py"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--observation-id", default="tdcii-p6-gp-development-000000")
    parser.add_argument("--evaluation", type=Path, help="Separate destination for truth and components")
    args = parser.parse_args()
    frozen = json.loads(PN["PLAN"].read_bytes())
    registry = build_registry(frozen)
    rows = [r for r in registry["observations"]
            if r["role"] == "gp_development" and r["id"] == args.observation_id]
    if not rows:
        parser.error("unknown registered G/P observation ID")
    row, = rows
    if args.output.exists() or (args.evaluation is not None and args.evaluation.exists()):
        parser.error("generation destinations must be fresh")
    if args.evaluation is not None and args.evaluation.resolve().is_relative_to(args.output.resolve()):
        parser.error("evaluation must be outside the inference directory")
    ctx = PN["load_context"](point_index=row["index"])
    _, plan, layout, frequency, driver, orbit, theta, _, _, _, _, pair, hubble = ctx
    np.testing.assert_array_equal(theta, plan["fixed_registered_points"][row["index"]])
    fg, _, _ = PN["foreground"]([row],ctx)
    dt, n = driver.cadence_s, len(driver.time_tcb_s)
    positive = np.fft.rfftfreq(n,dt)[1:-1]
    midpoint = midpoint_sensitivity(orbit,driver.time_tcb_s[0],n*dt)
    oms = snapshot_xyz_tables(midpoint,positive,[])["oms_transfer"]*(theta[1]*1e-12)**2
    psds = PN["context_psds"](driver,orbit,theta,pair,hubble) | {"OMS":oms}
    parts = {}
    for name, psd in psds.items():
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(row["stream_keys"][name])))
        xyz = draw_stationary_xyz(rng,psd,n,dt).reshape(2,-1,3)
        parts[name] = tdcii_spectra(xyz,layout).fft_xyz
    shared = sum(parts.values())
    obs = {law:shared+fg[i,0] for i,law in enumerate(("G","P"))}
    error = float(np.max(np.abs((obs["P"]-obs["G"])-(fg[1,0]-fg[0,0]))) / max(
        np.max(np.abs(x)) for x in obs.values()))
    if error > plan["acceptance"]["component_closure_relative_max"]:
        raise ValueError("P6 G/P closure failed")
    args.output.mkdir(parents=True,exist_ok=False)
    evaluation = args.evaluation or args.output/"evaluation.npz"
    evaluation.parent.mkdir(parents=True, exist_ok=True)
    with evaluation.open("xb") as stream:
        np.savez_compressed(stream, theta=theta, foreground=fg, **parts)
    archives=[]
    for run in registry["posterior_runs"]:
        if run["id"]!=row["id"]:
            continue
        path = args.output/f"{run['cell']}-{run['method']}.npz"
        save_fft_bundle(path,obs[run["cell"]],frequency,run)
        archives.append({"run":run,"archive":path.name,"sha256":PN["digest"](path)})
    out={"realization_id":row["id"],"stream_keys":row["stream_keys"],
         "pair_closure_relative":error,"bundles":archives,"p5_locked_read":False,
         "evaluation_sha256":PN["digest"](evaluation),
         "truth_is_separate":True,"config_sha256":PN["digest"](PN["PLAN"])}
    (args.output/"generation.json").write_text(json.dumps(out,indent=2)+"\n")
    print(f"Generated {row['id']} with closure {error:.3g}",flush=True)


if __name__=="__main__":
    main()
