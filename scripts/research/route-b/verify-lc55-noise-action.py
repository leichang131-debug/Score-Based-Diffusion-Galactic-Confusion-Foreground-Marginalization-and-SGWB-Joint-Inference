#!/usr/bin/env python3
"""Independent physical-noise operator check in the LC5.5 coordinates."""
import argparse
import json
from pathlib import Path
import resource
import runpy
import sys
from time import perf_counter

import numpy as np

ROOT=Path.cwd()
RUNNER=ROOT/"scripts/research/route-b/audit-tdcii-p66-lc55.py"
if Path(__file__).resolve().with_name(RUNNER.name).is_file():
    RUNNER=Path(__file__).resolve().with_name(RUNNER.name)
M=runpy.run_path(str(RUNNER))


def main():
    from sgwb_diffusion.physics.tdcii_finite_window import real_fft_projection
    from sgwb_diffusion.likelihoods.tdcii_null_basis import XYZ_BASIS

    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    start=perf_counter()
    cfg=M["registered"]()
    pn=runpy.run_path(str(M["ROUTE"]/"run-tdcii-p6-pn.py"))
    ctx=pn["load_context"](point_index=1)
    _,_,layout,freq,driver,_,_,_,_,_,_,_,_=ctx
    *_,grid,near,far,vectors=M["L54"]["setup"]()
    theta=grid[0]
    psds,project,stationary_freq=M["stationary_setup"](ctx)
    parts=psds(theta)
    d=len(freq)*12
    one=np.arange(d).reshape(2,2,len(freq),3).transpose(1,2,0,3).ravel()
    signs=np.tile([1,1,1,-1,-1,-1],d//6)
    tf=np.fft.rfft(real_fft_projection(layout,np.arange(len(freq))),axis=-1)[:,1:-1].copy()
    n,dt=len(driver.time_tcb_s),driver.cadence_s
    generator=np.random.default_rng(2612660559)
    vector=generator.standard_normal(d)
    vector_raw=np.empty(d)
    vector_raw[one]=signs*vector
    axes=(0,1,6,7,8,9)
    derivative=M["noise_derivatives"](parts,stationary_freq,theta)
    modes=[("Cn",parts.sum(axis=0))]
    modes.extend((name,sum(v[i]*a for i,a in zip(axes,derivative,strict=True)))
                 for name,v in zip(cfg["physical"]["directions"],vectors,strict=True) if np.any(v[list(axes)]))
    errors={}
    for name,psd in modes:
        raw=M["LC5"]["psd_action"](tf,XYZ_BASIS@psd@XYZ_BASIS.T,vector_raw,n,dt)
        expected=raw[one]*signs
        calculated=project(psd)@vector
        errors[name]=M["LC5"]["relative_peak"](calculated,expected)
        print(name,errors[name],flush=True)
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024)
    elapsed=perf_counter()-start
    limit=cfg["tolerances"]["noise_cov_operator_rel"]
    M["check"](rss<=cfg["budget"]["rss_gib"]*2**30 and elapsed<=cfg["budget"]["seconds_per_stage"],"Operator budget")
    record=dict(config_sha256=M["digest"](M["CONFIG"]), script_sha256=M["digest"](Path(__file__)),
                passed=max(errors.values())<=limit, max_relative_error=max(errors.values()),
                by_mode=errors, wall_seconds=elapsed, rss_bytes=rss,
                axis_group_without_noise_derivative="galactic_A2_alpha2")
    args.output.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    M["check"](record["passed"],"Stationary noise covariance action")


if __name__=="__main__":
    main()
