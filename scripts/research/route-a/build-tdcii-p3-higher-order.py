#!/usr/bin/env python3
"""Compute exact independent-phase fourth moments for the frozen probe coordinates."""

import argparse
import json
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np

from verify_tdcii_p2_pilot import ROOT, SIMULATOR, digest, file_digest, frozen_inputs, read
from sgwb_diffusion.data.tdcii_windows import tdcii_window
from sgwb_diffusion.physics.foreground import source_power, target_band_power
from sgwb_diffusion.physics.tdcii_convergence import complex_envelope, windowed_branches
from sgwb_diffusion.physics.tdcii_detector import xyz2_p_strings
from sgwb_diffusion.physics.tdcii_finite_window import complex_to_real, stationary_real_covariance
from sgwb_diffusion.physics.tdcii_gb import tdifly_parameters
from sgwb_diffusion.likelihoods.gaussian import spectrum_components

ROUTE = ROOT / "configs/research/route-a"
RESULTS = ROOT / "results/research/route-a"
CONFIG = ROUTE / "tdcii-p3-higher-order.json"
HERE = Path(__file__).resolve()


def stationary_real(saved, theta):
    f = saved["stationary_frequency_hz"]
    h0 = saved["hubble_si"].item()
    omega = spectrum_components(f, theta)[1:].sum(axis=0)
    left = saved["summed_response"]*(3*h0**2*omega/(4*np.pi**2*f**3))[:, None, None]
    return (stationary_real_covariance(saved["transfer"], left, saved["length"].item(), saved["cadence_s"].item())
            + theta[0]**2*saved["acc_real_for_code_unit"] + theta[1]**2*saved["oms_real_for_code_unit"])


def source_probes(generators, rows, layout, bins, harmonic):
    params = tdifly_parameters(rows)
    carriers = rows[:, 1]
    nfft, dt = layout["fft_samples"], layout["cadence_s"]
    pairs = [windowed_branches(complex_envelope(g(params,domain="frequency"),g,carriers,harmonic),
                               carriers,bins[None],harmonic,nfft,dt) for g in generators]
    return [np.stack([pair[k] for pair in pairs],axis=1) for k in (0,1)]


def run(args):
    start = perf_counter()
    cfg, old = read(CONFIG), read(ROUTE/"tdcii-p2-convergence.json")
    p2 = read(RESULTS/"p2-tdcii-handoff/verification.json")
    ens = read(RESULTS/"p2-tdcii-ensemble/verification.json")
    cal = read(RESULTS/"p2-tdcii-calibration/controlled.json")
    conv = read(RESULTS/"p2-tdcii-convergence/verification.json")
    p34 = read(RESULTS/"p3-tdcii-correlated/cache-build.json")
    checks = {"fixture":p2["archive"]["sha256"], "cache":p34["cache"]["sha256"],
              "pool":conv["pool_sha256"], "convergence":conv["artifact_sha256"]}
    if any(file_digest(getattr(args,k))!=v for k,v in checks.items()):
        raise ValueError("Frozen input digest mismatch")
    pilot,handoff,inputs,cat,_ = frozen_inputs(args.bright_map)
    with np.load(args.fixture,allow_pickle=False) as f:
        theta,points,times,positions,left_anchor,pseudo_anchor = (f[k] for k in (
            "theta","points","time_tcb_s","probe_bin_positions","probe_covariance","probe_pseudocovariance"))
    with np.load(args.cache,allow_pickle=False) as f:
        saved = dict(f)
    np.testing.assert_array_equal(positions,saved["probe_positions"])
    with np.load(args.pool,allow_pickle=False) as f:
        ids, labels, edges, base, snr = (f[k] for k in (
            "row_ids","band_indices","calibration_edges_hz","base_band_power","base_screening_snr"))
    with np.load(args.convergence,allow_pickle=False) as f:
        accepted_ids, accepted_power = (f[k] for k in ("recommended_guarded_row_ids","recommended_uncut_band_power"))
    fractions = np.asarray(cfg["source_power_fractions"])
    widths = np.asarray(cfg["guard_widths_hz"])
    if (not set(fractions).issubset(old["source_power_fractions"])
            or not set(widths).issubset(old["frequency_guards_hz"])):
        raise ValueError("Unregistered P2 population layer")
    rows = cat[ids].copy()
    rows[:,5] = 0
    cal_cfg = read(ROUTE/"tdcii-p2-controlled-calibration.json")
    cal_cfg.update(upper_envelope_weights=cal["physical_points"]["max_target_box_corner"]["weights"],
                   snr_cut=cal["screening_snr_limit_after_margin"])
    rank = runpy.run_path(str(HERE.with_name("verify-tdcii-p2-convergence.py")))["rank_levels"]
    source_level, powers, supports = rank(ids,labels,source_power(rows[:,0],rows[:,4]),snr,fractions,base,cal_cfg)
    detector = read(ROOT/handoff["detector_contract"])
    geometry = "equal_arm_td"
    from Triangle.Constants import C
    from Triangle.Orbit import Orbit
    from Triangle.TDIFly import TDIFlyGB
    window = read(ROOT/handoff["window_contract"])
    layout = tdcii_window(window,cfg["preset"],detector["static_fd"]["nominal_arm_length_m"],C)
    np.testing.assert_array_equal(times,(layout["raw_start_indices"][:,None]+np.arange(layout["raw_samples_per_segment"]))*layout["cadence_s"])
    lo,hi = window["presets"][cfg["preset"]]["band_hz"]
    f = rows[:,1]
    guard_level = np.sum((f[:,None]<lo-widths)|(f[:,None]>=hi+widths),axis=1)
    np.testing.assert_array_equal(ids[(source_level==0)&(guard_level==0)],accepted_ids)
    np.testing.assert_array_equal(powers[0],accepted_power)
    orbit_dir = SIMULATOR/"OrbitData"/inputs["configurations"][geometry]["orbit_subdirectory"]
    for root,mapping in ((orbit_dir,cal["orbit_sha256"]),(SIMULATOR,cal["triangle_source_sha256"])):
        for name,sha in mapping.items():
            if file_digest(root/name)!=sha:
                raise ValueError(f"Response input changed: {name}")
    orbit = Orbit(OrbitDir=str(orbit_dir),tstart=0,pn_order=detector["time_domain"][geometry]["pn_order"])
    xyz = xyz2_p_strings()
    engine = old["spectral_engine"]
    nfft,dt = layout["fft_samples"],layout["cadence_s"]
    crop = (layout["raw_samples_per_segment"]-nfft)//2
    generators = [TDIFlyGB(orbit,xyz,day[crop:crop+nfft],Nsparse=engine["envelope_samples"],
                           drop_points=pilot["waveform_drop_points"]) for day in times]
    harmonic = np.arange(-engine["half_period_harmonics"],engine["half_period_harmonics"]+1)
    bins = layout["rfft_bin_indices"][positions]
    hits = np.abs(np.rint(f*nfft*dt).astype(int)[:,None]-bins)
    active = np.flatnonzero((guard_level<len(widths))&(hits.min(axis=1)<=cfg["response_radius_control_bins"]))
    n = left_anchor.shape[-1]
    common = np.array([stationary_real(saved,t) for t in theta])
    gal_anchor = complex_to_real(left_anchor,pseudo_anchor)
    whiten = np.array([np.linalg.solve(np.linalg.cholesky((a+b+(a+b).T)/2),np.eye(2*n))
                       for a,b in zip(common,gal_anchor)])
    # For each radius, accumulate exact carrier guard, power rank and calibration band.
    shape = (2,len(widths),len(fractions),len(base))
    c = np.zeros(shape+(n,)); p = np.zeros(shape+(n,),dtype=complex)
    fourth = np.zeros_like(c)
    real_v = np.zeros(shape+(len(theta),2*n))
    real_v2 = np.zeros_like(real_v)
    for start_i in range(0,len(active),engine["batch_size"]):
        ix = active[start_i:start_i+engine["batch_size"]]
        first,second = source_probes(generators,rows[ix],layout,bins,harmonic)
        for k,radius in enumerate((engine["radius_bins"],cfg["response_radius_control_bins"])):
            keep = hits[ix,None,:,None]<=radius
            a,b = (np.where(keep, branch, 0).reshape(len(ix),n) for branch in (first,second))
            moment = np.abs(a)**2+np.abs(b)**2
            cross = 2*a*b
            group = (k,guard_level[ix],source_level[ix],labels[ix])
            np.add.at(c,group,moment)
            np.add.at(p,group,cross)
            np.add.at(fourth,group,moment**2+np.abs(cross)**2/2)
            ac,bs = a+b,1j*(a-b)
            def project(branch):
                packed = np.concatenate((branch.real, branch.imag), axis=1)
                return (packed @ whiten.swapaxes(-1, -2)).swapaxes(0, 1)

            v = (project(ac)**2+project(bs)**2)/2
            np.add.at(real_v,group,v)
            np.add.at(real_v2,group,v**2)
    target = target_band_power(edges,theta[:,2:6],saved["hubble_si"].item(),saved["reference_frequency_hz"].item())
    weights = target[:,None,:]/np.array(powers)
    def sum_layers(values):
        return values.cumsum(axis=1).cumsum(axis=2)
    def weighted(values, w):
        return np.einsum("xgsbj,psb->xgspj",sum_layers(values),w)
    c,p,fourth = weighted(c,weights),weighted(p,weights),weighted(fourth,weights**2)
    v = np.einsum("xgsbpj,psb->xgspj",sum_layers(real_v),weights)
    v2 = np.einsum("xgsbpj,psb->xgspj",sum_layers(real_v2),weights**2)
    idx = np.arange(n)
    common_c = common[:,idx,idx]+common[:,idx+n,idx+n]
    common_p = common[:,idx,idx]-common[:,idx+n,idx+n]+2j*common[:,idx,idx+n]
    common_real = np.einsum("pij,pjk,pik->pi",whiten,common,whiten)
    replay = {
        "left_diag":float(np.max(np.abs(c[0,0,0]-left_anchor.diagonal(axis1=-2,axis2=-1)))/np.max(np.abs(left_anchor))),
        "pseudo_diag_over_left":float(np.max(np.abs(p[0,0,0]-pseudo_anchor.diagonal(axis1=-2,axis2=-1)))/np.max(np.abs(left_anchor))),
        "p2_7_fourth_ratio":float(np.max(np.abs((1-fourth[0,0,0]/(c[0,0,0]**2+np.abs(p[0,0,0])**2))
            -np.array([ens["fourth_moment_diagnostics"][tag]["analytic_P_over_G_power_variance"] for tag in points])))),
    }
    if max(replay.values())>cfg["reference_replay_tolerance"]:
        raise ValueError(f"Existing P2.7 moments do not replay: {replay}")
    variances = {
        "foreground_complex_power":c**2+np.abs(p)**2,
        "total_complex_power":(c+common_c)**2+np.abs(p+common_p)**2,
        "total_whitened_real_power":2*(v+common_real)**2,
    }
    deficits = {name: numerator/variance for (name,variance),numerator in
                zip(variances.items(),(fourth,fourth,1.5*v2))}
    reference_variances = {name+"_gaussian_power_variance": values[0,0,0] for name,values in variances.items()}
    summary={}
    for name,m in deficits.items():
        if not np.isfinite(m).all() or np.any((m<0)|(m>1)):
            raise ValueError(f"Invalid normalized fourth deficit: {name}")
        comparisons = {
            "registered_vs_expanded_joint": (m[0,0,0], m[1,-1,-1]),
            "source_final_step": (m[1,-1,-2], m[1,-1,-1]),
            "guard_final_step": (m[1,-2,-1], m[1,-1,-1]),
            "radius_only_at_registered_population": (m[0,0,0], m[1,0,0]),
            "source_expansion_at_registered_guard": (m[0,0,0], m[0,0,-1]),
            "guard_expansion_at_registered_source_fraction": (m[0,0,0], m[0,-1,0]),
            "radius_expansion_at_widest_guard_full_source_fraction": (m[0,-1,-1], m[1,-1,-1]),
        }
        summary[name] = {}
        for label,(initial,reference) in comparisons.items():
            delta = initial-reference
            relative_scope = reference>=cfg["min_fourth_deficit_for_relative_gate"]
            maximum = float(np.max(np.abs(delta)))
            relative = (float(np.max(np.abs(delta[relative_scope]/reference[relative_scope])))
                        if relative_scope.any() else None)
            summary[name][label] = {"max_absolute_change":maximum,"max_relative_effect_change":relative,
                                   "pass":maximum<=cfg["max_fourth_deficit_absolute_change"] and (
                                       relative is None or relative<=cfg["max_fourth_deficit_relative_change"])}
    with args.archive.open("xb") as stream:
        np.savez_compressed(stream,theta=theta,points=points,positions=positions,whiten=whiten,
                            guard_widths=widths,source_fractions=fractions,**reference_variances,**deficits)
    report = {
        "status":"pass_higher_order_convergence" if all(x["pass"] for r in summary.values() for x in r.values())
                 else "higher_order_convergence_gate_failed",
        "configuration_sha256":file_digest(CONFIG),"inputs":checks,
        "registered_row_sha256":digest(accepted_ids,"<i8"),"code_sha256":file_digest(HERE),
        "p2_7_replay_errors":replay,"source_support_metadata":supports,
        "guarded_source_counts":[[int(np.sum((guard_level<=g)&(source_level<=s))) for s in range(len(fractions))]
                                 for g in range(len(widths))],
        "analytic_deficit_ranges_registered":{k:[float(m[0,0,0].min()),float(m[0,0,0].max())] for k,m in deficits.items()},
        "convergence":summary,"artifact_sha256":file_digest(args.archive),"wall_seconds":perf_counter()-start,
    }
    with args.output.open("x") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print(report["status"],flush=True)
    return report["status"] == "pass_higher_order_convergence"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("fixture","cache","pool","convergence","bright-map","archive","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.archive.parent.mkdir(parents=True,exist_ok=True)
    return 0 if run(args) else 1


if __name__=="__main__":
    raise SystemExit(main())
