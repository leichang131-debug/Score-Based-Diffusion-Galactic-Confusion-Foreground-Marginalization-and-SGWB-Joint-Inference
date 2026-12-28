#!/usr/bin/env python3
"""Separate spatial, historical response, and projection effects on fixed source rows."""

import argparse
from dataclasses import replace
from hashlib import file_digest, sha256
import json
from pathlib import Path
import runpy
import subprocess

import mpmath as mp
import numpy as np
from scipy.linalg import lstsq

from Triangle.Constants import C
from sgwb_diffusion.physics.tdcii_convergence import windowed_branches
from sgwb_diffusion.physics.tdcii_gb import tdifly_parameters
from tdcii_precise_delay_nodes import as_binary64, cox_basis, node_values, spline_table


S=Path("scripts/research/route-b")
R=Path("results/research/route-b")
PLAN=Path("configs/research/route-b/v193-step065a/historical-common-bias.json")
ACTIONS=R/"v193-step0602/population-forward/streamed-actions.npz"
PRECISE=Path("data/processed/tdcii/v193-065a-precise-delay-reference/path-a")
ARCHIVE=R/"v193-step063/source-bank.json"
WEAK=R/"v193-step065a-precise-delay/weak-and-band-pair.json"
SHIFT=R/"v193-step065a-precise-delay/historical-common-shift.json"
REFERENCE=S/"audit-tdcii-v193-step065a-highprec-response.py"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def start():
    p=read(PLAN)
    require(p["schema"]=="tdcii-v193-step065a-historical-common-bias-v1"
            and p["new_observation_draws"]==0
            and not p["held_out_physical_confirmation_opened"]
            and not p["original_sha256_gate_passed"],"Incorrect analysis scope")
    require(p["validation"]["positive_scale_and_fallback"]["relative_gate"]==1e-10,
            "Threshold differs from original")
    for f,d in p["pinned_files"].items():
        require(digest(f)==d,"Changed pinned input: "+f)
    commit=subprocess.check_output(
        ["git","log","-1","--format=%H","--",PLAN.as_posix()],text=True).strip()
    require(subprocess.check_output(["git","show",f"{commit}:{PLAN}"])==PLAN.read_bytes(),
            "Protocol not committed")
    require(digest(PRECISE/"source-bank.json")==p["frozen_bank_manifests"]["a"],
            "Wrong persistent A bank")
    return p,commit


def exact_mpf(value):
    return value if isinstance(value,mp.mpf) else as_binary64(value)


def spatial_spline(interpolator):
    """Use the exact represented knots and vector coefficients of the fitted cubic."""
    table=interpolator._spline
    require(table.k==3 and table.c.ndim==2 and table.c.shape[1]==3,
            "Unexpected cubic vector table")
    t,c=table.t,table.c
    require(np.isfinite(t).all() and np.isfinite(c).all(),"Nonfinite spatial table")
    return (tuple(map(as_binary64,t)),
            [tuple(map(as_binary64,axis)) for axis in c.T],table.k)


def table_at(table, epoch):
    knots,vec,degree=table
    return [cox_basis((knots,coeff,degree),epoch) for coeff in vec]


def geometry_tracks(ref, originals, providers, paths, starts):
    labels=[(link,tuple(path)) for channel in paths for link, terms in channel.items()
            for _,path in terms]
    orbit=originals[0].orbit_object
    link_splines=spline_table(orbit)
    arms={name:spatial_spline(f) for name,f in orbit.ArmVectorfunctions().items()}
    positions={name:spatial_spline(f) for name,f in orbit.Positionfunctions().items()}
    variants=[]
    audits=[]
    for day,(tdifly,evaluator) in enumerate(zip(originals,providers,strict=True)):
        times=evaluator.times
        require(np.array_equal(tdifly.sparse_times[:len(times)],times),
                "Historical and precise node charts differ")
        frozen=ref["snapshot_a"](tdifly,paths,len(times))
        new_delays=node_values(link_splines,labels,times,100,"independent")[0]
        old_delays=np.array([np.column_stack([link.receiver_delay,link.sender_delay])
                             for link in frozen],dtype=object)
        old_delays=np.vectorize(as_binary64,otypes=[object])(old_delays)
        same_arm=[]
        original_epoch=[]
        precise_epoch=[]
        shift_rounding=mp.mpf(0)
        shift_retardation=mp.mpf(0)
        shift_arm=mp.mpf(0)
        scipy_same_knot_max=0.
        for j,((label,terms),link) in enumerate(zip(labels,frozen,strict=True)):
            partner=label if label in ("12","23","31") else label[::-1]
            arm=np.array([table_at(arms[label],as_binary64(t)) for t in times],dtype=object)
            polar=np.array([table_at(arms[partner],as_binary64(t)) for t in times],dtype=object)
            shift_arm=max(shift_arm, max(abs(x-as_binary64(y)) for x,y in zip(
                arm.flat,link.arm.flat,strict=True)))
            same_arm.append(replace(link,arm=arm,polarization_arm=polar))
            old_epochs=np.asarray(times) - link.receiver_delay
            new_epochs=[as_binary64(t)-new_delays[j,k,0] for k,t in enumerate(times)]
            locations=[]
            for epoch_list, label_start, old_loc in (
                (old_epochs,label[0],link.receiver_position_s),
                (old_epochs,label[1],link.sender_position_s),
                (new_epochs,label[0],link.receiver_position_s),
                (new_epochs,label[1],link.sender_position_s),
            ):
                loc=np.array([[x/as_binary64(C) for x in table_at(positions[label_start],exact_mpf(t))]
                              for t in epoch_list],dtype=object)
                locations.append(loc)
            for oi,pi,stored in ((0,2,link.receiver_position_s),(1,3,link.sender_position_s)):
                shift_rounding=max(shift_rounding,max(abs(x-as_binary64(y)) for x,y in zip(
                    locations[oi].flat,stored.flat,strict=True)))
                shift_retardation=max(shift_retardation,max(abs(x-y) for x,y in zip(
                    locations[oi].flat,locations[pi].flat,strict=True)))
            oldpos=replace(same_arm[-1],receiver_position_s=locations[0],sender_position_s=locations[1])
            newpos=replace(same_arm[-1],receiver_position_s=locations[2],sender_position_s=locations[3])
            original_epoch.append(oldpos)
            precise_epoch.append(newpos)
        variants.append((frozen,same_arm,original_epoch,precise_epoch,old_delays,new_delays))
        audits.append({"day":day+1,"epoch_tcb_s":float(starts[day]),"matching_epoch_node_count":len(times),
                       "registered_response_terms":len(labels),
                       "max_arm_re_evaluation_absolute":float(shift_arm),
                       "max_position_re_evaluation_at_original_epoch_light_seconds":float(shift_rounding),
                       "max_position_change_from_precise_reception_epoch_light_seconds":float(shift_retardation)})
    return variants,audits


def envelope(terms, times, start, source, delays):
    """Scalar high-precision finite-arm response on the chosen represented geometry."""
    amp,f,fdot,_,incl,phase,longitude,latitude,psi=map(as_binary64,source)
    fddot=11*fdot**2/(3*f)
    wave=(-mp.cos(latitude)*mp.cos(longitude),-mp.cos(latitude)*mp.sin(longitude),-mp.sin(latitude))
    u=(mp.sin(longitude),-mp.cos(longitude),mp.mpf(0))
    v=(-mp.sin(latitude)*mp.cos(longitude),-mp.sin(latitude)*mp.sin(longitude),mp.cos(latitude))
    mu=mp.cos(incl)
    plus,cross=(1+mu**2)/2,-1j*mu
    cp,sp=mp.cos(2*psi),mp.sin(2*psi)
    output=[[] for _ in range(3)]
    def dot(left,right):
        return mp.fsum(a*exact_mpf(b) for a,b in zip(left,right,strict=True))
    for j,t in enumerate(map(as_binary64,times)):
        a=-mp.pi*(2*(f+fdot*t)+fddot*t**2)
        b=mp.pi*(fdot+fddot*t)
        c=-mp.pi*fddot/3
        phase_at=lambda delay: delay*(a+delay*(b+delay*c))
        common=amp*mp.exp(1j*(2*mp.pi*f*as_binary64(start)+mp.pi*(fdot*t**2+fddot*t**3/3)+phase))/2
        sums=[[] for _ in range(3)]
        for i,term in enumerate(terms):
            un,vn=dot(u,term.polarization_arm[j]),dot(v,term.polarization_arm[j])
            pp,pc=un**2-vn**2,2*un*vn
            antenna=plus*(cp*pp+sp*pc)+cross*(cp*pc-sp*pp)
            denom=1-dot(wave,term.arm[j])
            require(abs(denom)>mp.mpf("1e-12"),"Response left frozen denominator domain")
            recv=delays[i,j,0]+dot(wave,term.receiver_position_s[j])
            send=delays[i,j,1]+dot(wave,term.sender_position_s[j])
            rcv_phase=phase_at(recv)
            phase_delta=(send-recv)*(a+b*(send+recv)+c*(send**2+send*recv+recv**2))
            term_value=mp.exp(1j*rcv_phase)*mp.expm1(1j*phase_delta)
            sums[term.channel].append(term.sign*antenna*term_value/denom)
        for values,value in zip(output,sums,strict=True):
            values.append(common*mp.fsum(value))
    return output


def source_panel(frame, cases, missing, roster):
    selection={}
    choices={b:set(c) for b,c in cases.items()}
    header=read(ARCHIVE)["coefficient_files"]
    for record,early in zip(frame["coefficient_files"],header,strict=True):
        band=record["band_index"]
        if band not in choices:
            continue
        path=record["file"]
        require(path==early["file"] and digest(PRECISE/path)==record["sha256"],
                "Coefficient hash or order mismatch")
        group="rebuilt" if path in missing else "retained"
        require(group!="retained" or early["sha256"]==record["sha256"],
                "Historical retained bytes changed")
        with np.load(PRECISE/path,allow_pickle=False) as parsed:
            columns=parsed["columns"]
            local={int(x):i for i,x in enumerate(columns) if int(x) in choices[band]}
            if not local:
                continue
            ids,rows=parsed["source_ids"],parsed["source_rows"]
            require(np.array_equal(ids,roster[rows]),"Source identity changed")
            a,b=parsed["cosine"],parsed["sine"]
            for coordinate,index in local.items():
                power=.5*(a[:,index]**2+b[:,index]**2)
                picked=int(np.argmax(power))
                key=(band,coordinate,group)
                if key not in selection or power[picked]>selection[key]["coordinate_power"]:
                    selection[key]={"band":band,"case_coordinate":coordinate,"stratum":group,
                                    "file":path,"source_id":int(ids[picked]),"row":int(rows[picked]),
                                    "batch_index":picked,"coordinate_power":float(power[picked])}
    require(len(selection)==2*sum(map(len,cases.values())),"Incomplete spatial source strata")
    return [selection[k] for k in sorted(selection)]


def replay_historical(group, row_idx, generator, start, nodes, harmonics):
    full=generator(tdifly_parameters(group),domain="frequency")[:,[row_idx],:]
    carrier=group[row_idx,1]
    center=generator.start_idx[row_idx]+len(nodes)//2
    phase=(center*start/generator.Tobs+(center-carrier*generator.Tobs)*nodes)
    wave=np.fft.ifft(np.fft.ifftshift(full,axes=-1),axis=-1)/generator.sparse_dt
    wave*=np.exp(2j*np.pi*phase)
    design=np.exp(1j*np.pi*nodes[:,None]*np.asarray(harmonics))
    return wave[:,0,:],(wave@np.linalg.pinv(design).T)[:,0,:]


def as_complex_matrix(value):
    return [[mp.mpc(as_binary64(z.real),as_binary64(z.imag)) for z in row] for row in value]


def to_historical_chart(fit, frequency, bins, harmonics, nfft, cadence):
    legacy=runpy.run_path(str(S/"rebuild-tdcii-v193-step065a-path-b.py"))
    pos,neg=windowed_branches(np.asarray(fit,dtype=np.complex128)[:,None,:],
                              np.array([frequency]), bins[None], harmonics,nfft,cadence)
    return np.concatenate([legacy["pack"](pos+neg)[0],legacy["pack"](1j*(pos-neg))[0]])


def summarize_delta(values, old, index, archive):
    labels=[(a,b) for a,b in zip(old,old[1:],strict=False)]
    result={}
    coefficients=values[old[-4]]
    dim=len(coefficients)//2
    def state(x):
        a,b=x[index],x[index+dim]
        return (a*a+b*b)/2
    for left,right in labels:
        delta=np.asarray(values[right])-values[left]
        h=values[left]
        result[left+"__to__"+right]={
            "joint_projected_delta_relative_to_precise":float(np.linalg.norm(delta)/np.linalg.norm(coefficients)),
            "weak_power_delta_relative_to_total_archive":float((state(values[right])-state(h))/archive)}
    result["legacy__to__precise_delay"]={
        "joint_projected_delta_relative_to_precise":float(np.linalg.norm(values["precise_delay"]-values["legacy"])/np.linalg.norm(values["precise_delay"])),
        "weak_power_delta_relative_to_total_archive":float((state(values["precise_delay"])-state(values["legacy"]))/archive)}
    return result


def run(out):
    plan,freeze=start()
    choices=read(SHIFT)["weak_summary"]
    weak=read(WEAK)["weak_coordinates"]
    cases={}
    day_width=plan["real_dimension"]//plan["days"]
    for row in choices:
        b=row["band"]
        if b not in (0,1):
            continue
        i=row["max_common_difference"]["coordinate"]
        opposite=(i+day_width)%plan["real_dimension"]
        existing={item["packed_coordinate"] for item in weak[b]["rows"]}
        cases[b]=[k for k in (i,opposite) if k in existing]
    require(cases=={0:[2378,8],1:[71,2441]},"Changed primary and other-day registration")
    ref=runpy.run_path(str(REFERENCE))
    _, _, full_bins, ids, rows, nfft,cadence,harmonics,nodes,starts,paths,ancient,modern=ref["setup"]()
    precise=read(PRECISE/"source-bank.json")
    panel=source_panel(precise,cases,set(plan["frozen_replacement_files"]),ids)
    with np.load(ACTIONS,allow_pickle=False) as ref_npz:
        archive=ref_npz["diagonal_by_band"].copy()

    stages=("legacy","mp_fit_legacy_projection","mp_fit_mp_projection","mp_response_old_geometry",
            "precise_delay","mp_arm","mp_original_epoch_positions","mp_precise_epoch_positions")
    records=[]
    with mp.workdps(100):
        variants,geometry=geometry_tracks(ref,ancient,modern,paths,starts)
        basis=ref["harmonic_operator"](len(nodes),harmonics)
        for case in panel:
            index=case["case_coordinate"]
            day=index//day_width
            with np.load(PRECISE/case["file"],allow_pickle=False) as asset:
                row=case["batch_index"]
                require(asset["source_ids"][row]==case["source_id"],"Selected row changed")
                coordinates=asset["columns"]
                local=coordinates[coordinates//day_width==day]
                k=int(np.flatnonzero(local==index)[0])
                bins=full_bins[((local%day_width)//6)[::6]]
                group=rows[asset["source_rows"]]
                source=group[row]
                packed_bank=np.concatenate([asset[name][row,coordinates//day_width==day]
                                            for name in ("cosine","sine")])
            f=source[1]
            fits=variants[day]
            old_nodes,old_fit=replay_historical(group,row,ancient[day],starts[day],nodes,harmonics)
            high_fit=ref["harmonic_fit"](as_complex_matrix(old_nodes),basis)
            project=lambda fit:np.array([float(v) for v in ref["packed_reference"](fit,f,cadence,bins,harmonics,nfft)])
            render=lambda track,delays:project(ref["harmonic_fit"](
                envelope(track,modern[day].times,starts[day],source,delays),basis))
            values={"legacy":to_historical_chart(old_fit,f,bins,harmonics,nfft,cadence),
                    "mp_fit_legacy_projection":to_historical_chart(high_fit,f,bins,harmonics,nfft,cadence),
                    "mp_fit_mp_projection":project(high_fit),
                    "mp_response_old_geometry":render(fits[0],fits[4]),
                    "precise_delay":render(fits[0],fits[5]),
                    "mp_arm":render(fits[1],fits[5]),
                    "mp_original_epoch_positions":render(fits[2],fits[5]),
                    "mp_precise_epoch_positions":render(fits[3],fits[5])}
            true_reference=render(fits[0],fits[5])
            discrepancy=float(np.linalg.norm(true_reference-packed_bank)/np.linalg.norm(true_reference))
            # Retained original payloads predate the modern implementation.
            require(case["stratum"]!="rebuilt" or discrepancy<=1e-14,
                    "Modern MP stages did not reproduce precise A")
            records.append({**case,"day":day+1,"fft_bin":int(full_bins[(index%day_width)//6]),
                            "source_frequency_hz":float(f),"candidate_bytes_sha256":digest(PRECISE/case["file"]),
                            "precise_delay_vs_stored_source_relative":discrepancy,
                            "archive_total_weak_variance":float(archive[case["band"],index]),
                            "stage_deltas":summarize_delta(values,stages,k,archive[case["band"],index])})
            print("spatial",case["source_id"],case["case_coordinate"],case["stratum"],flush=True)
    maxima={label:{key:max(abs(item["stage_deltas"][label][key]) for item in records)
                         for key in next(iter(records[0]["stage_deltas"].values()))}
                    for label in records[0]["stage_deltas"]}
    report={"schema":"tdcii-v193-step065a-historical-spatial-attribution-v1",
            "protocol_sha256":digest(PLAN),"freeze_commit":freeze,"runner_sha256":digest(__file__),
            "spatial_chart":"Independent Cox recurrence on frozen cubic binary64 coefficients. Original and new retarded reception epochs, shared original additive optical model. Samples and geometry never feed acceptance data.",
            "arithmetic_digits":100,"geometry_by_day":geometry,"targets":cases,"panel_size":len(panel),
            "panel_selection":"Largest represented phase variance at each target, separately inside retained and replacement source strata.",
            "historical_source_values_inferred_for_missing_bytes":False,
            "absolute_physical_spatial_error_certified":False,"maxima_across_registered_panel":maxima,
            "source_cases":records,"original_sha256_gate_passed":False,"new_observation_draws":0,
            "held_out_physical_confirmation_opened":False,"sealed_streams":plan["sealed_streams"],
            "legacy_sampling":plan["legacy_sampling"]}
    with out.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    run(parser.parse_args().out)
