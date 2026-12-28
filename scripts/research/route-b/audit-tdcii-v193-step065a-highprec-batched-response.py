#!/usr/bin/env python3
"""Isolate finite response, regression, and finite Hann arithmetic on frozen source rows."""

import argparse
from dataclasses import dataclass
from hashlib import file_digest
import json
from pathlib import Path
import runpy
import subprocess

import mpmath as mp
import numpy as np

from Triangle.Constants import C
from Triangle.TDIFly import TDIFlyGB
from sgwb_diffusion.physics.tdcii_convergence import windowed_branches
from sgwb_diffusion.physics.tdcii_cw_response import EqualArmCW
from sgwb_diffusion.physics.tdcii_detector import xyz2_p_strings
from sgwb_diffusion.physics.tdcii_gb import tdifly_parameters
from sgwb_diffusion.likelihoods.tdcii_null_basis import XYZ_BASIS


SCRIPTS = Path("scripts/research/route-b")
RESULT = Path("results/research/route-b/v193-step065a-rebuilt-equivalence")
INDEPENDENT = RESULT/"independent-coefficients.json"
PHASE = ("cosine", "sine")


@dataclass(frozen=True)
class Link:
    channel: int
    sign: float
    arm: np.ndarray
    polarization_arm: np.ndarray
    receiver_delay: np.ndarray
    sender_delay: np.ndarray
    receiver_position_s: np.ndarray
    sender_position_s: np.ndarray


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text())


def mcomplex(value):
    real, imag = complex(value).real, complex(value).imag
    return mp.mpc(mp.mpf(real),mp.mpf(imag))


def binary64_vector(arr):
    return [mp.mpf(float(x)) for x in arr]


def squared_norm(value):
    return mp.fsum(abs(x)**2 for x in value)


def differences(left,right):
    return [a-b for a,b in zip(left,right,strict=True)]


def dot(left,right):
    return mp.fsum(a*b for a,b in zip(left,right,strict=True))


def rel(left,right,reference=None):
    n=squared_norm(right if reference is None else reference)
    d=squared_norm(differences(left,right))
    require(n>0 or d==0, "Nonzero difference at structural zero scale")
    return float(mp.sqrt(d/n)) if n else 0.


def gaussian_sum(frequency,length):
    """Use a geometric ratio with arithmetic at the active MP precision."""
    n=mp.mpf(length)
    residue=frequency - mp.nint(frequency/n)*n
    if residue==0:
        return mp.mpc(n)
    if mp.isint(residue):
        return mp.mpc(0)
    step=2j*mp.pi*residue/n
    return mp.expm1(step*n)/mp.expm1(step)


def hann_sum(freq,length):
    shift=mp.mpf(length)/(length-1)
    return (2*gaussian_sum(freq,length)-gaussian_sum(freq+shift,length)
            -gaussian_sum(freq-shift,length))/4


def harmonic_operator(nodes,harmonics):
    """Reorthogonalized complex Gram-Schmidt for the fixed full-rank basis."""
    design=mp.matrix([[mp.exp(1j*mp.pi*h*j/nodes) for h in harmonics] for j in range(nodes)])
    q=mp.matrix(nodes,len(harmonics))
    upper=mp.matrix(len(harmonics))
    for j in range(len(harmonics)):
        current=design[:,j]
        for _ in range(2):
            for k in range(j):
                ortho=q[:,k]
                coeff=(ortho.H*current)[0]
                upper[k,j]+=coeff
                current-=coeff*ortho
        upper[j,j]=mp.sqrt(squared_norm(current))
        require(upper[j,j]>0,"Rank-deficient harmonic design")
        q[:,j]=current/upper[j,j]
    require(mp.norm(q.H*q-mp.eye(len(harmonics)))<mp.mpf(1000)*mp.eps,
            "Loss of orthogonality in MP harmonic fit")
    return design, q, upper


def harmonic_fit(values,operator):
    _,q,upper=operator
    fits=[]
    for channel in values:
        rhs=q.H*mp.matrix(channel)
        result=mp.matrix(len(rhs),1)
        for j in reversed(range(len(rhs))):
            residual=rhs[j]-mp.fsum(upper[j,k]*result[k] for k in range(j+1,len(rhs)))
            result[j]=residual/upper[j,j]
        fits.append(list(result))
    return fits


def packed_reference(fit,carrier,cadence,bins,harmonics,length):
    """Hann-window finite DFT with removal of the unwindowed signal mean."""
    source_bin=mp.mpf(float(carrier))*int(cadence)*length
    frequencies=[source_bin+mp.mpf(h)/2 for h in harmonics]
    packed=[[],[]]
    means=[gaussian_sum(freq,length)/length for freq in frequencies]
    for bin_idx in bins:
        window=hann_sum(-bin_idx,length)
        plus=[hann_sum(freq-bin_idx,length)-mean*window for freq,mean in zip(frequencies,means,strict=True)]
        minus=[hann_sum(-freq-bin_idx,length)-mp.conj(mean)*window
               for freq,mean in zip(frequencies,means,strict=True)]
        pos_xyz=[dot(plus,channel) for channel in fit]
        neg_xyz=[dot(minus,[mp.conj(x) for x in channel]) for channel in fit]
        for mode,vec in enumerate(([x+y for x,y in zip(pos_xyz,neg_xyz,strict=True)],
                                   [1j*(x-y) for x,y in zip(pos_xyz,neg_xyz,strict=True)])):
            native=[dot(row,vec) for row in XYZ_BASIS.tolist()]
            packed[mode].extend([mp.re(z) for z in native])
            packed[mode].extend([-mp.im(z) for z in native])
    return [*packed[0],*packed[1]]


def snapshot_a(provider,paths,nodes):
    """Use Triangle's original interpolated geometry, not its response arithmetic."""
    terms=[]
    s=float(C)
    for ch,links in enumerate(paths):
        for link,branches in links.items():
            partner=link if link in ("12","23","31") else link[::-1]
            for j,(sign,_) in enumerate(branches):
                recv=provider.delay_dict[ch][link][j,:nodes]
                terms.append(Link(
                    channel=ch,sign=sign,
                    arm=provider.arm_vector_dict[link][:nodes],
                    polarization_arm=provider.arm_vector_dict[partner][:nodes],
                    receiver_delay=recv,
                    sender_delay=recv+provider.delayed_dij_dict[ch][link][j,:nodes],
                    receiver_position_s=provider.delayed_recv_position_vector_dict[ch][link][j,:nodes]/s,
                    sender_position_s=provider.delayed_send_position_vector_dict[ch][link][j,:nodes]/s,
                ))
    return terms


def finite_arm(terms,times,start,source):
    """Scalar polarization, phase, and XYZ delay sums in MP on binary64 geometry."""
    amp,f,fdot,_,incl,phase,longitude,latitude,psi=binary64_vector(source)
    fddot=11*fdot**2/(3*f)
    wave=(-mp.cos(latitude)*mp.cos(longitude),-mp.cos(latitude)*mp.sin(longitude),-mp.sin(latitude))
    u=(mp.sin(longitude),-mp.cos(longitude),mp.mpf(0))
    v=(-mp.sin(latitude)*mp.cos(longitude),-mp.sin(latitude)*mp.sin(longitude),mp.cos(latitude))
    mu=mp.cos(incl)
    pplus=(1+mu**2)/2
    pcross=-1j*mu
    cp,sp=mp.cos(2*psi),mp.sin(2*psi)
    output=[[] for _ in range(3)]
    for sample,time in enumerate(binary64_vector(times)):
        phase_coefficients=(
            -mp.pi*(2*(f+fdot*time)+fddot*time**2),
            mp.pi*(fdot+fddot*time),
            -mp.pi*fddot/3,
        )

        def offset(delay):
            a,b,c=phase_coefficients
            return delay*(a+delay*(b+delay*c))

        channel_terms=[[] for _ in range(3)]
        for term in terms:
            polar=binary64_vector(term.polarization_arm[sample])
            un,vn=dot(u,polar),dot(v,polar)
            lp,lx=un**2-vn**2,2*un*vn
            antenna=pplus*(cp*lp+sp*lx)+pcross*(cp*lx-sp*lp)
            denominator=1-dot(wave,binary64_vector(term.arm[sample]))
            require(abs(denominator)>mp.mpf("1e-12"),"Antenna denominator out of frozen scope")
            receive=mp.mpf(float(term.receiver_delay[sample]))+dot(wave,binary64_vector(term.receiver_position_s[sample]))
            send=mp.mpf(float(term.sender_delay[sample]))+dot(wave,binary64_vector(term.sender_position_s[sample]))
            recv_phase=offset(receive)
            difference=mp.exp(1j*recv_phase)*mp.expm1(1j*(offset(send)-recv_phase))
            channel_terms[term.channel].append(mp.mpf(float(term.sign))*antenna*difference/denominator)
        vslow=2*mp.pi*f*mp.mpf(float(start))+mp.pi*(fdot*time**2+fddot*time**3/3)+phase
        common=amp*mp.exp(1j*vslow)/2
        for channel,out in enumerate(output):
            out.append(common*mp.fsum(channel_terms[channel]))
    return output


def snapshot_b(provider):
    return [Link(t.channel,t.sign,t.arm,t.polarization_arm,t.delay_to_receiver,t.delay_to_sender,
                 t.receiver_position,t.sender_position) for t in provider.terms]


def flat(values):
    return [x for row in values for x in row]


def as_mp(arr):
    return [[mcomplex(x) for x in row] for row in arr]


def run_reference(digits,data,source,bins,harmonics,nfft,cadence,start):
    with mp.workdps(digits):
        original,independent,sna,snb,out_a,out_b,dflt_a,dflt_b=data
        qr=harmonic_operator(out_a.shape[1],harmonics)
        p_a=as_mp(out_a)
        p_b=as_mp(out_b)
        geom_a=finite_arm(sna,independent.times,start,source)
        geom_b=finite_arm(snb,independent.times,start,source)

        def project(fit):
            return packed_reference(fit,source[1],cadence,bins,harmonics,nfft)

        def fit_project(values):
            return project(harmonic_fit(values,qr))

        targets={
            "mp_a_geometry":fit_project(geom_a),
            "mp_b_geometry":fit_project(geom_b),
            "mp_a_nodes":fit_project(p_a),
            "mp_b_nodes":fit_project(p_b),
            "mp_a_computed_fit":project(as_mp(dflt_a)),
            "mp_b_computed_fit":project(as_mp(dflt_b)),
        }
        return targets,{
            "A_nodes_vs_mp_A_geometry":rel(flat(p_a),flat(geom_a)),
            "B_nodes_vs_mp_B_geometry":rel(flat(p_b),flat(geom_b)),
            "MP_A_vs_B_geometry_nodes":rel(flat(geom_a),flat(geom_b)),
        }


def native_pack(parts,pack):
    return [mp.mpf(float(x)) for part in parts for x in pack(part)[0]]


def combine_effects(ref,native_a,native_b):
    """Exact telescoping across geometry, response, fit and projection arithmetic."""
    geometry=differences(ref["mp_a_geometry"],ref["mp_b_geometry"])
    a_resp=differences(ref["mp_a_nodes"],ref["mp_a_geometry"])
    b_resp=differences(ref["mp_b_nodes"],ref["mp_b_geometry"])
    a_fit=differences(ref["mp_a_computed_fit"],ref["mp_a_nodes"])
    b_fit=differences(ref["mp_b_computed_fit"],ref["mp_b_nodes"])
    a_proj=differences(native_a,ref["mp_a_computed_fit"])
    b_proj=differences(native_b,ref["mp_b_computed_fit"])
    delta=differences(native_a,native_b)
    terms={
        "response_geometry":geometry,
        "response_arithmetic":differences(a_resp,b_resp),
        "envelope_fit":differences(a_fit,b_fit),
        "finite_projection_and_packing":differences(a_proj,b_proj),
    }
    recovered=[mp.fsum(z) for z in zip(*terms.values(),strict=True)]
    zero=[mp.mpf(0)]*len(delta)
    scale=ref["mp_b_geometry"]
    return {
        "telescoping_component_relative_to_shared_output_scale":{
            key:rel(term,zero,reference=scale) for key,term in terms.items()},
        "native_A_vs_B_relative_to_shared_output_scale":rel(native_a,native_b,reference=scale),
        "recomposition_relative_to_shared_output_scale":rel(delta,recovered,reference=scale),
        "A_response_arithmetic_relative":rel(a_resp,zero,reference=scale),
        "B_response_arithmetic_relative":rel(b_resp,zero,reference=scale),
        "A_envelope_fit_relative":rel(a_fit,zero,reference=scale),
        "B_envelope_fit_relative":rel(b_fit,zero,reference=scale),
        "A_projection_and_packing_relative":rel(a_proj,zero,reference=scale),
        "B_projection_and_packing_relative":rel(b_proj,zero,reference=scale),
        "norm_sum_vs_reference_upper_for_observed_components":sum(
            rel(term,zero,reference=scale) for term in terms.values()),
        "rigorous_total_forward_error_bound_established":False,
    }


def known_answer():
    with mp.workdps(70):
        nodes=16
        harmonics=tuple(range(-3,4))
        design,q,upper=harmonic_operator(nodes,harmonics)
        beta=mp.matrix([mp.mpc(j,j*j+2)/7 for j in harmonics])
        expected=list(beta)
        fitted=harmonic_fit([list(design*beta)],(design,q,upper))[0]
        fit_error=rel(fitted,expected)
        bins=(0,8,9,14)
        nfft=31
        source_bin=mp.mpf(13)/2
        n=range(nfft)
        h=[(1-mp.cos(2*mp.pi*j/(nfft-1)))/2 for j in n]
        total=[]
        for k in bins:
            f=source_bin-k
            computed=hann_sum(f,nfft)
            value=mp.fsum(weight*mp.exp(2j*mp.pi*f*j/nfft) for j,weight in enumerate(h))
            total.append(abs(value-computed))
        sum_error=float(max(total))
        require(max(fit_error,sum_error)<1e-65,"High-precision known answer failed")
    return {"fit_relative_error":fit_error,"hann_max_absolute_error":sum_error,"nfft":nfft}


def setup():
    producer=runpy.run_path(str(SCRIPTS/"rebuild-tdcii-v193-step065a-path-b.py"))
    context,_,_,dim,all_bins,_,ids,_,_=runpy.run_path(str(producer["PARENT_CONTEXT"]))["layout_setup"]()
    _,_,layout,_,driver,orbit,_,rows,_,engine,pilot,_,_=context
    count=layout["raw_samples_per_segment"]
    nfft=layout["fft_samples"]
    cadence=layout["cadence_s"]
    crop=(count-nfft)//2
    node_count=engine["envelope_samples"]
    harmonics=tuple(range(-engine["half_period_harmonics"],engine["half_period_harmonics"]+1))
    nodes=np.arange(node_count)/node_count
    starts=driver.time_tcb_s[np.arange(2)*count+crop]
    paths=xyz2_p_strings()
    original=[TDIFlyGB(orbit,paths,driver.time_tcb_s[d*count+crop:d*count+crop+nfft],
                       Nsparse=node_count,drop_points=pilot["waveform_drop_points"]) for d in range(2)]
    independent=[EqualArmCW(orbit,paths,start+cadence*nfft*nodes,C) for start in starts]
    return producer,dim,all_bins,ids,rows,nfft,cadence,harmonics,nodes,starts,paths,original,independent


def protocol_ready(path):
    rule=read(path)
    relative=path.as_posix()
    freeze=subprocess.check_output(["git","log","-1","--format=%H","--",relative],text=True).strip()
    require(freeze and subprocess.check_output(["git","show",f"{freeze}:{relative}"])==path.read_bytes(),
            "High-precision protocol must be committed")
    require(rule["new_observation_draws"]==0 and not rule["held_out_physical_confirmation_opened"],
            "No new phase or observation draws")
    require(rule["precision"]["decimal_work_digits"]==[70,100],"Changed precision schedule")
    for name,signature in rule["pinned_files"].items():
        require(digest(Path(name))==signature,f"Frozen hash changed: {name}")
    return rule,freeze


def run(args):
    rule,freeze=protocol_ready(args.protocol)
    parent=read(INDEPENDENT)
    failed=[row for row in parent["rows"] if not row["raw_gate_passed"]]
    require(len(failed)==19 and all(x["band_index"]==0 for x in failed),
            "Failed batch panel changed")
    require(digest(INDEPENDENT)==rule["pinned_files"][INDEPENDENT.as_posix()],"Frozen comparison altered")
    expected=[{"file":x["file"],"source_id":x["worst_source_id"],"A_payload_sha256":x["left_sha256"],
               "B_payload_sha256":x["right_sha256"]} for x in failed]
    require(expected==rule["failing_band00_batches"],"Frozen row or payload identities changed")
    producer,dim,all_bins,ids,rows,nfft,cadence,harmonics,nodes,starts,paths,old,new=setup()
    sample_count=len(nodes)
    hin=np.asarray(harmonics)
    fit_a=np.linalg.pinv(np.exp(1j*np.pi*nodes[:,None]*hin)).T
    fit_b=producer["harmonic_operator"](sample_count,hin)
    snaps_a=[snapshot_a(x,paths,sample_count) for x in old]
    snaps_b=[snapshot_b(x) for x in new]
    output=[]
    for item in failed:
        file=item["file"]
        left,right=args.left/file,args.right/file
        require(digest(left)==item["left_sha256"] and digest(right)==item["right_sha256"],
                "Frozen A/B coefficients changed")
        with np.load(left,allow_pickle=False) as a, np.load(right,allow_pickle=False) as b:
            for field in ("columns","source_ids","source_rows"):
                np.testing.assert_array_equal(a[field],b[field])
            local=np.flatnonzero(a["source_ids"]==item["worst_source_id"])
            require(len(local)==1,"Frozen worst source missing")
            rid=int(local[0])
            roster=a["source_rows"]
            require(ids[roster[rid]]==item["worst_source_id"],"Selected source ID changed")
            group=rows[roster]
            source=group[rid]
            cols=a["columns"]
            bins=all_bins[(cols[cols<dim//2]//6)[::6]]
            stored=np.stack([[x[name][rid] for name in PHASE] for x in (a,b)])
        both=[]
        theta=tdifly_parameters(group)
        for day in range(2):
            original,independent,start=old[day],new[day],starts[day]
            spectrum=original(theta,domain="frequency")
            carrier_index=original.start_idx+sample_count//2
            phase=(carrier_index[:,None]*start/original.Tobs
                   +(carrier_index-group[:,1]*original.Tobs)[:,None]*nodes)
            va_full=np.fft.ifft(np.fft.ifftshift(spectrum,axes=-1),axis=-1)/original.sparse_dt
            va_full*=np.exp(2j*np.pi*phase)
            vb_full=independent.envelope(group).transpose(2,0,1)
            vb_full*=(0.5*np.exp(2j*np.pi*group[:,1]*start))[None,:,None]
            xa_full,xb_full=va_full@fit_a,vb_full@fit_b
            data=(original,independent,snaps_a[day],snaps_b[day],
                  va_full[:,rid,:],vb_full[:,rid,:],xa_full[:,rid,:],xb_full[:,rid,:])
            lo,_=run_reference(70,data,source,bins,harmonics,nfft,cadence,start)
            hi,node_metrics=run_reference(100,data,source,bins,harmonics,nfft,cadence,start)
            with mp.workdps(100):
                a_plus,a_minus=windowed_branches(xa_full,group[:,1],bins[None],hin,nfft,cadence)
                a_render=native_pack(((a_plus+a_minus)[rid:rid+1],(1j*(a_plus-a_minus))[rid:rid+1]),
                                     producer["pack"])
                z=producer["project_fitted_quadratures"](
                    xb_full,group[:,1]*(cadence*nfft),bins,hin,nfft)
                b_render=native_pack((x[rid:rid+1] for x in z),producer["pack"])
                basis_length=6*len(bins)
                aa,bben=[binary64_vector(np.ravel(x[:,day*basis_length:(day+1)*basis_length])) for x in stored]
                precision=max(rel(lo[k],hi[k]) for k in hi)
                rec={
                    "day":day+1,"start_tcb_s":float(start),"mp_70_vs_100_max_relative":precision,
                    "stored_A_replay_relative":rel(a_render,aa),
                    "stored_B_replay_relative":rel(b_render,bben),
                    "stored_A_vs_B_relative":rel(aa,bben),
                    **node_metrics,**combine_effects(hi,a_render,b_render),
                }
                both.append(rec)
        output.append({"file":file,"source_id":int(item["worst_source_id"]),
                       "carrier_hz":float(source[1]),"bins":bins.tolist(),"days":both})
        print(f"{len(output)}/19 {file} complete",flush=True)
    receipt={
        "schema":"tdcii-v193-step065a-highprec-response-attribution-v1",
        "protocol_sha256":digest(args.protocol),"protocol_freeze_commit":freeze,
        "runner_sha256":digest(Path(__file__)),"comparison_sha256":digest(INDEPENDENT),
        "node_geometry_scope":"Frozen interpolated binary64 orbit states. Scalar MP response arithmetic excludes an enclosure of interpolation and orbital upstream error.",
        "native_replay_scope":"Both native providers replay the original full batches with original array layouts and arithmetic; MP reference still uses the pre-registered single worst row.",
        "precision_decimal_digits":[70,100],"fixed_source_rows":len(output),"day_count_each":2,
        "known_answer":known_answer(),"rows":output,
        "original_sha256_gate_passed":False,
        "rigorous_total_forward_error_bound_established":False,
        "formal_52_started":False,"new_observation_draws":0,
    }
    with args.out.open("x") as target:
        json.dump(receipt,target,indent=2,allow_nan=False)
        target.write("\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--known-answer",action="store_true")
    parser.add_argument("--protocol",type=Path)
    parser.add_argument("--left",type=Path)
    parser.add_argument("--right",type=Path)
    parser.add_argument("--out",type=Path)
    arguments=parser.parse_args()
    if arguments.known_answer:
        print(json.dumps(known_answer()))
    else:
        for name in ("protocol","left","right","out"):
            require(getattr(arguments,name),f"Required option {name}")
        run(arguments)
