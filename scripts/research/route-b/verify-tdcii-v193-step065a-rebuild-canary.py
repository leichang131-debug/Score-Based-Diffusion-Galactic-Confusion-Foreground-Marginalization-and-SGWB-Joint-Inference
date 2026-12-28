#!/usr/bin/env python3
"""Replay registered fourth-order canaries on rebuilt inputs with fail-closed custody."""

from argparse import ArgumentParser
from hashlib import file_digest
import json
import math
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular

from tdcii_v193_step062_gaussian import DenseGaussian
from tdcii_v193_step065_direct import direct_tensor
from tdcii_v193_step065_physical import array_sha, rng
from tdcii_v193_step065_reference import NativeReference, symmetric


SCRIPTS = Path("scripts/research/route-b")
ROOT = Path("results/research/route-b")
ORIGINAL = ROOT/"v193-step065a"
ARCHIVED_BANK = ROOT/"v193-step063/source-bank.json"
FRAMES = ROOT/"v193-step064/frames.npz"
SPECTRAL = ROOT/"v193-step0603/spectral-tables.npz"
KERNEL = ROOT/"p66-tdcii-lc57/kernel/kernel.npz"
LEGACY_PROTOCOL = Path("configs/research/route-b/v193-step065a/protocol.json")
REGISTERED_NUMERICS = LEGACY_PROTOCOL.with_name("numerical-repair.json")
FROZEN = LEGACY_PROTOCOL.with_name("rebuilt-equivalence.json")
FULL_WINDOW = "f395-0"


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def load(path):
    with np.load(path,allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def relative(left, right):
    denominator = float(np.linalg.norm(np.ravel(right)))
    numerator = float(np.linalg.norm(np.ravel(left-right)))
    require(np.isfinite(numerator) and np.isfinite(denominator),"Nonfinite reference comparison")
    if denominator==0.:
        return 0. if numerator==0. else None
    return numerator/denominator


def files_match_pins(protocol, pins):
    for path, expected in pins.items():
        require(digest(Path(path))==expected,f"{protocol}: pinned artifact changed: {path}")


def inputs(protocol, source):
    source_manifest = source/"source-bank.json"
    archived = read(ARCHIVED_BANK)
    records = read(source_manifest)
    scope=protocol["freeze_inputs"]
    for key in ("matrix_dimension","frequency_bins","source_count","source_ids_sha256",
                "phase_epoch_tcb_s","source_ids_file"):
        require(records[key]==archived[key],f"Source bank changed identity field {key}")
    require(len(records["coefficient_files"])==scope["batch_total"]
            and len(records["moments"])==scope["bands"],"Incomplete source bank")
    for family in ("moments","coefficient_files"):
        for row,expected in zip(records[family],archived[family],strict=True):
            require({k:v for k,v in row.items() if k!="sha256"}
                    =={k:v for k,v in expected.items() if k!="sha256"},f"Changed {family} row")
            path=source/row["file"]
            require(digest(path)==row["sha256"],f"Source artifact changed: {path}")
    first=records["source_ids_file"]
    require(digest(source/first["file"])==first["sha256"],"Source-ID checksum changed")
    roster=np.load(source/first["file"],allow_pickle=False)
    require(len(roster)==scope["original_source_total"] and len(np.unique(roster))==len(roster),
            "Malformed source roster")
    inventory=read(ROOT/"v193-step065a-numerical-repair/source-recovery/recovery-inventory.json")
    missing=set(inventory["missing_files"])
    kept = {family:sum(row["sha256"]==old["sha256"] for row,old in zip(
        records[family],archived[family],strict=True) if row["file"] not in missing)
            for family in ("coefficient_files","moments")}
    return records,roster,kept


def history(ordinal):
    expected=dict()
    for line in (ORIGINAL/"SHA256SUMS").read_text().splitlines():
        value,path=line.split(maxsplit=1)
        expected[path]=value
    base = f"development-a/center-{ordinal:03d}"
    for suffix in ("json","npz"):
        relative_name=f"{base}.{suffix}"
        require(digest(ORIGINAL/relative_name)==expected[relative_name],"Historical canary artifact changed")
    old=read(ORIGINAL/(base+".json"))
    old_case=read(ORIGINAL/"development-a-registry.json")["centers"][ordinal]
    require(old_case==old["center"] and old["custody"]["stream"]=="development_a",
            "Historical canary is outside registered development A")
    with np.load(ORIGINAL/(base+".npz"),allow_pickle=False) as data:
        original_raw=data["raw_GP"]
        original_values=data[FULL_WINDOW+"__dense_logpdf"]
    require(array_sha(original_raw.transpose(0,2,1))==old["raw_GP_sha256"],"Observed sample values changed")
    return old,original_raw,original_values


def coordinate_delta(left,right,tolerance,chunk=128):
    dim = len(right)
    maxima=np.zeros(2)
    zero_counts=np.zeros(2,dtype=int)
    nonzero_where_ref_zero=np.zeros(2,dtype=int)
    seen=np.zeros(2,dtype=np.int64)
    sqrt_sum_diff=np.zeros(2)
    sqrt_sum_ref=np.zeros(2)
    argmax=[None,None]
    blocks=[]
    for first in range(0,dim,chunk):
        end=min(first+chunk,dim)
        idx=np.arange(first,end)
        rows,cols=np.where(idx[:,None]<np.arange(dim))
        masks=((idx,idx),(rows+first,cols))
        block_report={"first_row":first,"last_row_inclusive":end-1}
        for k,(ri,ci) in enumerate(masks):
            value=left[ri,ci]
            ref=right[ri,ci]
            delta=np.abs(value-ref)
            require(np.all(np.isfinite(value)) and np.all(np.isfinite(ref)) and np.all(ref>=0),
                    "Coordinate sheet has a nonfinite or negative reference")
            seen[k]+=len(ri)
            zero=ref==0.
            zero_counts[k]+=int(np.sum(zero))
            lost=int(np.sum(zero & (delta!=0.)))
            nonzero_where_ref_zero[k]+=lost
            errors=np.divide(delta,ref,out=np.zeros_like(delta),where=~zero)
            sqrt_sum_diff[k]=math.hypot(sqrt_sum_diff[k],float(np.linalg.norm(delta)))
            sqrt_sum_ref[k]=math.hypot(sqrt_sum_ref[k],float(np.linalg.norm(ref)))
            max_error=float(errors.max(initial=0.))
            block_report["diagonal" if k==0 else "strict_mixed"]={
                "entries":len(ri),"max_nonzero_reference_relative":max_error,
                "zero_reference_nonzero_difference":lost,
            }
            if max_error>maxima[k]:
                maxima[k]=max_error
                worst=int(np.argmax(errors))
                argmax[k]=[int(ri[worst]),int(ci[worst])]
        blocks.append(block_report)
    result={}
    for k,name in enumerate(("diagonal","strict_mixed")):
        result[name]={
            "entries":int(seen[k]),
            "maximum_relative_with_nonzero_reference":float(maxima[k]),
            "reference_zero_entries":int(zero_counts[k]),
            "reference_zero_changed_entries":int(nonzero_where_ref_zero[k]),
            "relative_frobenius":float(sqrt_sum_diff[k]/sqrt_sum_ref[k]) if sqrt_sum_ref[k] else None,
            "worst_coordinate":argmax[k],
            "point_gate_passed":bool(maxima[k]<=tolerance and nonzero_where_ref_zero[k]==0),
        }
    return result,blocks


def independent_k4(factor,axes,probes):
    pull = factor.whiten_adjoint(np.vstack((probes,axes)).T)
    phases = np.pi/11 + np.arange(8)*np.pi/4
    fourth = np.zeros(pull.shape[1])
    sixth = np.zeros_like(fourth)

    def add(col,a,b):
        c,s = a@pull[col], b@pull[col]
        moment2,moment4,moment6 = (np.zeros_like(c) for _ in range(3))
        for phase in phases:
            w=(np.cos(phase)*c+np.sin(phase)*s)**2
            moment2+=w
            moment4+=np.square(w)
            moment6+=w**3
        m2,m4,m6 = moment2/8.,moment4/8.,moment6/8.
        fourth[:] += np.sum(m4-3.*m2**2,axis=0)
        sixth[:] += np.sum(m6-15.*m4*m2+30.*m2**3,axis=0)

    return fourth,sixth,add


def add_metric(report,name,left,right,tolerance):
    error=relative(np.asarray(left,dtype=float),np.asarray(right,dtype=float))
    report[name]={"relative":error,"passed": error is not None and error<=tolerance}


def exact_interval(q,c,reference_q,reference_c,relative_budget):
    scale=q+2.*abs(c)
    delta=q-2.*c
    # This envelope includes the computed A/B discrepancy and a registered
    # budget allowance. The allowance is not an independently certified bound.
    guard=abs(q-reference_q)+2.*abs(c-reference_c)+relative_budget*scale
    lo=float(np.nextafter(delta-guard,-np.inf))
    hi=float(np.nextafter(delta+guard,np.inf))
    status="negative" if hi<0. else "positive" if lo>0. else "unresolved"
    return (lo,hi),status




def model_endpoints(primary,primary_sheet,reference_sheet,old,projected_reference,
                    axis_reference,probes,axes,masses,names,budget):
    result={}
    full_gram=(axes@axes.T)**4
    model_projection=(axes@probes.T)**4
    for k,name in enumerate(names):
        result[name]={}
        historical=old["candidates"][name]
        candidate=primary["candidates"][name]
        model_mass=masses[k]
        independent={
            "full":(float(model_mass@full_gram@model_mass),float(model_mass@(-axis_reference))),
            "direction":(float(np.linalg.norm(model_mass@model_projection)**2),
                         float((model_mass@model_projection)@(-projected_reference))),
        }
        for family in ("diagonal","mixed"):
            row=reference_sheet["candidate"][name][family]
            independent[family]=(row["model_norm_squared"],row["physical_contraction"])
        for family,(q_ref,c_ref) in independent.items():
            row=candidate[family]
            q=row["model_norm_squared"]
            if family in ("diagonal","mixed"):
                sheet=primary_sheet["candidate"][name][family]
                c=sheet["physical_contraction"]
            else:
                c=row["physical_contraction"][0]
            interval,sign=exact_interval(q,c,q_ref,c_ref,budget)
            old_low,old_high=historical[family]["raw_squared_error_delta"]
            om=historical[family]["physical_contraction"]
            old_nominal=np.array((historical[family]["model_norm_squared"],om[0]))
            old_guard=budget*(old_nominal[0]+2.*max(abs(x) for x in om))
            old_padded=(old_low-old_guard,old_high+old_guard)
            is_exact_historical=bool(om[0]==om[1])
            ref_metrics={}
            add_metric(ref_metrics,"A_vs_B_q",q,q_ref,budget)
            add_metric(ref_metrics,"A_vs_B_c",c,c_ref,budget)
            if family in ("diagonal","mixed"):
                add_metric(ref_metrics,"A_direct_vs_A_coordinate_sheet_c",
                           row["physical_contraction"][0],c,budget)
            add_metric(ref_metrics,"A_q_vs_historical",q,old_nominal[0],budget)
            if is_exact_historical:
                add_metric(ref_metrics,"A_c_vs_historical",c,old_nominal[1],budget)
                add_metric(ref_metrics,"B_c_vs_historical",c_ref,old_nominal[1],budget)
            old_sign="positive" if old_padded[0]>0 else "negative" if old_padded[1]<0 else "unresolved"
            aligned=not (old_padded[0]>interval[1] or old_padded[1]<interval[0])
            gate=aligned and (old_sign=="unresolved" or old_sign==sign) and all(
                x["passed"] for x in ref_metrics.values())
            retained=bool(family=="mixed" and candidate["mixed_mode"]=="exact_fallback")
            result[name][family]={"q":q,"c":c,"independent_q":q_ref,"independent_c":c_ref,
                                  "point_metrics":ref_metrics,"guarded_diagnostic_interval":interval,
                                  "diagnostic_sign":sign,"historical_interval":(old_low,old_high),
                                  "old_sign_with_registered_guard":old_sign,
                                  "old_interval_compatible":aligned,
                                  "all_sources_exact":True,"exact_fallback_from_retained_mixed":retained,
                                  "point_gate_passed":gate}
    return result


def assemble(a_root,a_records,b_root,b_records,theta,cfg):
    kernel,table=load(KERNEL),load(SPECTRAL)
    weights_mod=runpy.run_path(str(SCRIPTS/"measure-tdcii-v193-step063-information.py"))
    stationary=runpy.run_path(str(SCRIPTS/"verify-tdcii-v193-step0603-reference.py"))["dense_band_periodic"]
    h0=table["hubble_si"].item()
    power=weights_mod["target_band_power"](kernel["band_edges_hz"],theta[2:6],h0,
                    float(kernel["reference_frequency_hz"]),int(kernel["quadrature_order"]))
    weights=power[kernel["populated_band_indices"]]/kernel["uncut_catalogue_power"]
    spectra=sum(weights_mod["stationary_component_psds"](table,theta,h0).values())
    layout=cfg["layout"]
    pieces=stationary(spectra.conj()/(2*layout["cadence_s"]),layout["raw_samples_per_day"],
                      layout["fft_samples"],np.asarray(a_records["frequency_bins"]))
    a_cov=pieces.copy()
    b_cov=pieces.copy()
    delta=np.zeros_like(pieces)
    same=a_root.resolve()==b_root.resolve()
    for a,b in zip(a_records["moments"],b_records["moments"],strict=True):
        k=a["band_index"]
        p=np.load(a_root/a["file"],mmap_mode="r")
        t=p if same else np.load(b_root/b["file"],mmap_mode="r")
        a_cov+=weights[k]*p
        b_cov+=weights[k]*t
        delta+=weights[k]*(p-t)
    return symmetric(a_cov),symmetric(b_cov),symmetric(delta),weights


def gaussian_anchors(primary,reference,raw,old_values,old_window,delta_raw,tolerance,nat_budget):
    # White covariance perturbation is expressed in the B coordinates.
    projected=reference.whiten(delta_raw)
    perturbation=reference.whiten(projected.T).T
    a_score=primary.logpdf(raw,raw_xyz_measure=True)
    b_score=reference.logpdf(raw,raw_xyz_measure=True)
    abs_a=float(np.max(np.abs(old_values-a_score)))
    abs_b=float(np.max(np.abs(old_values-b_score)))
    abs_ab=float(np.max(np.abs(a_score-b_score)))
    return {
        "A_dense_logdet":primary.logdet,
        "B_dense_logdet":reference.logdet,
        "archive_dense_logdet":old_window["dense_logdet"],
        "A_min_equilibrated_cholesky_diagonal":float(primary.lower.diagonal().min()),
        "B_min_equilibrated_cholesky_diagonal":float(reference.lower.diagonal().min()),
        "archive_min_equilibrated_cholesky_diagonal":old_window["min_dense_equilibrated_chol_diagonal"],
        "max_A_vs_archive_logpdf_error_nat":abs_a,"max_B_vs_archive_logpdf_error_nat":abs_b,
        "max_A_vs_B_logpdf_error_nat":abs_ab,
        "fixed_GP_rows":len(raw.T),
        "historical_logpdf_nat_gate":nat_budget,
        "fixed_likelihood_gate_passed":all(v<=nat_budget for v in (abs_a,abs_b,abs_ab)),
        "whitened_covariance_difference_Frobenius":float(np.linalg.norm(perturbation)),
        "whitened_covariance_difference_max_absolute":float(np.max(np.abs(perturbation))),
        "diagnostic_whitened_covariance_point_gate_passed":bool(np.linalg.norm(perturbation)<=tolerance),
        "covariance_note":"Plane differences are formed before the common stationary term is added. This is an observed difference, not a roundoff or forward enclosure.",
    }


def run(protocol,protocol_path,a_root,b_root,ordinal):
    start=perf_counter()
    schema="tdcii-v193-step065a-rebuilt-equivalence-v1"
    require(protocol["schema"]==schema and protocol["new_observation_draws"]==0
            and not protocol["held_out_physical_confirmation_opened"],"Unsafe or unrecognized protocol")
    require(f"a-{ordinal:03}" in protocol["canaries"],"Center was not pre-frozen")
    total=protocol["acceptance"]["total_relative"]
    forward_budget=protocol["acceptance"]["additive_forward_budget"]
    require(total==1e-10 and math.isclose(sum(forward_budget.values()),total,rel_tol=1e-15),
            "Forward budget changed")
    registered=read(REGISTERED_NUMERICS)
    files_match_pins(REGISTERED_NUMERICS,registered["pinned_sha256"])
    files_match_pins(protocol_path,protocol["pinned_files"])
    a_records,roster,a_kept=inputs(protocol,a_root)
    b_records,second_roster,b_kept=inputs(protocol,b_root)
    require(np.array_equal(roster,second_roster),"Original source IDs differ")
    row,raw,values=history(ordinal)
    require(row["custody"]["legacy_sampling"]==protocol["legacy_sampling"],"Frozen pause state changed")
    cfg=read(LEGACY_PROTOCOL)
    theta=np.asarray(row["center"]["theta"])
    a_cov,b_cov,delta_raw,weights=assemble(a_root,a_records,b_root,b_records,theta,cfg)
    a_factor=DenseGaussian.factor(a_cov)
    b_base=DenseGaussian.factor(b_cov)
    a_ref=NativeReference(a_cov,a_factor,coordinates=True)
    b_ref=NativeReference(b_cov,b_base,coordinates=True,action_factor="independent")
    b_factor=DenseGaussian(b_ref.lower,b_ref.scale)
    state=load(FRAMES)[FULL_WINDOW+"__axis"]
    axes=state.reshape(-1,state.shape[-1])
    names=[arm+"-"+str(seed) for arm in cfg["method_arms"] for seed in cfg["seeds"]]
    weights_mod=runpy.run_path(str(SCRIPTS/"verify-tdcii-v193-step065-stress-tensor.py"))
    masses=np.asarray([weights_mod["checkpoint_weights"](
        ROOT/"v193-step064"/f"model-{FULL_WINDOW}-{name}.npz",theta,state.shape[0]) for name in names])
    scoped=cfg["physical_runner"]
    replay_rng=rng(scoped["tail_projection_root"],scoped["root_roles"]["diagnostic_projection"])
    common_probes=replay_rng.standard_normal((24,len(a_factor.scale)))
    probes=common_probes[:,np.arange(len(a_factor.scale))]
    probes=probes/np.linalg.norm(probes,axis=1,keepdims=True)
    require(array_sha(probes)==row["custody"]["source_and_model_custody"]["independent_probe_sha256"][FULL_WINDOW],
            "Frozen diagnostic directions changed")
    window=row["windows"][FULL_WINDOW]
    nat_budget=read(Path("configs/research/route-b/v193-step063/protocol.json"))["acceptance"]["same_matrix_density_abs_nat_max"]
    gauss=gaussian_anchors(a_factor,b_factor,raw.reshape(-1,len(a_cov)).T,values.ravel(),
                          window,delta_raw,total,nat_budget)
    del delta_raw,a_cov,b_cov
    observed=np.zeros(len(roster),dtype=bool)
    fourth,sixth,add_reference_directions=independent_k4(b_factor,axes,probes)

    def batches():
        for a,b in zip(a_records["coefficient_files"],b_records["coefficient_files"],strict=True):
            with (
                np.load(a_root/a["file"],allow_pickle=False) as x,
                np.load(b_root/b["file"],allow_pickle=False) as y,
            ):
                cols=x["columns"]
                rows=x["source_rows"]
                require(len(rows)==a["count"] and len(rows)==len(np.unique(rows))
                        and np.all(rows>=0) and np.all(rows<len(roster)) and not observed[rows].any()
                        and np.array_equal(roster[rows],x["source_ids"])
                        and all(np.array_equal(x[k],y[k]) for k in ("columns","source_rows","source_ids")),
                        "Source IDs, rows or active coordinates differ")
                observed[rows]=True
                amplitude=np.sqrt(weights[a["band_index"]])
                a_cos,a_sin=x["cosine"]*amplitude,x["sine"]*amplitude
                b_cos,b_sin=y["cosine"]*amplitude,y["sine"]*amplitude
            a_ref.add(cols,a_cos,a_sin)
            b_ref.add(cols,b_cos,b_sin)
            add_reference_directions(cols,b_cos,b_sin)
            yield cols,a_cos,a_sin

    direct=direct_tensor(a_factor,batches,axes,masses,probes,candidate_names=names)
    require(observed.all(),"Original source denominator changed")
    primary=direct["tensor"]
    a_sheet=a_ref.coordinate_summary(axes,masses,names)
    b_sheet=b_ref.coordinate_summary(axes,masses,names)
    coordinate,blocks=coordinate_delta(a_ref.coordinate_upper,b_ref.coordinate_upper,total)
    denominator=protocol["acceptance"]["fourth_denominator"]
    require(coordinate["diagonal"]["entries"]==denominator["diagonal"]
            and coordinate["strict_mixed"]["entries"]==denominator["strict_mixed"]
            and len(names)==denominator["model_arms"]
            and len(probes)==denominator["historical_directions"],"Fourth denominator changed")
    history_tensor=window["tensor"]
    split=len(probes)
    history_metrics={}
    a_history=primary["physical"]
    b_history=b_ref.finish()
    a_history_pack=a_ref.finish()
    for field,a_value,b_value in (
        ("total_atom_mass",a_history["total_atom_mass"],b_history["all_source_independent_H"]),
        ("projection_k4",a_history["projection_k4"],fourth[:split]),
        ("projection_k6",a_history["projection_k6"],sixth[:split]),
        ("axis_k4",a_history["axis_k4"],fourth[split:]),
    ):
        add_metric(history_metrics,"A_vs_original_"+field,a_value,history_tensor["physical"][field],total)
        add_metric(history_metrics,"B_vs_original_"+field,b_value,history_tensor["physical"][field],total)
        add_metric(history_metrics,"A_vs_B_"+field,a_value,b_value,total)
    add_metric(history_metrics,"A_vs_original_second_trace",a_history["second_trace"],
               history_tensor["physical"]["second_trace"],total)
    for label,selected,archive in (("A",a_sheet,a_history_pack),("B",b_sheet,b_history)):
        add_metric(history_metrics,label+"_H_sheet_vs_phase",
                   selected["physical_fourth_double_trace_coordinate"],archive["independent_H_by_four_phase"],total)
    arm_endpoints=model_endpoints(primary,a_sheet,b_sheet,history_tensor,fourth[:split],fourth[split:],
                                  probes,axes,masses,names,total)
    point_gate=all(entry["passed"] for entry in history_metrics.values()) and all(
        entry["point_gate_passed"] for families in arm_endpoints.values() for entry in families.values()
    ) and all(family["point_gate_passed"] for family in coordinate.values()) and gauss["fixed_likelihood_gate_passed"]
    return {"schema":"tdcii-v193-step065a-rebuilt-canary-diagnostic-v1",
            "center":row["center"]["id"],"protocol_sha256":digest(protocol_path),
            "A_manifest_sha256":digest(a_root/"source-bank.json"),
            "B_manifest_sha256":digest(b_root/"source-bank.json"),
            "same_A_and_B_input_diagnostic_only":a_root.resolve()==b_root.resolve(),
            "retained_original_assets_matching_sha256":{"A":a_kept,"B":b_kept},
            "source_count":int(np.sum(observed)),
            "gaussian_history":gauss,"historical_fourth_anchors":history_metrics,
            "observed_all_coordinate_discrepancy":coordinate,"coordinate_blocks":blocks,
            "candidate_endpoints":arm_endpoints,"A_contraction_report":a_history_pack,
            "B_contraction_report":b_history,"maximum_required_relative_error":total,
            "point_gate_passed":point_gate,"frozen_additive_forward_budget":forward_budget,
            "certified_forward_budget_status":"unsupported by these pointwise comparisons",
            "formal_canary_passed":False,"formal_52_started":False,"original_sha256_gate_passed":False,
            "new_observation_draws":0,"held_out_physical_confirmation_opened":False,
            "legacy_sampling":protocol["legacy_sampling"],"sealed_streams":protocol["sealed_streams"],
            "wall_seconds":perf_counter()-start,"runner_sha256":digest(Path(__file__))}


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=FROZEN)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--ordinal",type=int,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    require(not args.out.exists(),"Existing receipt would be overwritten")
    output=run(read(args.protocol),args.protocol,args.source,args.reference,args.ordinal)
    with args.out.open("x") as stream:
        json.dump(output,stream,indent=2,allow_nan=False)
        stream.write("\n")


if __name__=="__main__":
    main()
