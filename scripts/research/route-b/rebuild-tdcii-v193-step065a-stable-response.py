#!/usr/bin/env python3
"""Recompute frozen damaged batches with stable double-double response and projection."""

import argparse
import ctypes
from hashlib import file_digest
import json
from pathlib import Path
import platform
import runpy
import subprocess
from time import perf_counter

import mpmath as mp
import numpy as np

from tdcii_stable_finite_arm import StableFiniteArm


S=Path("scripts/research/route-b")
RESULT=Path("results/research/route-b")
ARCHIVE=RESULT/"v193-step063/source-bank.json"
PREVIOUS=RESULT/"v193-step065a-rebuilt-equivalence"
REFERENCE=S/"audit-tdcii-v193-step065a-highprec-batched-response.py"
FROZEN=Path("configs/research/route-b/v193-step065a/stable-response-repair.json")
KERNEL_SOURCES=("tdcii_dd.h","tdcii_stable_finite_arm.c","tdcii_stable_finite_arm.py",
                "tdcii_stable_projection.c")
NATIVE_SOURCES=("tdcii_stable_finite_arm","tdcii_stable_projection")
DP=ctypes.POINTER(ctypes.c_double)
IP=ctypes.POINTER(ctypes.c_int)


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def require(ok,label):
    if not ok:
        raise ValueError(label)


def load(path):
    return json.loads(path.read_text())


def write(path,receipt):
    with path.open("x") as stream:
        json.dump(receipt,stream,indent=2,allow_nan=False)
        stream.write("\n")


def compile_native(directory, compiler):
    scripts=Path(__file__).parent
    flag="-dynamiclib" if platform.system()=="Darwin" else "-shared"
    suffix=".dylib" if platform.system()=="Darwin" else ".so"
    flags=["-O3","-std=c99","-fPIC","-ffp-contract=off","-fno-fast-math","-Wall","-Wextra","-Werror",flag]
    libs={}
    for name in NATIVE_SOURCES:
        path=directory / (name+suffix)
        subprocess.run([compiler,*flags,str(scripts/(name+".c")),"-lm","-o",str(path)],check=True)
        libs[name]=path
    return libs,flags


def mp_operator(reference,digits,harmonics):
    with mp.workdps(digits):
        op=reference["harmonic_operator"](16,harmonics)
        values=np.empty((16,len(harmonics),4))
        for row in range(16):
            fit=reference["harmonic_fit"]([[int(i==row) for i in range(16)]],op)[0]
            for j,z in enumerate(fit):
                re,im=float(mp.re(z)),float(mp.im(z))
                values[row,j]=re,float(mp.re(z)-re),im,float(mp.im(z)-im)
        return values


class Projector:
    def __init__(self,lib,operator,harmonics,nfft,dt):
        self.lib=ctypes.CDLL(str(lib.resolve()))
        self.run=self.lib.tdcii_stable_project
        self.run.argtypes=[DP,DP,DP,IP,IP]+[ctypes.c_int]*6+[ctypes.c_double,DP]
        self.run.restype=ctypes.c_int
        self.operator=operator
        self.harmonics=np.asarray(harmonics,dtype=np.intc)
        self.nfft=nfft
        self.dt=dt

    def project(self,nodes,carriers,bins):
        variants,nrows,ns,channels,limbs=nodes.shape
        require((ns,channels,limbs)==(16,3,4),"Invalid native node layout")
        field=np.ascontiguousarray(carriers,dtype=np.float64)
        selected=np.ascontiguousarray(bins,dtype=np.intc)
        result=np.empty((variants,nrows,2,6*len(selected)),dtype=np.float64)
        use=lambda obj:obj.ctypes.data_as(DP)
        ret=self.run(use(nodes),use(self.operator),use(field),selected.ctypes.data_as(IP),
                     self.harmonics.ctypes.data_as(IP),variants,nrows,ns,len(self.harmonics),
                     self.nfft,len(bins),self.dt,use(result))
        require(ret==0 and np.isfinite(result).all(),f"Projection exceeded frozen support: {ret}")
        return result


def relative(left,right,axis=None):
    top=np.linalg.norm(left-right,axis=axis)
    scale=np.linalg.norm(right,axis=axis)
    require(np.all((scale>0)|(top==0)),"Nonzero perturbation at structural zero")
    return np.divide(top,scale,out=np.zeros_like(top),where=scale>0)


def oracle(reference, digits, snapshot, times, start, source, bins, harmonics, nfft, dt):
    with mp.workdps(digits):
        nodes=reference["finite_arm"](snapshot,times,start,source)
        fit=reference["harmonic_fit"](nodes,reference["harmonic_operator"](16,harmonics))
        output=reference["packed_reference"](fit,source[1],dt,bins,harmonics,nfft)
        return np.asarray([float(x) for x in output])


def run(args):
    stamp=perf_counter()
    cfg=load(FROZEN)
    require(cfg["schema"]=="tdcii-v193-step065a-stable-response-repair-v1" and
            not cfg["new_observation_draws"] and not cfg["held_out_physical_confirmation_opened"],
            "Unrecognized or unsafe measurement")
    for p,h in cfg["pinned_files"].items():
        require(digest(p)==h,"Frozen artifact changed: "+p)
    commit=subprocess.check_output(["git","log","-1","--format=%H","--",FROZEN.as_posix()],text=True).strip()
    require(subprocess.check_output(["git","show",f"{commit}:{FROZEN.as_posix()}"])==FROZEN.read_bytes(),
            "Freeze before calculation")
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    libs,flags=compile_native(out,args.compiler)
    binaries={name:digest(path) for name,path in libs.items()}
    runner=Path(__file__).resolve()
    registration={"schema":"tdcii-v193-step065a-stable-response-implementation-v1",
                  "freeze_commit":commit,"protocol_sha256":digest(FROZEN),"runner_sha256":digest(runner),
                  "source_sha256":{p:digest(runner.parent/p) for p in KERNEL_SOURCES},
                  "binary_sha256":binaries,"compiler_flags":flags,"platform":platform.platform(),
                  "compiler":subprocess.check_output([args.compiler,"--version"],text=True).splitlines()[0],
                  "mpmath":mp.__version__,"numpy":np.__version__,"new_observation_draws":0,
                  "legacy_sampling":cfg["legacy_sampling"],"sealed_streams":cfg["sealed_streams"]}
    write(out/"producer-registration.json",registration)
    book=load(ARCHIVE)
    fixed=load(PREVIOUS/"independent-coefficients.json")
    measured={item["file"]:item for item in fixed["rows"]}
    require(set(measured)==set(cfg["frozen_replacement_files"]) and len(measured)==114,
            "Incorrect missing-batch denominator")
    left_manifest=PREVIOUS/"path-a-source-bank.json"
    right_manifest=PREVIOUS/"path-b-source-bank.json"
    roots=(args.previous/"path-a",args.previous/"path-b")
    for path,known in zip(roots,(left_manifest,right_manifest),strict=True):
        require(digest(path/"source-bank.json")==digest(known),"Previous diagnostic bank changed")
    reference=runpy.run_path(str(REFERENCE))
    _,dim,full_bins,ids,rows,nfft,dt,harmonics,nodes,starts,paths,old,new=reference["setup"]()
    require(dim==4740 and len(ids)==218547 and tuple(harmonics)==tuple(range(-3,4)),
            "Different frozen source layout")
    operators=[mp_operator(reference,d,harmonics) for d in (70,100)]
    operator_delta=float(np.linalg.norm(operators[0]-operators[1]))
    require(operator_delta<=1e-58,"Double-double 70/100 fit operator not converged")
    project=Projector(libs[NATIVE_SOURCES[1]],operators[1],harmonics,nfft,dt)
    snapshots=([reference["snapshot_a"](v,paths,len(nodes)) for v in old],
               [reference["snapshot_b"](v) for v in new])
    renderers=[[StableFiniteArm(libs[NATIVE_SOURCES[0]],snapshot,provider.times,start)
                for snapshot,provider,start in zip(side,new,starts,strict=True)] for side in snapshots]
    target_ordinals=[h for h,x in enumerate(book["coefficient_files"]) if x["file"] in measured]
    chosen=target_ordinals if args.ordinals is None else args.ordinals
    require(set(chosen)<=set(target_ordinals) and len(chosen)==len(set(chosen)),"Wrong requested partition")
    preregister=dict(registration, ordinals=chosen, operator_70_vs_100_limbs_abs=operator_delta,
                     source_reference_panel=cfg["validation"]["independent_source_controls"])
    write(out/"partition-registration.json",preregister)
    entries=[]
    rows_seen=0
    for ordinal in chosen:
        item=book["coefficient_files"][ordinal]
        name=item["file"]
        left,right=[v/name for v in roots]
        prior=measured[name]
        require(digest(left)==prior["left_sha256"] and digest(right)==prior["right_sha256"],
                "Changed input coefficients: "+name)
        with np.load(left,allow_pickle=False) as a,np.load(right,allow_pickle=False) as b:
            for field in ("columns","source_rows","source_ids"):
                np.testing.assert_array_equal(a[field],b[field])
            support,ordinals,source_ids=[a[field].copy() for field in ("columns","source_rows","source_ids")]
            previous=np.stack([[x[field] for field in ("cosine","sine")] for x in (a,b)],axis=0).transpose(0,2,1,3)
        require(len(ordinals)==item["count"] and np.array_equal(ids[ordinals],source_ids),"Source roster drift")
        group=rows[ordinals]
        day_cols=support[support<dim//2]
        require(len(day_cols)*2==len(support) and np.array_equal(support[len(day_cols):],day_cols+dim//2)
                and len(day_cols)%6==0,"Day layout changed")
        bins=full_bins[(day_cols//6)[::6]]
        selected={0,len(ordinals)-1}
        if not prior["raw_gate_passed"]:
            hits=np.flatnonzero(source_ids==prior["worst_source_id"])
            require(len(hits)==1,"No declared worst row")
            selected.add(int(hits[0]))
        parts=[]
        checks=[]
        for day in range(2):
            values=np.stack([r[day].render(group) for r in renderers],axis=0)
            projected=project.project(values,group[:,1],bins)
            parts.append(projected)
            for local in sorted(selected):
                for which in range(2):
                    low,high=[oracle(reference,dp,snapshots[which][day],new[day].times,starts[day],
                                     group[local],bins,harmonics,nfft,dt) for dp in (70,100)]
                    checks.append({"day":day+1,"geometry":"AB"[which],"source_id":int(source_ids[local]),
                                   "mp_70_vs_100_relative_binary64_projection":float(relative(low,high)),
                                   "compiled_vs_scalar_mp100_relative":float(relative(projected[which,local].ravel(),high))})
        stable=np.concatenate(parts,axis=-1)
        flat=stable.reshape(2,len(group),-1)
        differences=relative(flat[0],flat[1],axis=1)
        highidx=int(np.argmax(differences))
        gate=cfg["validation"]["positive_scale_and_fallback"]["relative_gate"]
        quality={**item,"source_count":len(group),"max_geometry_difference_joint_relative":float(differences.max()),
                 "worst_source_id":int(source_ids[highidx]),
                 "geometry_source_failures":int(np.count_nonzero(differences>gate)),
                 "full_batch_geometry_relative":float(relative(flat[0],flat[1])),
                 "same_geometry_vs_previous_max":[float(relative(flat[j],previous[j].reshape(len(group),-1),axis=1).max()) for j in range(2)],
                 "scalar_reference_controls":checks,
                 "scalar_mp100_max_relative":max(x["compiled_vs_scalar_mp100_relative"] for x in checks)}
        for j,label in enumerate(("a","b")):
            loc=out/f"producer-{label}"/name
            loc.parent.mkdir(parents=True,exist_ok=True)
            with loc.open("xb") as f:
                np.savez(f,columns=support,source_rows=ordinals,source_ids=source_ids,
                         cosine=stable[j,:,0],sine=stable[j,:,1])
            quality[f"stable_{label}_sha256"]=digest(loc)
        entries.append(quality)
        rows_seen+=len(group)
        print(f"{ordinal}: {len(entries)}/{len(chosen)}, fail={quality['geometry_source_failures']}, "
              f"relative={quality['max_geometry_difference_joint_relative']:.4g}, "
              f"mp={quality['scalar_mp100_max_relative']:.3g}",flush=True)
    report={"schema":"tdcii-v193-step065a-stable-coefficient-partition-v1","protocol_sha256":digest(FROZEN),
            "registration_sha256":digest(out/"partition-registration.json"),"runner_sha256":digest(runner),
            "rows":entries,"sources":rows_seen,"batches":len(entries),"wall_seconds":perf_counter()-stamp,
            "operator_70_vs_100_limbs_abs":operator_delta,
            "original_sha256_gate_passed":False,"new_observation_draws":0,
            "bounds_scope":"Point checks on two pinned binary64 geometry snapshots. Scalar multiprecision controls are finite and neither orbit nor full-source forward proof."}
    write(out/"partition-result.json",report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--compiler",default="clang")
    p.add_argument("--ordinals",type=int,nargs="+")
    run(p.parse_args())
