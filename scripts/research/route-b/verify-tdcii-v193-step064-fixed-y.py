#!/usr/bin/env python3
"""Independently check held-out fixed-y parameter scores for trained grouped models."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path
import runpy

import numpy as np

from sgwb_diffusion.likelihoods.tdcii_grouped_normalized import GroupedNormalization


CFG=Path("configs/research/route-b/v193-step064/protocol.json")
TRAIN=Path("scripts/research/route-b/train-tdcii-v193-step064-grouped.py")
ARMS=("E_group","B","B_noDSM")


def read(p):
    return json.loads(Path(p).read_text())


def digest(p):
    with Path(p).open("rb") as handle:
        return file_digest(handle,"sha256").hexdigest()


def require(ok,why):
    if not ok:
        raise ValueError(why)


def unpack(bundle,prefix):
    return {k.removeprefix(prefix):bundle[k] for k in bundle.files if k.startswith(prefix)}


def score_row(model,head,values,limit):
    z=values["z"].transpose(0,2,1)
    dz=values["dz"].T[:,None,:]
    theta,direction,u=values["theta"],values["direction"],values["u"]
    basis,bounds,lam,cap=(model[name] for name in ("axis","bounds","lam","delta_cap"))
    delta,lp,dd,dl=head(theta,model,bounds,cap,direction)
    prob=np.exp(lp)
    candidate=GroupedNormalization(basis,delta,prob,float(lam))
    at=candidate.evaluate(z[0],d_z=dz,d_deltas=dd,d_weights=prob[None,:]*dl)
    correction=at.parameter_log_ratio_gradient[:,0]
    logratio=np.empty(z.shape[:2])
    for i,step in enumerate(u):
        weights,gates,_,_=head(theta+step*direction,model,bounds,cap,direction)
        logratio[i]=GroupedNormalization(basis,weights,np.exp(gates),float(lam)).evaluate(z[i]).log_ratio
    np.testing.assert_allclose(at.log_ratio,logratio[0],atol=1e-12,rtol=0)
    gl=values["gaussian_rel_logpdf"]
    gs=values["gaussian_score"]
    fds=(logratio[1:3]-logratio[3:])/(2*u[1:3,None])
    full_fd=(gl[1:3]+logratio[1:3]-gl[3:]-logratio[3:])/(2*u[1:3,None])
    total=gs+correction
    errors={"total_finest_abs_nat_per_u":float(np.max(np.abs(total-full_fd[-1]))),
            "correction_finest_abs_nat_per_u":float(np.max(np.abs(correction-fds[-1]))),
            "total_step_difference_nat_per_u":float(np.max(np.abs(full_fd[0]-full_fd[1]))),
            "correction_step_difference_nat_per_u":float(np.max(np.abs(fds[0]-fds[1])))}
    return errors,max(errors.values())<=limit,{
        "group_logratio_at_steps":logratio,"fixed_y_full_score":total,"fixed_y_correction_score":correction,
        "full_stencil_scores":full_fd,"correction_stencil_scores":fds,
    }


def model_arrays(path,frame_path,window):
    with np.load(path,allow_pickle=False) as ref:
        values=dict(ref)
    if "axis" not in values:
        with np.load(frame_path,allow_pickle=False) as archive:
            values["axis"]=archive[f"{window}__axis"]
    return values


def run(protocol,stencils,models,frames,output):
    cfg=read(protocol)
    source=read(stencils/"fixed-y-stencil.json")
    require(source["protocol_sha256"]==digest(protocol),"Invalid fixed-y stencil")
    bank=stencils/"fixed-y-stencil.npz"
    require(digest(bank)==source["witness_sha256"],"Derivative numeric witness was altered")
    head=runpy.run_path(str(TRAIN))["group_head"]
    selected=cfg["derivatives"]
    limit=cfg["acceptance"]["fixed_y_derivative_abs_nat_per_u_max"]
    rows=[]
    arrays={}
    with np.load(bank,allow_pickle=False) as stencil:
        for window in cfg["windows"]:
            label=window["id"]
            for arm in ARMS:
                for seed in cfg["training"]["seeds"]:
                    name=f"model-{label}-{arm}-{seed}.npz"
                    path=models/name
                    model=model_arrays(path,frames,label)
                    source_basis=model["axis"]
                    require(source_basis.shape==(cfg["models"]["groups"],window["rank"],window["dimension"])
                            and float(model["lam"])==cfg["models"]["lambda"]
                            and float(model["delta_cap"])==cfg["models"]["delta_cap"],
                            "Checkpoint does not implement the frozen group target")
                    for center in selected["physical_centers"]:
                        for direction in selected["direction_labels"]:
                            prefix=f"{center}__{label}__{direction}__"
                            row=unpack(stencil,prefix)
                            errors,passed,witness=score_row(model,head,row,limit)
                            artifact=prefix+f"{arm}__{seed}__"
                            arrays.update({artifact+k:v for k,v in witness.items()})
                            rows.append({"center":center,"window":label,"direction":direction,"arm":arm,"seed":seed,
                                         "trained_weights_sha256":digest(path),"errors":errors,"passed":passed})
    output.mkdir(parents=True,exist_ok=False)
    witness=output/"grouped-fixed-y-witness.npz"
    np.savez_compressed(witness,**arrays)
    result={"protocol_sha256":digest(protocol),"fixed_y_inputs_sha256":digest(stencils/"fixed-y-stencil.json"),
            "witness_sha256":digest(witness),"implementation_sha256":digest(Path(__file__)),
            "directional_error_limit_nat_per_u":limit,"records":rows,"record_count":len(rows),
            "gaussian_reference_passed":source["passed"],"refinement_sha256":source["refinement_sha256"],
            "legacy_sampling":cfg["legacy_sampling"],"held_out_physical_confirmation_opened":False,
            "passed":all(row["passed"] for row in rows)}
    (output/"grouped-fixed-y.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=CFG)
    parser.add_argument("--stencils",type=Path,required=True)
    parser.add_argument("--models",type=Path,required=True)
    parser.add_argument("--frames",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    run(args.protocol,args.stencils,args.models,args.frames,args.out)


if __name__=="__main__":
    main()
