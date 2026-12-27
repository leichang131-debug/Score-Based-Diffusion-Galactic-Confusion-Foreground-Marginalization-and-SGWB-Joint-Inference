#!/usr/bin/env python3
"""Local three-direction score information on a frozen development pressure center."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import runpy

import numpy as np

from sgwb_diffusion.likelihoods.tdcii_grouped_normalized import GroupedNormalization
from tdcii_v193_step062_gaussian import DenseGaussian


CFG=Path("configs/research/route-b/v193-step064/protocol.json")
TRAIN=Path("scripts/research/route-b/train-tdcii-v193-step064-grouped.py")
ARMS=("E_group","B","B_noDSM")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as file:
        return file_digest(file,"sha256").hexdigest()


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def load_matrix(root,entry):
    path=root/entry["file"]
    check(digest(path)==entry["sha256"],"Changed derivative or covariance input")
    return np.load(path,mmap_mode="r",allow_pickle=False)


def selected(matrix,index):
    return matrix if len(index)==len(matrix) else matrix[np.ix_(index,index)]


def projected_gram(root,features):
    v,s,_=np.linalg.svd(root[:,:2],full_matrices=False)
    retained=s>1e-8*s.max() if len(s) else np.zeros(0,dtype=bool)
    basis=v[:,retained]
    residual=features-basis@(basis.T@features)
    return {"retained_nuisance_rank":int(retained.sum()),
            "fixed_sound_variance":float(np.dot(features,features)),
            "projected_sound_variance":float(np.dot(residual,residual)),
            "nuisance_singular_values":s.tolist()}


def covariance_information(white_differentials):
    d=len(white_differentials[0])
    stacked=np.stack([x.ravel() for x in white_differentials],axis=1)
    gram=.5*(stacked.T@stacked)
    eigen,U=np.linalg.eigh(gram)
    square=np.sqrt(np.maximum(eigen,0.))[:,None]*U.T
    check(np.max(np.abs(square.T@square-gram))<1e-10*max(1.,float(np.linalg.norm(gram))),
          "Analytic Gaussian score Gram changed under eigen root")
    return gram,projected_gram(square,square[:,2])


def empirical(values):
    centered=(values-values.mean(axis=0))/np.sqrt(len(values)-1)
    return {"mean":values.mean(axis=0).tolist(),"score_covariance":(centered.T@centered).tolist(),
            **projected_gram(centered,centered[:,2])}


def run(protocol,dense,deriv,panel,training,out):
    cfg=read(protocol)
    draw_count=cfg["training"]["draws_per_center"]
    panel_rec=read(panel/"panel-receipt.json")
    dense_rec=read(dense/"covariance-bank.json")
    deriv_rec=read(deriv/"derivative-bank.json")
    train_rec=read(training/"training-receipt.json")
    check(panel_rec["dense_bank_sha256"]==deriv_rec["covariance_bank_sha256"]==digest(dense/"covariance-bank.json")
          and train_rec["panel_receipt_sha256"]==digest(panel/"panel-receipt.json")
          and all(x["protocol_sha256"]==digest(protocol) for x in (panel_rec,dense_rec,deriv_rec,train_rec)),
          "Information panel provenance disagrees")
    center=cfg["derivatives"]["physical_centers"][1]
    rows=[x for x in deriv_rec["registered_stencils"] if x["center"]==center]
    directions=np.asarray(cfg["derivatives"]["directions"])
    check(len(rows)==len(directions)==3 and [x["direction_label"] for x in rows]==cfg["derivatives"]["direction_labels"],
          "Unexpected directional panel")
    index=rows[0]["base_node"]
    node=dense_rec["nodes"][index]
    check(node["id"]==center and node["theta"]==cfg["centers"][index]["theta"]
          and cfg["centers"][index]["role"]=="validation","Empirical directional score center moved")
    panel_data=panel/panel_rec["centers"][index]["file"]
    check(digest(panel_data)==panel_rec["centers"][index]["sha256"],"Observation panel changed")
    with np.load(panel_data,allow_pickle=False) as obs:
        native={w["id"]:obs[w["id"]+"__native_GP"] for w in cfg["windows"]}
        raw=obs["raw_GP"].reshape(2*draw_count,4740)
    matrix=load_matrix(dense,node)
    differentials=[load_matrix(deriv,x["files"]["derivative"]) for x in rows]
    check(digest(panel/"frames.npz")==panel_rec["frame_sha256"],"Frozen frames changed")
    head=runpy.run_path(str(TRAIN))["group_head"]
    out.mkdir(parents=True,exist_ok=False)
    witness={}
    results={}
    for window in cfg["windows"]:
        key=window["id"]
        select=deriv_rec["windows"][key]
        model=DenseGaussian.factor(selected(matrix,select))
        z=model.whiten(raw[:,select].T).T
        np.testing.assert_allclose(z,native[key].reshape(z.shape),atol=1e-10,rtol=1e-10)
        white,dz,gscore=[],[],[]
        for dC in differentials:
            step=model.whiten(model.whiten(selected(dC,select)).T).T
            step=(step+step.T)*.5
            tangent=np.tril(step)
            tangent[np.diag_indices(len(tangent))]*=.5
            move=-z@tangent.T
            score=-np.sum(z*move,axis=1)-np.trace(tangent)
            white.append(step)
            dz.append(move)
            gscore.append(score)
        scores=np.array(gscore).T
        gram,expected=covariance_information(white)
        witness[key+"__D_exact_F"]=gram
        witness[key+"__D_scores"]=scores.reshape(2,draw_count,3)
        info={"expected_Gaussian_D":{"analytic_score_covariance":gram.tolist(),**expected},
              "D":{"G":empirical(scores[:draw_count]),"P":empirical(scores[draw_count:])}}
        del white
        dz=np.transpose(dz,(1,0,2))
        with np.load(panel/"frames.npz",allow_pickle=False) as f:
            basis=f[key+"__axis"]
        for seed in cfg["training"]["seeds"]:
            for arm in ARMS:
                fit=train_rec["windows"][key]["runs"][str(seed)]["arms"][arm]
                path=training/fit["model_file"]
                check(fit["model_sha256"]==digest(path),"Model weights changed")
                with np.load(path,allow_pickle=False) as array:
                    params=dict(array)
                theta=np.asarray(node["theta"])
                delta,lp,dd,dl=head(theta,params,params["bounds"],params["delta_cap"],directions)
                weights=np.exp(lp)
                candidate=GroupedNormalization(basis,delta,weights,float(params["lam"]))
                correction=candidate.evaluate(z,d_z=dz,d_deltas=dd,d_weights=weights[None,:]*dl).parameter_log_ratio_gradient
                values=(scores+correction).reshape(2,draw_count,3)
                witness[f"{key}__{arm}__{seed}__scores"]=values
                info[f"{arm}-{seed}"]={"G":empirical(values[0]),"P":empirical(values[1]),
                                        "correction_score_rms":float(np.sqrt(np.mean(correction**2)))}
        results[key]=info
        print(key,expected["fixed_sound_variance"],expected["projected_sound_variance"],flush=True)
    np.savez_compressed(out/"directional-information.npz",**witness)
    report={"protocol_sha256":digest(protocol),"derivative_receipt_sha256":digest(deriv/"derivative-bank.json"),
            "training_receipt_sha256":digest(training/"training-receipt.json"),"source_panel_sha256":digest(panel/"panel-receipt.json"),
            "center":center,"direction_labels":cfg["derivatives"]["direction_labels"],"observations_per_law":draw_count,
            "windows":results,"numerical_witness_sha256":digest(out/"directional-information.npz"),
            "verifier_sha256":digest(Path(__file__)),
            "scope":"Local directional score covariance and residualization on one development pressure center. Analytic Gaussian D expected score Gram alongside empirical G/P score Gram of all same-observation grouped fits. Three directions only.",
            "legacy_sampling":cfg["legacy_sampling"],"held_out_physical_confirmation_opened":False}
    (out/"directional-information.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


def main():
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--protocol",type=Path,default=CFG)
    cmd.add_argument("--dense",type=Path,required=True)
    cmd.add_argument("--derivatives",type=Path,required=True)
    cmd.add_argument("--panel",type=Path,required=True)
    cmd.add_argument("--training",type=Path,required=True)
    cmd.add_argument("--out",type=Path,required=True)
    args=cmd.parse_args()
    run(args.protocol,args.dense,args.derivatives,args.panel,args.training,args.out)


if __name__=="__main__":
    main()
