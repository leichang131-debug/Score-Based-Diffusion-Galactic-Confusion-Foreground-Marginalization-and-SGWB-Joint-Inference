#!/usr/bin/env python3
"""Replay matched checkpoints and tabulate all development qualification endpoints."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np


CFG = Path("configs/research/route-b/v193-step064/protocol.json")
ARMS = ("E_group","B","B_noDSM")
H_FIELD = "tensor_squared_error_diff_vs_D"


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def variant_summary(joint,control,stress):
    need(joint.keys()==control.keys(),"Contrasts must be paired at identical centers")
    d=np.array([joint[i][H_FIELD]-control[i][H_FIELD] for i in joint])
    gp=np.array([np.array(joint[i]["log_ratio_nat"])-np.array(control[i]["log_ratio_nat"]) for i in joint])
    return {
        "B_minus_control_tensor_error_by_center":dict(zip(joint,d.tolist(),strict=True)),
        "mean_B_minus_control_tensor_error":float(d.mean()),
        "B_better_rows_out_of_five":int(np.count_nonzero(d<0.)),
        "B_better_pressure_rows":int(np.count_nonzero([joint[k][H_FIELD]<control[k][H_FIELD] for k in stress])),
        "fixed_GP_logratio_paired_rms_nat":float(np.sqrt(np.mean(gp**2))),
        "max_fixed_GP_logratio_delta_nat":float(np.max(np.abs(gp))),
    }


def model_summary(model,stress):
    values=model["validation"]
    delta={k:v[H_FIELD] for k,v in values.items()}
    signed={k:v["H_model"]-v["H_target"] for k,v in values.items()}
    fractional={k:signed[k]/v["H_target"] for k,v in values.items()}
    gp=np.array([x["log_ratio_nat"] for x in values.values()])
    return {
        "tensor_error_diff_vs_D_by_center":delta,"mean_tensor_error_diff_vs_D":float(np.mean(list(delta.values()))),
        "worse_than_D_rows_out_of_five":int(sum(x>0. for x in delta.values())),
        "pressure_mean_tensor_error_diff_vs_D":float(np.mean([delta[i] for i in stress])),
        "worse_than_D_pressure_rows":sum(delta[i]>0. for i in stress),
        "H_model_minus_target_by_center":signed,"H_fractional_error_signed_by_center":fractional,
        "mean_G_P_nll_diff_per_observation_nat":(-gp.mean(axis=(0,2))).tolist(),
    }


def compare_replay(original,replay):
    output={}
    for name in ("training-witness.npz",*[n.name for n in original.glob("model-*.npz")],
                 *[n.name for n in original.glob("training-*.npz") if n.name!="training-witness.npz"]):
        a,b=original/name,replay/name
        with np.load(a) as first,np.load(b) as second:
            need(first.files==second.files,f"Replay keys differ for {name}")
            for field in first.files:
                np.testing.assert_array_equal(first[field],second[field],err_msg=f"Replay differs {name}/{field}")
        output[name]={"original_sha256":sha(a),"replay_sha256":sha(b),"byte_identical":sha(a)==sha(b)}
    return output


def run(cfg,protocol,original,replay):
    main,duplicate=(read(base/"training-receipt.json") for base in (original,replay))
    need(main["protocol_sha256"]==duplicate["protocol_sha256"]==sha(protocol)
         and main["panel_receipt_sha256"]==duplicate["panel_receipt_sha256"]
         and main["frame_file_sha256"]==duplicate["frame_file_sha256"],
         "Training replay must bind the same physical input")
    stress = tuple(x["id"] for x in cfg["centers"] if x["role"]=="validation" and x["id"]!="interior-in-band-validation")
    registered={x["id"] for x in cfg["centers"] if x["role"]=="validation"}
    need(len(stress)==4 and len(registered)==5,"Incomplete development strata")
    per_window={}
    for w,block in main["windows"].items():
        result={}
        for seed,part in block["runs"].items():
            arms=part["arms"]
            alt=duplicate["windows"][w]["runs"][seed]["arms"]
            for arm,model in arms.items():
                need(set(model["validation"])==registered,"A validation center was absent")
                for key in ("initial_state_sha256","shared_batch_sha256","shared_vp_sha256","ema_state_sha256",
                            "gradient_diagnostics","validation","loss_coefficients"):
                    need(model[key]==alt[arm][key],f"Replay changed {w}/{seed}/{arm}/{key}")
            lead=arms["B"]["validation"]
            result[seed]={
                "by_model":{name:model_summary(arms[name],stress) for name in ARMS},
                "B_minus_E_group":variant_summary(lead,arms["E_group"]["validation"],stress),
                "B_minus_noDSM":variant_summary(lead,arms["B_noDSM"]["validation"],stress),
            }
        per_window[w]=result
    pressure_all={}
    for key in map(str,cfg["training"]["seeds"]):
        summaries=[per_window[w][key]["by_model"]["B"] for w in per_window]
        pressure_all[key]={
            "n_pressure_rows":len(stress)*len(summaries),
            "n_worsened_pressure_rows":sum(x["worse_than_D_pressure_rows"] for x in summaries),
            "grand_mean_raw_tensor_delta_vs_D":float(np.mean([x["pressure_mean_tensor_error_diff_vs_D"] for x in summaries])),
            "all_window_means_improved":all(x["mean_tensor_error_diff_vs_D"]<0. for x in summaries),
        }
    p=compare_replay(original,replay)
    return {
        "protocol_sha256":sha(protocol),"training_receipt_sha256":sha(original/"training-receipt.json"),
        "implementation_sha256":sha(Path(__file__)),"development_pressure_centers":list(stress),
        "windows":per_window,"pressure_window_aggregate":pressure_all,
        "matched_checkpoint_replay":p,"all_arrays_equal":True,"all_npz_byte_identical":all(v["byte_identical"] for v in p.values()),
        "interpretation":"Center and window means are developmental. Paired NLL and tensor differences do not establish DSM gain or population calibration.",
        "legacy_sampling":cfg["legacy_sampling"],"held_out_physical_confirmation_opened":False,
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol",type=Path,default=CFG)
    p.add_argument("--original",type=Path,required=True)
    p.add_argument("--replay",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    x=p.parse_args()
    report=run(read(x.protocol),x.protocol,x.original,x.replay)
    with x.out.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
