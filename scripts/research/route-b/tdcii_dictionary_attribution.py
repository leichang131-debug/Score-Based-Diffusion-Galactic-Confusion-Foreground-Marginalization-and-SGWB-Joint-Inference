"""Decompose held-out tensor error into amplitude and dictionary-share effects."""

import argparse
from pathlib import Path

import numpy as np

from tdcii_budget_data import archive, read, require, save, sha
from tdcii_dictionary_basis import constrained_oracle
from tdcii_dictionary_fit import evaluate, geometry
from tdcii_dictionary_training import chart, training_config


METHODS = ("physics_anchor", "B", "B_noDSM")
GROUPS = ((0,"fit"), (1,"tune"), (2,"heldout"), (3,"broad_power"))


def _metrics(values):
    values = np.asarray(values)
    return dict(mean=float(values.mean()), median=float(np.median(values)),
                min=float(values.min()), max=float(values.max()))


def amplitude_attribution(root,cfg):
    """Analyze the training-frozen fits without changing weights, selection, or criteria."""
    panel_path = root/"physical.npz"
    p = archive(panel_path)
    training = read(root/"training.json")["physical"]
    density = training_config(cfg,"physical")
    strongest = 2*density["lambda_value"]*density["delta_cap"]**4
    mass_tie_tolerance = 1e-12 * strongest
    states = {
        (method,str(seed)): archive(root/"weights"/f"physical-{method}-{seed}.npz")
        for method in METHODS[1:] for seed in cfg["streams"]["initialization"]
    }
    for (method,seed) in states:
        require(sha(root/"weights"/f"physical-{method}-{seed}.npz")==training[method][seed]["weights_sha256"],
                "Training receipt checkpoint mismatch")
    anchor_path = root/"weights/physical-anchor.npz"
    require(sha(anchor_path)==read(root/"training-replay.json")["anchor"]["physical"]["sha256"],
            "Training receipt anchor mismatch")
    anchor=archive(anchor_path)
    q = chart(cfg,p["theta"])
    gram, b, norm2 = (p[key] for key in ("oracle_gram","physical_b","tensor_norm_sq"))
    result = [constrained_oracle(g,h,strongest) for g,h in zip(gram,b,strict=True)]
    oracle = np.stack([r[0] for r in result])
    max_kkt = max(r[2] for r in result)
    require(max_kkt<=cfg["dictionary"]["oracle_relative_kkt"],"Matched-cap oracle KKT")
    tw = lambda a: np.einsum("ni,nij,nj->n",a,gram,a)-2*np.sum(a*b,axis=-1)
    best = tw(oracle)
    original_oracle = tw(p["oracle"])
    axes = [geometry(p["raw_basis"],c,p["basis"])[0] for c in p["covariance"]]
    amplitudes={("physics_anchor","shared"): None, **states}
    fields={}
    for key,state in amplitudes.items():
        a = np.stack([
            evaluate(state,anchor,density,np.zeros((1,x.shape[1])),x,f[None,:])[3][0]
            for x,f in zip(axes,q,strict=True)
        ])
        mass=a.sum(axis=1)
        require(np.all((mass>0.) & (mass<=strongest+1e-14)),"Anchored learned amplitude outside support")
        v=a/mass[:,None]
        ray_mass=np.clip(np.sum(v*b,axis=1)/np.einsum("ni,nij,nj->n",v,gram,v),0.,strongest)
        ray = tw(ray_mass[:,None]*v)
        learned = tw(a)
        scale=np.maximum(norm2,np.finfo(float).tiny)
        amplitude_gap=(learned-ray)/scale
        share_gap=(ray-best)/scale
        require(np.all(amplitude_gap>=-1e-9) and np.all(share_gap>=-1e-9),
                "Nonnegative amplitude and direction penalties")
        fields[key]=dict(
            learned_mass=mass,
            same_shares_best_mass=ray_mass,
            full_same_cap_oracle_mass=oracle.sum(axis=1),
            registered_screen_oracle_mass=p["oracle"].sum(axis=1),
            learned_minus_ray_mass=mass-ray_mass,
            amplitude_overestimate=mass-ray_mass>mass_tie_tolerance,
            learned_relative_tensor_excess=learned/scale,
            learned_relative_tensor_error=1+learned/scale,
            amplitude_penalty_relative_to_physical_tensor=amplitude_gap,
            share_penalty_relative_to_physical_tensor=share_gap,
            total_gap_to_matched_cap_oracle_relative_to_physical_tensor=(learned-best)/scale,
        )
        require(np.max(np.abs(amplitude_gap+share_gap-
                              fields[key]["total_gap_to_matched_cap_oracle_relative_to_physical_tensor"]))<1e-10,
                "Amplitude decomposition arithmetic closure")
    for seed in map(str,cfg["streams"]["initialization"]):
        learned=fields["B",seed]["learned_relative_tensor_excess"]
        fields["B",seed]["B_minus_anchor_relative_tensor_error"] = (
            learned-fields["physics_anchor","shared"]["learned_relative_tensor_excess"])
        fields["B",seed]["B_minus_noDSM_relative_tensor_error"] = (
            learned-fields["B_noDSM",seed]["learned_relative_tensor_excess"])
    cohorts={}
    for group,name in GROUPS:
        mask=p["partition"]==group
        cohort=dict(count=int(mask.sum()),layers={})
        cohort["matched_cap_minus_registered_oracle_error"]=_metrics(((best-original_oracle)/norm2)[mask])
        layers=[int(layer) for layer in np.unique(p["layer"][mask])]
        for layer in [None,*layers]:
            ix=mask if layer is None else mask&(p["layer"]==layer)
            table={
                "/".join(key): {metric:_metrics(value[ix]) for metric,value in f.items()}
                for key,f in fields.items()
            }
            if layer is None:
                cohort["models"]=table
            else:
                cohort["layers"][str(layer)]={"count":int(ix.sum()),"models":table}
        cohorts[name]=cohort
    data = {"/".join((*label,name)):values for label,fs in fields.items() for name,values in fs.items()}
    out=root/"amplitude-attribution.npz"
    np.savez_compressed(out,partition=p["partition"],layer=p["layer"],**data)
    receipt=dict(
        source_panel_sha256=sha(panel_path), checkpoint_receipt_sha256=sha(root/"training.json"),
        per_center_panel_sha256=sha(out), per_center_fields=list(data), max_matched_cap_oracle_kkt=max_kkt,
        amplitude_tie_tolerance=mass_tie_tolerance,
        learned_mass_cap=strongest,registered_screen_mass_cap=2*density["lambda_value"]*
        cfg["dictionary"]["oracle_delta_limit"]**4,
        interpretation="Split at the optimal scalar mass on each learned simplex ray, then compare with the "
        "full nonnegative optimum in the identical dictionary under the identical mass cap. Dividing by "
        "physical fourth-tensor squared norm gives relative squared losses. Negative B contrasts favor B.",
        cohorts=cohorts, held_streams_opened=False, updated_models=False,
    )
    save(root/"amplitude-attribution.json",receipt)
    return receipt


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    amplitude_attribution(args.out,read(args.config))
