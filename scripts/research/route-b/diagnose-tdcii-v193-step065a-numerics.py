#!/usr/bin/env python3
"""Provisional all-source probe on a regenerated bank, with no formal standing."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from tdcii_v193_step062_gaussian import DenseGaussian
from tdcii_v193_step065_reference import NativeReference, forward_whiten, symmetric


SCRIPTS = Path("scripts/research/route-b")
RESULTS = Path("results/research/route-b")
OLD = RESULTS/"v193-step065a"


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def load(path):
    with np.load(path,allow_pickle=False) as handle:
        return dict(handle)


def physical_case(source,ordinal,*,coordinate=False,compare_contractions=False):
    start=perf_counter()
    cfg=read(Path("configs/research/route-b/v193-step065a/protocol.json"))
    expected=read(RESULTS/"v193-step063/source-bank.json")
    child=read(source/"source-bank.json")
    for key in ("frequency_bins","matrix_dimension","source_ids_file",
                "source_count","source_ids_sha256","phase_epoch_tcb_s"):
        if child[key]!=expected[key]:
            raise ValueError(f"Rebuilt source branch changed provenance: {key}")
    case=read(OLD/"development-a-registry.json")["centers"][ordinal]
    old=read(OLD/"development-a"/f"center-{ordinal:03d}.json")
    theta=np.asarray(case["theta"])
    upstream=runpy.run_path(str(SCRIPTS/"verify-tdcii-v193-step065-stress-tensor.py"))
    broad=runpy.run_path(str(SCRIPTS/"measure-tdcii-v193-step063-information.py"))
    reference=runpy.run_path(str(SCRIPTS/"verify-tdcii-v193-step0603-reference.py"))["dense_band_periodic"]
    kernel=load(RESULTS/"p66-tdcii-lc57/kernel/kernel.npz")
    table=load(RESULTS/"v193-step0603/spectral-tables.npz")
    for entry in child["moments"]:
        if digest(source/entry["file"])!=entry["sha256"]:
            raise ValueError("Rebuilt source moment changed")
    cov,weights=upstream["dense_covariance"](theta,source,child,cfg,kernel,table,broad,reference)
    cov=symmetric(cov)
    primary=DenseGaussian.factor(cov)
    checker=NativeReference(cov,primary,coordinates=coordinate or compare_contractions)
    del cov
    roster_path=source/child["source_ids_file"]["file"]
    if digest(roster_path)!=child["source_ids_file"]["sha256"]:
        raise ValueError("Changed source IDs")
    roster=np.load(roster_path,allow_pickle=False)
    require_coordinate=coordinate or compare_contractions
    model_names=[]
    if require_coordinate:
        state=load(RESULTS/"v193-step064/frames.npz")["f395-0__axis"]
        axes=state.reshape(-1,state.shape[-1])
        model_names=[arm+"-"+str(seed) for arm in cfg["method_arms"] for seed in cfg["seeds"]]
        models=np.asarray([upstream["checkpoint_weights"](
            RESULTS/"v193-step064"/f"model-f395-0-{name}.npz",theta,state.shape[0]) for name in model_names])
    visited=np.zeros(len(roster),dtype=bool)
    batch_probes=[0,90,179,269,359,449,539,629,719]
    probes={}
    def batches():
        for nr,entry in enumerate(child["coefficient_files"]):
            path=source/entry["file"]
            if digest(path)!=entry["sha256"]:
                raise ValueError("Rebuilt source payload changed")
            with np.load(path,allow_pickle=False) as batch:
                col=batch["columns"]
                ids=batch["source_ids"]
                rows=batch["source_rows"]
                if (len(rows)!=entry["count"] or len(rows)!=len(np.unique(rows)) or visited[rows].any()
                        or not np.array_equal(roster[rows],ids)):
                    raise ValueError("Source rows repeated or reordered in source traversal")
                visited[rows]=True
                amplitude=np.sqrt(weights[entry["band_index"]])
                a=batch["cosine"]*amplitude
                b=batch["sine"]*amplitude
            checker.add(col,a,b)
            if nr in batch_probes:
                limited=np.vstack([a[:4],b[:4]])
                raw=np.zeros((len(primary.scale),len(limited)))
                raw[col]=limited.T
                x_direct=primary.whiten(raw).T
                x_reference=checker.whiten(col,limited)
                cut=int(np.min(col))
                x_reference= np.pad(x_reference,((0,0),(cut,0)))
                x_forward=forward_whiten(checker.lower,raw/primary.scale[:,None]).T
                scale=np.linalg.norm(x_direct,axis=1)
                probes[str(nr)]={
                    "rows":len(limited),"direct_vs_independent_factor_action_relative":float(np.max(
                        np.linalg.norm(x_direct-x_reference,axis=1)/scale)),
                    "trsm_vs_explicit_forward_relative":float(np.max(
                        np.linalg.norm(x_reference-x_forward,axis=1)/scale))}
            yield col,a,b
    if compare_contractions:
        from tdcii_v193_step065_direct import direct_tensor
        from tdcii_v193_step065_physical import rng
        scoped = cfg["physical_runner"]
        old_rng = rng(scoped["tail_projection_root"], scoped["root_roles"]["diagnostic_projection"])
        directions = old_rng.standard_normal((24,len(primary.scale)))
        directions /= np.linalg.norm(directions,axis=1,keepdims=True)
        direct = direct_tensor(primary,batches,axes,models,directions,candidate_names=model_names)
    else:
        for _ in batches():
            pass
    if not visited.all():
        raise ValueError("Incomplete source replay")
    result=checker.finish()
    if require_coordinate:
        comparison=checker.coordinate_summary(axes,models,model_names)
        result["coordinates"]=comparison
    if compare_contractions:
        callbacks=runpy.run_path(str(Path(__file__).with_name("run-tdcii-v193-step065a-numerics.py")))
        guarded,error=callbacks["guarded_coordinates"](direct["tensor"],comparison,1e-10)
        result["primary_and_reference"]={"guarded_endpoints":guarded,
            "maximum_positive_term_relative_error":error,
            "primary_all_source_H":direct["tensor"]["physical"]["total_atom_mass"],
            "historical_diagnostic_projection_replayed":True}
    result["source_bank_sha256"]=digest(source/"source-bank.json")
    result["archived_source_bank_sha256"]=digest(RESULTS/"v193-step063/source-bank.json")
    result["center"]=case["id"]
    result["archived_H"]=old["windows"]["f395-0"]["tensor"]["physical"]["total_atom_mass"]
    result["relative_error_to_historical_H"]=abs(result["all_source_independent_H"]-result["archived_H"])/result["archived_H"]
    result["probes"]=probes
    result["provisional_diagnostic_only"] = True
    result["counts_toward_formal_repair"] = False
    result["signed_endpoints_registered"] = False
    result["new_observation_draws"] = 0
    result["wall_seconds"]=perf_counter()-start
    result["runner_sha256"]=digest(Path(__file__))
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",type=Path,required=True)
    ap.add_argument("--ordinal",type=int,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--coordinates",action="store_true")
    ap.add_argument("--compare-contractions",action="store_true")
    a=ap.parse_args()
    result=physical_case(a.source,a.ordinal,coordinate=a.coordinates,
                         compare_contractions=a.compare_contractions)
    with a.out.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
