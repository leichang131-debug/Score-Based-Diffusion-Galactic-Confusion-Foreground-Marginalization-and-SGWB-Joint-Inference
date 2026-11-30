#!/usr/bin/env python3
"""Resolve the fixed-00 A-original peak-frequency seed discrepancy by partitioning its prior."""

import argparse
import importlib
import json
from pathlib import Path
import numpy as np

from pilot_inputs import digest, read_json, require

AUDIT = importlib.import_module("run-p3-6-audit-refit")
SUMMARY = importlib.import_module("summarize-p3-6-injections")
MERGE = importlib.import_module("merge-p3-5-e3-stratified")
RUN, FIT = AUDIT.RUN, AUDIT.FIT
CONFIG = AUDIT.CONFIG.with_name("p3.6-fixed00-partition.json")


def merge(out, cfg):
    handoff_path = FIT.ROUTE / "p3.1-experiment-matrix/verification.json"
    names = read_json(handoff_path)["parameter_order"]
    config_sha = digest(CONFIG)
    rows = []
    for parent in (0, 1):
        records = [read_json(out/f"seed{parent}-{side}/summary.json") for side in ("below","above")]
        require(all(r["partition_config_sha256"] == config_sha for r in records), "Changed partition setting")
        require(records[0]["observation_csd_sha256_complex128_le"] == records[1]["observation_csd_sha256_complex128_le"],
                "Observation changed between partitions")
        mass = np.asarray([r["prior_mass"] for r in records])
        np.testing.assert_allclose(mass.sum(),1,atol=1e-15,rtol=0)
        logz, probs = MERGE.evidence_weights(mass,np.array([r["log_evidence"] for r in records]))
        arrays = []
        for i, side in enumerate(("below","above")):
            path = out/f"seed{parent}-{side}/samples.npz"
            SUMMARY.ARCHIVES.check_sample_archive(path,records[i])
            arrays.append(FIT.read_npz(path))
        samples = np.concatenate([x["samples"] for x in arrays])
        weights = np.concatenate([p*x["weights"]/x["weights"].sum() for p,x in zip(probs,arrays,strict=True)])
        weights /= weights.sum()
        path = out/f"seed{parent}-weighted.npz"
        np.savez_compressed(path,samples=samples,weights=weights,parameter_names=names,
                            log_likelihood=np.concatenate([x["log_likelihood"] for x in arrays]))
        rows.append({
            "source":"prior_partition_recombination","log_evidence":logz,
            "log_evidence_error_linearized":float(np.linalg.norm(probs*np.asarray([r["log_evidence_error"] for r in records]))),
            "weighted_posterior_ess":float(1/np.sum(weights**2)),
            "posterior_region_weights":probs.tolist(),
            "quantiles_q16_q50_q84":{key:FIT.weighted_quantiles(x,weights).tolist()
                                     for key,x in zip(names,samples.T,strict=True)},
            "samples_sha256":digest(path),
        })
    gate=read_json(FIT.CONFIG)["repeat_seed_gate"]
    check=FIT.compare_seeds(*rows,gate)
    payload={"config_sha256":config_sha,"implementation_sha256":digest(Path(__file__)),
             "observation":cfg["observation"],"method":cfg["method"],"runs":rows,**check}
    (out/"verification.json").write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")
    print("Partition seed verdict",check["pass"],check["maximum_median_shift"],check["maximum_endpoint_shift"],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--parent",type=int,choices=(0,1))
    mode.add_argument("--merge",action="store_true")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    out=args.output
    cfg=read_json(CONFIG)
    if args.merge:
        merge(out,cfg)
        return
    available,_=FIT.preflight(read_json(FIT.CONFIG),read_json(FIT.MATRIX))
    ref=AUDIT.PREVIOUS/"audited-observations/fixed-00"
    manifest=read_json(ref/"manifest.json")
    data_file=ref/"coefficients.npz"
    require(digest(data_file)==manifest["coefficient_archive_sha256"],"Observation changed")
    trial=manifest["fits"][cfg["method"]][args.parent]
    ref_file=ref/trial["label"]/"summary.json"
    require(digest(ref_file)==trial["summary_sha256"],"Reference summary changed")
    old=read_json(ref_file)
    csd=RUN.left_csd(FIT.read_npz(data_file)["P"])
    require(RUN.array_hash(csd)==old["observation_csd_sha256_complex128_le"],"Wrong observation CSD")
    packed={"frequency":available["frequency_hz"],"data/obs_csd_star":csd,
            **{f"tables/{k}":available[k] for k in ("response","acc_transfer","oms_transfer")}}
    evaluator=RUN.make_gaussian_loglike(packed,float(available["likelihood_factor"]),float(available["hubble_s_inv"]))
    entry=({"id":cfg["method"],"likelihood":"A-original"},cfg["observation"],evaluator,old["injection_loglike"],csd)
    p=available["parameter_names"].tolist().index(cfg["coordinate"])
    lo,hi=available["prior_bounds_code"][p]
    cut=cfg["cut"]
    require(lo<cut<hi and cfg["observation"]==old["observation_id"],"Invalid partition")
    sampler={**read_json(AUDIT.CONFIG)["sampler"],**cfg["sampler_overrides"]}
    settings={"sampler":sampler,"absolute_loglike_tolerance":read_json(FIT.CONFIG)["absolute_loglike_tolerance"]}
    out.mkdir(parents=True,exist_ok=True)
    for i,(side,limits) in enumerate((("below",(lo,cut)),("above",(cut,hi)))):
        bounds=available["prior_bounds_code"].copy()
        bounds[p]=limits
        seed=int(np.random.SeedSequence([old["seed"],36,i]).generate_state(1)[0])
        label=f"seed{args.parent}-{side}"
        row=FIT.run_fit(out,label,seed,{**available,"prior_bounds_code":bounds},entry,settings)
        row.update({"conditional_bounds":list(limits),"prior_mass":float((limits[1]-limits[0])/(hi-lo)),
                    "parent_seed":old["seed"],"region":side,"partition_config_sha256":digest(CONFIG)})
        (out/label/"summary.json").write_text(json.dumps(row,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
