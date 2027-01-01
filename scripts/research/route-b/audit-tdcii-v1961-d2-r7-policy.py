"""Recheck input-only classification stability on the already opened R7 data."""
import argparse
import gzip
import json
from pathlib import Path
import runpy

import numpy as np

from tdcii_v194_d2_r2_common import digest, read_json, require, write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,required=True)
    parser.add_argument("--evidence",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    script=Path(__file__).resolve().parent/"run-tdcii-v1961-d2-round7.py"
    runner=runpy.run_path(str(script))
    cfg,p=runner["read_inputs"](args)
    receipt=read_json(args.evidence/"decision.json")
    require(receipt["protocol"]==digest(args.protocol) and receipt["development_opened"],"Unopened development")
    data=args.evidence/"development.json.gz"
    require(digest(data)==receipt["files"][data.name],"Altered development")
    binding=read_json(args.evidence/"execution-lock.json")
    require(binding["runner"]==digest(script),"Different source")
    with gzip.open(data,"rt") as f:
        records=json.load(f)["families"]
    src=runner["R5"]["sources"]()
    archived=runner["FIXTURE"]["archived_episode"]
    rows=[]
    max_ratio=0.
    for family,group in records.items():
        for r in group:
            panel=archived(src["r3"],src["r2"],src["old"],cfg,family,r,{})
            g=panel.gram.numpy()
            mask=panel.masks["weak"]
            weak_gram=g[np.ix_(mask,mask)]
            n=cfg["training"]["fit_centers_per_episode"]
            whole=panel.truth[:n].reshape(n,-1).numpy()
            label=whole[:,mask]
            mass=np.asarray(panel.mass[:n])
            split=float((g[np.ix_(mask,~mask)]**2).max(initial=0.))
            require(split==0.,"Out-of-support classification")
            q=1./weak_gram.sum(axis=1)
            # h = q^T b = <sum_i q_i w_i^⊗4,T>. Its tensor functional
            # has norm sqrt(q^T G q), rather than the plain label-space norm.
            h=float((label@q).mean())
            functional=float(np.sqrt(q@weak_gram@q))
            # Sum of positive masses upper bounds every fitted tensor norm.
            # Take an outward guard on the larger whole-tensor norm budget.
            trace=float(mass.sum(axis=1).max())
            tau=max(1e-9,1e-4*np.nextafter(trace,np.inf))
            rad=np.nextafter(tau*cfg["gram"]["weak_relative_radius"],np.inf)
            margin=float(np.nextafter(rad*functional,np.inf))
            require(abs(h-r["calibration"]["balanced"]["blocks"]["weak"]["fit_H"])<=1e-13*max(1e-12,h),
                    "Archived classification changed")
            is_null=not np.any(mass[:,mask])
            require(is_null==(h==0.)==(family in ("strong","exact_zero")),"Wrong exact synthetic null class")
            cutoff=p["loss"]["lowest_fit_H_cutoff"]
            if not is_null:
                available=min(h,abs(h-cutoff))
                require(margin<available,"Classification uncertainty intersects zero or cutoff")
                max_ratio=max(max_ratio,margin/available)
            rows.append(dict(family=family,unit=r["episode_id"],panel=panel.fingerprint,H=h,
                H_radius=float(margin),certified_synthetic_null=bool(is_null),boost=bool(0<h<cutoff),
                functional_norm=functional))
    output=dict(protocol=digest(args.protocol),development_sha256=digest(data),implementation=digest(__file__),
                rows=rows,pass_count=len(rows),max_ratio_of_nonzero_or_cutoff_margin=float(max_ratio),
                scope="Frozen synthetic exact source roster only; no claims about a physical null mask.")
    require(len(rows)==90,"Changed sample roster")
    write_json(args.out,output)


if __name__=="__main__":
    main()
