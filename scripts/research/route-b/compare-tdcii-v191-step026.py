#!/usr/bin/env python3
"""Compare a second source run with the frozen item 02.6 archive."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original",type=Path)
    parser.add_argument("replay",type=Path)
    parser.add_argument("--receipt",type=Path,required=True)
    args=parser.parse_args()
    one,two=args.original,args.replay
    if one.resolve()==two.resolve():
        raise ValueError("Independent output directories are required")
    r1,r2=[read(p/"verification.json") for p in (one,two)]
    for key in ("protocol_commit","protocol_sha256","code_sha256","disposition","sampling"):
        if r1[key]!=r2[key]:
            raise ValueError(f"Changed replay identity: {key}")
    for field,file in (("panel_sha256","panel.npz"),("fit_sha256","fit.npz"),("summary_sha256","summary.csv")):
        if any(sha(p/file)!=r[field] for p,r in ((one,r1),(two,r2))):
            raise ValueError(f"Archive digest changed: {file}")
    # The absolute term covers independently accumulated raw source roundoff,
    # including near-zero analytic closure quantities with no useful ratio.
    rtol,atol=1e-7,1e-12
    differences={}
    with np.load(one/"panel.npz",allow_pickle=False) as a,np.load(two/"panel.npz",allow_pickle=False) as b:
        if set(a.files)!=set(b.files):
            raise ValueError("Panel columns changed")
        for key in a.files:
            if a[key].dtype.kind in "fc":
                np.testing.assert_allclose(a[key],b[key],rtol=rtol,atol=atol,err_msg=key)
                differences[key]=float(np.max(np.abs(a[key]-b[key])))
            else:
                np.testing.assert_array_equal(a[key],b[key],err_msg=key)
    with (one/"summary.csv").open(newline="") as a,(two/"summary.csv").open(newline="") as b:
        rows_a,rows_b=csv.reader(a),csv.reader(b)
        np.testing.assert_array_equal(next(rows_a),next(rows_b))
        row_count=0
        for x,y in zip(rows_a,rows_b,strict=True):
            if x[:3]!=y[:3] or x[9:11]!=y[9:11]:
                raise ValueError(f"Changed summary counts or identity: {x[:2]}")
            for u,v in zip(x[3:9]+x[11:],y[3:9]+y[11:],strict=True):
                if u!=v:
                    # The E reference reproduces zero and tiny roundoff values.
                    # Use a separate absolute floor for its redundant RMSE ratio.
                    np.testing.assert_allclose(float(u),float(v),rtol=rtol,atol=atol)
            row_count+=1
    receipt=dict(status="pass",max_absolute_difference=differences,summary_rows=row_count,
                 tolerances=dict(rtol=rtol,atol=atol),
                 original_panel_sha256=sha(one/"panel.npz"),replayed_panel_sha256=sha(two/"panel.npz"),
                 verification_reproduced=True,resources=r2["resources"])
    args.receipt.write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
    print(f"PASS full source replay, {row_count} paired summaries and the 02.7 disposition")


if __name__=="__main__":
    main()
