#!/usr/bin/env python3
"""Recheck the G37 original/damped node densities before finite differences."""
import argparse
from decimal import Decimal, localcontext
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from tdcii_v193_step062_gaussian import DenseGaussian,independent_lu_logpdf


def digest(path):
    with Path(path).open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def check(ok,label):
    if not ok:
        raise ValueError(label)


def scalar(factor,z):
    with localcontext() as c:
        c.prec=72
        dec=lambda x:Decimal(float(x))
        jac=Decimal(1580)*Decimal(6).ln()
        common=Decimal(2370)*Decimal("6.28318530717958647692528676655900576839433879875021164194988918461563281257").ln()
        logscale=sum(dec(t).ln() for t in factor.scale)
        logdiag=sum(dec(t).ln() for t in factor.lower.diagonal())
        quad=sum(dec(w)**2 for w in z)
        return dict(logscale=str(logscale),logdiag=str(logdiag),quad=str(quad),
                    density=str(jac-common-logscale-logdiag-quad/2))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ("work","out","protocol"):
        ap.add_argument("--"+n,type=Path,required=True)
    a=ap.parse_args()
    protocol=digest(a.protocol)
    check(protocol=="2df8b659cc252fe1fa2e25f12e069ed101762271e4b491c9ed16a48de69fb3b6","Protocol")
    plan=json.loads(a.protocol.read_bytes())
    source=json.loads((a.out/"source.json").read_bytes())
    check(source["rhs"]==digest(a.work/"rhs.npy") and source["protocol"]==protocol,"Observations")
    rhs=np.load(a.work/"rhs.npy",allow_pickle=False)
    rows={}
    for i in plan["curvature_order"]:
        proof=json.loads((a.out/f"input-{i:02d}.json").read_bytes())
        check(proof["source_sha256"]==digest(a.out/"source.json") and
              all(digest(a.work/k)==v for k,v in proof["artifacts"].items()),"Node input")
        C,L,R=[np.load(a.work/f"{k}-{i:02d}.npy",allow_pickle=False)
               for k in ("cov","original","refined")]
        s=np.sqrt(C.diagonal())
        damped=L+plan["factor_fraction"]*(R-L)
        rows[i]={"lu":independent_lu_logpdf(C,rhs,raw_xyz_measure=True).tolist()}
        z0=DenseGaussian(L,s).whiten(rhs)
        for key,A in [("original",L),("candidate",damped),("refined",R)]:
            factor=DenseGaussian(A,s)
            z=factor.whiten(rhs)
            d=factor.logpdf(rhs,raw_xyz_measure=True)
            rows[i][key]=dict(density=d.tolist(),g37_reduction72=scalar(factor,z[:,37]),
                white_relative_max=float(max(np.linalg.norm(z-z0,axis=0)/np.linalg.norm(z0,axis=0))))
        print(i,rows[i]['candidate']['density'][37],flush=True)
        del C,L,R,damped,factor,A
    with (a.out/"point-density.json").open("x") as f:
        json.dump(dict(protocol=protocol,runner=digest(__file__),rows=rows),f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
