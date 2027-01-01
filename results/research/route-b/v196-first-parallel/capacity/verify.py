#!/usr/bin/env python3
"""Verify saved fixed-basis witnesses without rerunning the nonlinear solver."""
import argparse
from decimal import Decimal as D, localcontext
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

ARITHMETIC_GUARD=D("1e-65")
CAP=D(".97")**4
ZERO=D(0)
ONE=D(1)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def json_read(path):
    return json.loads(path.read_text())


def vector(values):
    return [D.from_float(float(v)) for v in values]


def dot(a,b):
    return sum((u*v for u,v in zip(a,b,strict=True)),ZERO)


def rearrange_lower(row, b, br, g, gr, d, dr):
    """Lagrangian evaluated independently with Decimal directed final guards."""
    n=len(b)
    m=vector(row["tangent_certificate"]["tangent_candidate_box_only"][:-1])
    cap=D.from_float(row["tangent_certificate"]["solver_group_cap"])
    y=vector(row["tangent_certificate"]["linear_dual_y"])
    require(len(m)==n and len(y) in (n,n+2) and all(t<=0 for t in y), "Malformed dual certificate")
    p=vector(row["original_trace_interval"])
    f=row["trace_relative_tolerance"]
    midpoint=2*[ZERO]
    # Exact real feasible set embedded in the independently enlarged LP.
    gs=n//2
    y_rhs=cap*sum(y[gs:n],ZERO)
    if f is not None:
        fl=D.from_float(f)
        lower=p[0]*(1-fl)
        upper=p[1]*(1+fl)
        y_rhs+=y[-2]*(-lower) + y[-1]*upper
    fg=[a-bv for a,bv in zip((dot(v,m) for v in g),b,strict=True)]
    weights=[2*z for z in fg]
    diag=[dot(u,m) for u in gr]
    pivots=[]
    for j in range(n):
        aj=y[j]
        if f is not None:
            aj+=-(d[j]+dr[j])*y[-2] + (d[j]-dr[j])*y[-1]
        pivots.append(min(ZERO, weights[j]-aj)*cap)
    pi_dual=-cap*sum(y[:gs],ZERO)+cap*sum(y[gs:n],ZERO)
    box_shift=min(ZERO,-pi_dual)+sum(pivots,ZERO)
    pivot_f=dot(m,fg)-dot(m,b)
    val_r=dot(m,diag)+2*dot(m,br)
    tangent_r=sum(2*(diag[j]+br[j])*max(m[j],cap-m[j]) for j in range(n))
    bound=pivot_f-dot(weights,m)+y_rhs+box_shift-val_r-tangent_r-ARITHMETIC_GUARD
    require(D.from_float(row["lower"])<=bound,"Reported lower bound narrower than the independent dual computation")


def witness_checks(row,b,br,g,gr,d,dr):
    if row["upper"] is None:
        require(row["status"]=="upper_unresolved","Missing witness unexpectedly")
        return
    n=len(b)
    f=row["trace_relative_tolerance"]
    t0,t1=vector(row["original_trace_interval"])
    witnesses=row["strict_witnesses"]
    require(len(witnesses)==(2 if f==0 else 1),"Wrong trace witness count")
    for i,w in enumerate(witnesses):
        m=vector(w["m"])
        p=D.from_float(w["pi_group0"])
        caps=[CAP*p]*(n//2)+[CAP*(1-p)]*(n//2)
        require(0<=p<=1 and all(ZERO<=m0 <= limit-ARITHMETIC_GUARD or m0==0
                                for m0,limit in zip(m,caps,strict=True)), "Witness violates strict shared cap")
        q=dot(m,[dot(gj,m) for gj in g])-2*dot(b,m)
        q+=dot(m,[dot(gj,m) for gj in gr])+2*dot(br,m)
        require(D.from_float(w["upper"])>=q+ARITHMETIC_GUARD,"Witness objective upper bound too narrow")
        require(row["upper"]>=w["upper"],"Reported upper ignores one bracket")
        lo=dot(m,[x-y for x,y in zip(d,dr,strict=True)])
        hi=dot(m,[x+y for x,y in zip(d,dr,strict=True)])
        if f==0:
            require((hi <= t0-ARITHMETIC_GUARD) if not i else (lo >= t1+ARITHMETIC_GUARD),
                    "Trace witnesses do not bracket uncertainty")
        elif f is not None:
            f=D.from_float(f)
            require(lo >= t1*(1-f)+ARITHMETIC_GUARD and hi <= t0*(1+f)-ARITHMETIC_GUARD,
                    "Feasible trace interval too loose")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args=parser.parse_args()
    root=args.directory
    receipt=json_read(root/"reachability.json")
    out=[]
    with localcontext() as ctx:
        ctx.prec=92
        for centre,control in receipt["controls"].items():
            a=root/f"{centre}-labels.npz"
            require(digest(a)==control["label_receipt"]["npz_sha256"],"Changed label arrays")
            with np.load(a,allow_pickle=False) as z:
                b, ar, wh, d, dr=[vector(z[name]) for name in ("label","arithmetic_radius","whitening_radius",
                                                               "trace","trace_radius")]
                gr=[vector(x) for x in z["gram_radius"]]
                g=[vector(x) for x in z["gram"]]
            br=vector(np.nextafter([float(x+y) for x,y in zip(ar,wh,strict=True)],np.inf))
            for row in control["trace_bands"]:
                if row["status"]=="infeasible_by_group_cap":
                    n=len(b)//2
                    weights=[x+y for x,y in zip(d,dr,strict=True)]
                    max_trace=CAP*max(sum(weights[:n],ZERO),sum(weights[n:],ZERO))
                    want=D.from_float(row["original_trace_interval"][0])*(1-D.from_float(row["trace_relative_tolerance"]))
                    require(want>=max_trace+ARITHMETIC_GUARD,"Strict trace infeasibility unproven")
                else:
                    rearrange_lower(row,b,br,g,gr,d,dr)
                    witness_checks(row,b,br,g,gr,d,dr)
                out.append({"centre":centre,"trace_relative_tolerance":row["trace_relative_tolerance"],
                            "verified":row["status"]})
    print(json.dumps({"rows_verified":len(out),"checks":out,"implementation_sha256":digest(Path(__file__)),
                      "result_sha256":digest(root/"reachability.json")},indent=2))


if __name__=="__main__":
    main()
