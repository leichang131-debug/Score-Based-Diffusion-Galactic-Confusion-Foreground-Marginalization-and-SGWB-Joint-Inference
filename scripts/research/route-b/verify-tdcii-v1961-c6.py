#!/usr/bin/env python3
"""Independent C6.2a evidence verifier; only versioned development artifacts."""
import argparse
from fractions import Fraction as Q
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

PIN="2df8b659cc252fe1fa2e25f12e069ed101762271e4b491c9ed16a48de69fb3b6"
RES=Path("results/research/route-b")
ARCHIVE=RES/"v196-first-parallel/cache"
CFG=Path("configs/research/route-b")
SRC=Path("scripts/research/route-b")
HERE=Path(__file__).resolve().parent


def check(ok,label):
    if not ok:
        raise ValueError(label)


def digest(p):
    with Path(p).open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def read(f):
    return json.loads(f.read_bytes())


def curve(f,l=17,r=18,h=1/512):
    return (Q(f(l))-2*Q(f(0))+Q(f(r)))/Q(h)**2


def check_archive():
    with TemporaryDirectory() as t:
        out=Path(t)/"receipt.json"
        cfg=CFG/"v196-first-parallel"
        subprocess.run([sys.executable,"-B",str(SRC/"verify-tdcii-v196-c6-1-exact-cache.py"),
            "--protocol",str(cfg/"cache-protocol.json"),"--parent",str(cfg/"protocol.json"),
            "--raw",str(ARCHIVE/"raw"),"--runner",str(SRC/"run-tdcii-v196-c6-1-exact-cache.py"),
            "--out",str(out)],check=True)
        check(digest(out)==digest(ARCHIVE/"verification.json"),"Archive disagreement")
        q=read(out)
        return {k:q[k] for k in ("preserved_D_bank_coverage","strict_direct_LU_max_pair_disagreement_nat",
            "historical_far_21_25","historical_D_curvature_worst","B_conditional_same_bank",
            "native_algebra_original","numerical_cache_coordinate_repair_pass","legacy_cache_independent_white")}


def numeric(x,shape):
    a=np.asarray(x)
    check(a.shape==shape and np.isfinite(a).all(),"Shape/nonfinite")
    return a


def pressure(stress,rows,limits):
    out={}
    check([r["node"] for r in stress["rows"]]==[19,25] and stress["kernel_check"]["passed"],"Pressure denominator")
    for r in stress["rows"]:
        i=r["node"]
        ref=rows[i]["reference"]
        check(r["white_reference_sha256"]==ref["white_sha256"],"Reference white")
        check(r["algebra"]["original"]==rows[i]["original_chart_algebra"],"Original algebra")
        check(set(r["algebra"]["candidate"])==set(r["algebra"]["original"]),"Algebra terms")
        alg=numeric(list(r["algebra"]["candidate"].values()),(6,))
        dot=numeric([q["relative"] for q in r["compensated"].values()],(4,4))
        d=numeric(r['D'],(66,))
        b=numeric(r['B'],(2,66))
        rho=numeric(r["rho"],(2,66))
        check(np.array_equal(b,rho+d),"Ratio identity")
        quad=numeric(r["quad"],(66,))
        check(max(abs(1580*np.log(6.)-.5*(4740*np.log(2*np.pi)+r["logdet"]+quad)-d))<1e-9,"Density")
        err=dict(D=abs(d-ref["D"]),B=abs(b-ref["B"]).max(axis=0),
                 ratio=abs(rho-ref["rho"]).max(axis=0),
                 ratio_oracle=abs(rho-numeric(r["oracle"],(2,66))).max(axis=0))
        for key,v in err.items():
            check(np.array_equal(v,r["errors"][key]),"Reported gap")
        maxima={k:float(numeric(v,(66,)).max()) for k,v in r["errors"].items()}
        check(maxima==r["maxerr"] and all(min(v)>=0 for v in r["errors"].values()),"Per-column errors")
        gates=dict(native=max(alg)<=limits["algebra_relative_max"],
          original_action=dot.max()<=limits["algebra_relative_max"],
          white=maxima["white"]<=limits["white_relative_per_rhs"],
          projection=maxima["projected"]<=limits["projection_column_abs"],
          ratio=max(maxima["ratio"],maxima["ratio_oracle"])<=limits["ratio_absolute_nat_max"],
          density=max(maxima["D"],maxima["B"])<=limits["D_B_absolute_nat_max"])
        out[str(i)]=dict(max_native=float(max(alg)),max_true_compensated=float(dot.max()),
            columns=66,maxima=maxima,gates={k:bool(v) for k,v in gates.items()},passed=all(gates.values()))
    return out


def stencil(rows,point,centered,history,limits):
    with np.load(RES/"v193-step062/solver-witness.npz",allow_pickle=False) as w:
        base=w["f395-0__dense__relative_cholesky"]
        lu=w["f395-0__dense__relative_lu"]
        near=w["near"]
        steps=w["steps"]
    with np.load(RES/"p66-tdcii-lc54/curvature.npz",allow_pickle=False) as w:
        lc=w["full_stable_reference"]
        lc_center=w["full_near_relative"]
        check(np.array_equal(w["near_rows"],np.arange(19)),"LC rows")
    g=np.array([r['value']['D'] for r in rows])
    old_records=[]
    for j,d in enumerate(near):
        for k,((l,r),h) in enumerate(zip(d,steps,strict=True)):
            for m in range(64):
                b,ol,cr,u=[curve(lambda i:x[i,m],l,r,h) for x in (base,lc,g,lu)]
                v=(abs(ol-b)+abs(cr-b)+abs(u-b))/max(1,abs(b))
                old_records.append((v,j,k,m))
    vmax,j,k,m=max(old_records)
    check((j,k,m)==(2,2,37) and len(old_records)==576,"Historical pressure label")
    check(list(near[j,k])==[17,18] and steps[k]==1/512,"Stencils changed")
    values={name:curve(lambda i:a[i,m]) for name,a in
        (("lc54_archived",lc),("lc54_before_offset",lc_center),
         ("step062_archived",base),("step062_LU",lu),("v196_archived",g))}
    for i,q in point.items():
        check(np.array_equal(q['original']['density'],g[int(i)]) and
              np.array_equal(q['lu'],rows[int(i)]['independent_lu']['D']),"Replayed D or LU")
    for name in ["original","candidate","refined"]:
        values[name]=curve(lambda i:point[str(i)][name]["density"][m])
        values[name+"_scalar72"]=curve(lambda i:point[str(i)][name]["g37_reduction72"]["density"])
    values["current_absolute_lu"]=curve(lambda i:point[str(i)]["lu"][m])
    for label,case in centered.items():
        for q in case['nodes'].values():
            for key in ("relative_chol","relative_lu"):
                numeric(q[key],(66,))
        for key in ("relative_chol","relative_lu","g37_scalar72","g37_compensated_center_scalar72"):
            if key in case["nodes"]["17"]:
                def val(i):
                    if i==0:
                        return 0
                    v=case["nodes"][str(i)][key]
                    return v[m] if isinstance(v,list) else v
                values[label+"_"+key]=curve(val)
    b=values["step062_archived"]
    scale=max(1,abs(b))
    old=abs(values["lc54_archived"]-b)/scale
    lu_err=abs(values["step062_LU"]-b)/scale
    cap=Q(str(limits["scaled_curvature_max"]))
    budget={k:(abs(v-b)/scale+old+lu_err) for k,v in values.items()}
    check(vmax==budget["v196_archived"],"Signed stencil mismatch")
    check(values["original"]==values["v196_archived"],"Direct reconstruction")
    old_sha=read(RES/"p66-tdcii-lc54/physical.json")["dense_sha256"]
    step_sha=[v["sha256"] for v in read(RES/"v193-step062/covariance-bank.json")["nodes"]]
    counts={}
    for name,reference in (("lc54",old_sha),("v062",step_sha)):
        rec=history["nodes"][name]
        check(set(rec)=={"0","17","18"} and all(x['expected']==reference[int(i)] and
            x["match"]==(x["actual"]==x["expected"]) for i,x in rec.items()),"Historical identity")
        counts[name]=sum(q['match'] for q in rec.values())
    checks=dict(legacy_matrix_identity=sum(counts.values())==6,
                frozen_damped_direct=budget["candidate"]<=cap)
    return dict(stencils=576,max_original_history_budget=float(vmax),
        number_over_limit=sum(q[0]>cap for q in old_records),
        observation=m,direction=j,step=k,h=float(steps[k]),nodes=[17,0,18],
        matrix_matches_of_three=counts,curves={k:float(v) for k,v in values.items()},
        old_lc54_component=float(old),archived_lu_component=float(lu_err),
        remaining_for_cross_bank=float(cap-old-lu_err),
        archived_cross_bank=float(abs(values["original"]-b)/scale),
        damped_cross_bank=float(abs(values["candidate"]-b)/scale),
        candidate_budget=float(budget["candidate"]),
        centered_diagnostic_budget=float(budget["current_relative_chol"]),
        centered_current_cross_bank=float(abs(values["current_relative_chol"]-b)/scale),
        centered_current_lu_discrepancy=float(abs(values['current_relative_chol']-values['current_relative_lu'])/scale),
        lc54_offset_effect=float(abs(values['lc54_before_offset']-values['lc54_archived'])),
        controls=checks,passed=all(checks.values()))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ["protocol","evidence","out"]:
        ap.add_argument("--"+name,type=Path,required=True)
    a=ap.parse_args()
    check(digest(a.protocol)==PIN,"Child protocol")
    p=read(a.protocol)
    check(all(digest(k)==v for k,v in p["inputs_sha256"].items()),"Source drift")
    old=check_archive()
    files={}
    def get(n):
        files[n]=digest(a.evidence/n)
        return read(a.evidence/n)
    source=get("source.json")
    point=get("point-density.json")
    s=get("stress.json")
    h=get("history-identity.json")
    center=get("centered.json")
    for q,script in ((source,"prepare-tdcii-v1961-c6.py"),(point,"run-tdcii-v1961-c6-point.py"),
                      (s,"run-tdcii-v1961-c6-stress.py"),(h,"rebuild-tdcii-v1961-c6-history.py"),
                      (center,"run-tdcii-v1961-c6-curvature.py")):
        check(q["protocol"]==PIN and q.get("runner",q.get("implementation"))==digest(HERE/script),
              "Runner drift "+script)
    check(all(digest(k)==v for k,v in h["input_sha256"].items()) and h["source_count"]==218547
          and not h["held_draws_opened"] and center["history"]==files['history-identity.json'],"History input")
    rows=[json.loads(s) for s in (ARCHIVE/"raw/nodes.jsonl").read_text().splitlines()]
    check(source["bank"]==read(ARCHIVE/"verification.json")["scope"]["bank"] and
          source["dot_known_answer"]["passed"],"Bank and exact products")
    for i in p["stress"]+p["curvature_order"]:
        key=f"input-{i:02d}.json"
        v=get(key)
        check(v["source_sha256"]==files["source.json"] and v["node"]==i and
              v["white_sha256"]==rows[i]["reference"]["white_sha256"],"Node identity")
        if i in p["stress"]:
            check(s["rows"][p["stress"].index(i)]["input_sha256"]==files[key],"Pressure identity")
    pressure_rows=pressure(s,rows,p['limits'])
    history=stencil(rows,point["rows"],center["rows"],h,p['limits'])
    check(abs(history["max_original_history_budget"]-old["historical_D_curvature_worst"]["budget"])<1e-13,
          "Independent reconstruction")
    ok=all(v['passed'] for v in pressure_rows.values())
    result=dict(schema="v1961-c6-2a-v1",protocol_sha256=PIN,verifier_sha256=digest(__file__),
        inputs=files,pressure=pressure_rows,stress_passed=ok,history=history,legacy_reaudit=old,
        historical_curvature_passed=history["passed"],full_panel_eligible=ok and history["passed"],
        fresh_full_panel_started=False,c6_2a_admitted=False,passed=False,resources_approved=False,
        restrictions=p["restrictions"])
    with a.out.open("x") as out:
        json.dump(result,out,indent=2,allow_nan=False)
        out.write("\n")


if __name__=="__main__":
    main()
