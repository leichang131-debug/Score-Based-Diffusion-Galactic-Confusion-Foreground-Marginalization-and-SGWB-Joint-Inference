#!/usr/bin/env python3
"""Re-evaluate fixed coordinate pairs for both repaired 4,740D banks."""

import argparse
from ctypes import CDLL, POINTER, c_double, c_size_t
from fractions import Fraction
from hashlib import file_digest
import json
import math
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np

from tdcii_v193_step062_gaussian import DenseGaussian
from tdcii_v193_step065_direct import matmul
from tdcii_v193_step065_reference import blocked_factor, gamma, norm_bound


ROOT = Path("results/research/route-b")
SCRIPTS = Path("scripts/research/route-b")
CONFIG = Path("configs/research/route-b/v193-step065a")
PROTOCOL = CONFIG/"historical-common-bias.json"
BANK_PROTOCOL = CONFIG/"high-precision-delay-repair.json"
PRIOR = ROOT/"v193-step065a-precise-delay"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def up(value):
    return np.nextafter(value, np.inf)


def down(value):
    return np.nextafter(value, -np.inf)


def positive_sum_bounds(values):
    val = math.fsum(values)
    return max(0.,float(down(val))),float(up(val))


class CompensatedProduct:
    """Compiled Ogita–Rump–Oishi-style compensated inner product."""
    def __init__(self, path):
        self.library = CDLL(str(path.resolve()))
        self.function = self.library.tdcii_compensated_product
        pointer = POINTER(c_double)
        self.function.argtypes = [pointer,c_size_t,pointer,c_size_t,c_size_t,pointer,pointer,pointer]
        self.function.restype = None

    def __call__(self, left, right, offset=None):
        left = np.ascontiguousarray(left,dtype=np.float64)
        right = np.ascontiguousarray(right,dtype=np.float64)
        require(left.ndim==right.ndim==2 and left.shape[1]==right.shape[1],"Wrong dot shape")
        n,m = len(left),len(right)
        values,errors = (np.empty((n,m)) for _ in range(2))
        pointer = POINTER(c_double)
        as_ptr = lambda value: value.ctypes.data_as(pointer)
        bias = None if offset is None else np.ascontiguousarray(offset,dtype=np.float64)
        require(bias is None or bias.shape==(n,m),"Wrong dot bias shape")
        self.function(as_ptr(left),n,as_ptr(right),m,left.shape[1],
                      as_ptr(bias) if bias is not None else None,as_ptr(values),as_ptr(errors))
        require(np.isfinite(values).all() and np.isfinite(errors).all() and np.all(errors>=0),
                "Invalid compensated dot result")
        return values,errors


def known_answer(dot):
    left=np.asarray([[2.0**53,1.,2.0**53,1.3,-7.25],[-12.3,4.56,5.4,.1,-100.1]])
    right=np.asarray([[1.,3.,-1.,.31,.25],[.11,.001,3.14,-.9,1.3]])
    offset=np.asarray([[1.1,-1.3],[2.54,-.07]])
    value,error=dot(left,right,offset)
    maximum=Fraction(0)
    for i,x in enumerate(left):
        for j,y in enumerate(right):
            exact=Fraction(float(offset[i,j]))+sum(Fraction(float(a))*Fraction(float(b)) for a,b in zip(x,y,strict=True))
            distance=abs(exact-Fraction(float(value[i,j])))
            require(distance<=Fraction(float(error[i,j])),"Compensated known-answer bound failed")
            maximum=max(distance,maximum)
    return {"known_answer_comparisons":value.size,"max_absolute_error":float(maximum),"passed":True}


def selected_residual(factor, inv, chosen, dot):
    selected=np.asarray(chosen)
    bias=np.zeros((len(selected),len(factor.scale)),dtype=np.float64)
    bias[np.arange(len(selected)),selected]=-1.
    residual,arith=dot(inv[selected],factor.lower.T,bias)
    return norm_bound(up(np.abs(residual)+arith))[1]


def normalized_quadrature(raw, scale, weight):
    value=raw/scale[None,:]*weight
    ga=gamma(2)
    return value,up(np.abs(value)*(ga/(1-ga)))


def phase(a,ae,b,be,sign):
    v=a+sign*b
    ga=gamma(1)
    return v,up(up(ae+be)+up(np.abs(v)*(ga/(1-ga))))


def selected_white_bounds(ray,ray_error,columns,inv,chosen,row_residual,global_residual,dot):
    inv_selected=np.ascontiguousarray(inv[np.ix_(chosen,columns)])
    value,rounding=dot(ray,inv_selected)
    # Bound scaling/phase error and the full solution norm using the finite support.
    local=up(matmul(ray_error,np.abs(inv_selected).T)/(1-gamma(2*len(columns)+2)))
    support=norm_bound(inv[:,columns].ravel())[1]
    raw_norm=norm_bound(up(np.abs(ray)+ray_error))[1]
    radius=up(up(support*raw_norm)/down(1-global_residual))
    error=up(up(rounding+local)+up(radius[:,None]*row_residual[None,:]))
    magnitude=np.abs(value)
    lo=np.maximum(0.,down(magnitude-error))
    hi=up(magnitude+error)
    return value,np.maximum(0.,down(lo**2)),up(hi**2)


def atom_bounds(center,lower,upper,i,j,weight):
    lo=positive_sum_bounds(np.maximum(0.,down(lower[:,i]*lower[:,j]))*weight)[0]
    hi=positive_sum_bounds(up(upper[:,i]*upper[:,j])*weight)[1]
    estimate=math.fsum(weight*np.square(center[:,i]*center[:,j]))
    return estimate,lo,hi


def coordinate_receipt(rows,indices):
    estimate=math.fsum(r[0] for r in rows)
    lo=positive_sum_bounds(r[1] for r in rows)[0]
    hi=positive_sum_bounds(r[2] for r in rows)[1]
    require(lo<=estimate<=hi and lo>=0,"Noncontaining coordinate enclosure")
    return {"entry":indices,"estimate":estimate,"lo":lo,"hi":hi}


def replay_side(bank,records,ids,factor,weights,selected,targets,dot,inverse):
    inv,grade_rows,grade_global=inverse(factor)
    row_residual=selected_residual(factor,inv,selected,dot)
    pos={idx:i for i,idx in enumerate(selected)}
    seen=np.zeros(len(ids),dtype=bool)
    terms={family:[] for family in targets}
    for item in records["coefficient_files"]:
        with np.load(bank/item["file"],allow_pickle=False) as payload:
            rows,columns=payload["source_rows"],payload["columns"]
            require(len(rows)==item["count"] and len(np.unique(rows))==len(rows)
                    and np.all(rows>=0) and np.all(rows<len(ids))
                    and not seen[rows].any() and np.array_equal(payload["source_ids"],ids[rows]),
                    "Frozen source rows changed")
            require(len(np.unique(columns))==len(columns) and np.all(columns>=0)
                    and np.all(columns<len(factor.scale)),"Invalid physical support")
            seen[rows]=True
            weight=math.sqrt(weights[item["band_index"]])
            c,ce=normalized_quadrature(payload["cosine"],factor.scale[columns],weight)
            s,se=normalized_quadrature(payload["sine"],factor.scale[columns],weight)
        plus,pe=phase(c,ce,s,se,1)
        minus,me=phase(c,ce,s,se,-1)
        for ray,error,alpha in ((c,ce,.25),(plus,pe,.0625),(s,se,.25),(minus,me,.0625)):
            values=selected_white_bounds(ray,error,columns,inv,selected,row_residual,grade_global,dot)
            for family,(i,j) in targets.items():
                terms[family].append(atom_bounds(*values,pos[i],pos[j],alpha))
    require(seen.all() and all(len(rows)==2880 for rows in terms.values()),"Incomplete phase/source denominator")
    return {"coordinates":{fam:coordinate_receipt(items,targets[fam]) for fam,items in terms.items()},
            "source_count":int(seen.sum()),"batch_count":len(records["coefficient_files"]),
            "normalized_global_grade_school_inverse_residual":float(grade_global),
            "selected_grade_school_inverse_residual_upper":grade_rows[selected].tolist(),
            "selected_compensated_inverse_residual_upper":row_residual.tolist()}


def paired_intervals(a,b,threshold):
    diff=abs(a["estimate"]-b["estimate"])
    den=a["estimate"]+b["estimate"]
    gap=max(0.,float(down(a["lo"]-b["hi"])),float(down(b["lo"]-a["hi"])))
    lower=max(0.,float(down(gap/up(a["hi"]+b["hi"]))))
    return {"observed_min_common_relative":diff/den if den>0 else 0.,
            "conditional_lower_common_relative":lower,
            "conditional_common_gate_refuted":lower>threshold}


def run(args):
    start=perf_counter()
    data=read(args.protocol)
    require(data["schema"]=="tdcii-v193-step065a-historical-common-bias-v1"
            and data["new_observation_draws"]==0 and not data["held_out_physical_confirmation_opened"],
            "Original held-out restriction changed")
    require(args.center in data["centers"],"Center missing from preregistration")
    for filename,hexdigest in data["pinned_files"].items():
        require(digest(Path(filename))==hexdigest,f"Frozen path changed: {filename}")
    dot=CompensatedProduct(args.dot_library)
    control=known_answer(dot)
    prior_path=PRIOR/f"canary-{args.center}.json"
    require(digest(prior_path)==data["pinned_files"][prior_path.as_posix()], "Changed coordinate registration")
    prior=read(prior_path)
    require(digest(BANK_PROTOCOL)==data["parent_delay_protocol_sha256"] and
            all(digest(bank/"source-bank.json")==data["frozen_bank_manifests"][side]
                for bank,side in ((args.left,"a"),(args.right,"b"))), "Changed source bank provenance")
    targets={k:prior["observed_all_coordinate_discrepancy"][k]["worst_coordinate"]
             for k in ("diagonal","strict_mixed")}
    selected=sorted(set(idx for pair in targets.values() for idx in pair))
    helper=runpy.run_path(str(SCRIPTS/"verify-tdcii-v193-step065a-rebuild-canary.py"))
    previous=runpy.run_path(str(SCRIPTS/"replay-tdcii-v193-step065a-highprec-endpoints.py"))
    eq=read(CONFIG/"rebuilt-equivalence.json")
    a,a_ids,a_orig=helper["inputs"](eq,args.left)
    b,b_ids,b_orig=helper["inputs"](eq,args.right)
    require(np.array_equal(a_ids,b_ids),"Same original source list required")
    require(a_orig==b_orig=={"moments":3,"coefficient_files":606},"Changed exact-custody count")
    require(a["stable_response_protocol_sha256"]==b["stable_response_protocol_sha256"]==digest(BANK_PROTOCOL)
            and a["stable_response_copy"]=="A" and b["stable_response_copy"]=="B",
            "Wrong stable geometry/protocol")
    old,_,_=helper["history"](int(args.center.split("-")[1]))
    ca,cb,delta,weights=helper["assemble"](args.left,a,args.right,b,np.asarray(old["center"]["theta"]),
                                          read(CONFIG/"protocol.json"))
    a_factor=DenseGaussian.factor(ca)
    b_base=DenseGaussian.factor(cb)
    b_factor=DenseGaussian(blocked_factor(cb,b_base.scale,block_size=160)[0],b_base.scale)
    del ca,cb,delta,b_base
    result={}
    for label,base,records,ids,factor in (("A",args.left,a,a_ids,a_factor),("B",args.right,b,b_ids,b_factor)):
        result[label]=replay_side(base,records,ids,factor,weights,selected,targets,dot,previous["inverse"])
    threshold=data["validation"]["positive_scale_and_fallback"]["relative_gate"]
    require(threshold==1e-10,"Original gate changed")
    return {"schema":"tdcii-v193-step065a-historical-compensated-coordinate-v1",
            "center":args.center,"protocol_sha256":digest(args.protocol),
            "implementation_sha256":digest(Path(__file__)),"dot_library_sha256":digest(args.dot_library),
            "stable_source_banks":{"A":digest(args.left/"source-bank.json"),"B":digest(args.right/"source-bank.json")},
            "known_answer":control,"selected_coordinate_indices":selected,
            "prior_maximum_coordinate_registration_sha256":digest(prior_path),
            "complete_end_to_end_forward_error_bound":False,
            "coordinates":result,
            "conditional_pair_results":{k:paired_intervals(result["A"]["coordinates"][k],result["B"]["coordinates"][k],threshold)
                                        for k in targets},
            "conditional_scope":"Exact decoded coefficients, as-built triangular factors and scales, and represented square roots of band weights. IEEE round-to-nearest and normal-range inputs. Source production and covariance/factor construction uncertainties excluded.",
            "original_relative_gate":threshold,"absolute_forward_error_budget_certified":False,
            "formal_52_admitted":False,"original_sha256_gate_passed":False,
            "new_observation_draws":0,"sealed_streams":data["sealed_streams"],"legacy_sampling":data["legacy_sampling"],
            "wall_seconds":perf_counter()-start}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol",type=Path,default=PROTOCOL)
    p.add_argument("--left",type=Path)
    p.add_argument("--right",type=Path)
    p.add_argument("--center")
    p.add_argument("--out",type=Path)
    p.add_argument("--dot-library",type=Path,required=True)
    p.add_argument("--known-answer",action="store_true")
    args=p.parse_args()
    if args.known_answer:
        print(json.dumps(known_answer(CompensatedProduct(args.dot_library))))
    else:
        require(all(getattr(args,k) is not None for k in ("left","right","center","out")),"Incomplete command")
        require(not args.out.exists(),"Existing immutable result")
        result=run(args)
        with args.out.open("x") as stream:
            json.dump(result,stream,indent=2,allow_nan=False)
            stream.write("\n")
