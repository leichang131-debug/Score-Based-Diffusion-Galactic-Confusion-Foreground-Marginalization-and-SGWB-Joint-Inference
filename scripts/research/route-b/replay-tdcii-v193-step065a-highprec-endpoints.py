#!/usr/bin/env python3
"""Replay the two frozen coordinate pairs at each center in both stored charts."""

import argparse
from hashlib import file_digest
import json
import math
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular

from tdcii_v193_step062_gaussian import DenseGaussian
from tdcii_v193_step065_direct import matmul
from tdcii_v193_step065_reference import blocked_factor, gamma, norm_bound


CONFIG=Path("configs/research/route-b/v193-step065a")
RESULTS=Path("results/research/route-b/v193-step065a-rebuilt-equivalence")
SCRIPTS=Path("scripts/research/route-b")
FROZEN=CONFIG/"high-precision-recheck.json"
BANK=Path("data/processed/tdcii/v193-065a-rebuilt-reference")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def require(test, message):
    if not np.all(test):
        raise ValueError(message)


def up(x):
    return np.nextafter(x,np.inf)


def down(x):
    return np.nextafter(x,-np.inf)


def upper_norm(x):
    return norm_bound(x)[1]


def rays(a,b):
    return a,a+b,b,a-b


def square_range(value,error):
    lower=np.maximum(down(np.abs(value)-error),0.)
    upper=up(np.abs(value)+error)
    return np.maximum(down(lower**2),0.),up(upper**2)


def inverse(factor):
    """Outward left-inverse residual row vector relative to the stored factor."""
    dim=len(factor.scale)
    approx=solve_triangular(factor.lower,np.eye(dim),lower=True,check_finite=False)
    residual=matmul(approx,factor.lower)
    residual.flat[::dim+1]-=1.
    positive=matmul(np.abs(approx),np.abs(factor.lower))
    u=gamma(2*dim+2)
    error=up((u/(1.-u))*positive)
    by_row=up(upper_norm(residual)/(1.-gamma(1))+upper_norm(error))
    r=float(upper_norm(by_row))
    require(r<1.,"Stored factor inverse residual bound is not contractive")
    return approx,by_row,r


def scaled_rays(parts,scale,weight):
    a,b=(x/scale*weight for x in parts)
    return rays(a,b)


def input_rows(parts,scale,weight):
    a,b=(np.abs(x/scale*weight) for x in parts)
    return upper_norm(a),upper_norm(up(a+b)),upper_norm(b),upper_norm(up(a+b))


def project(scaled, inv, selected, columns, errors, raw_scale):
    """Enclose selected inverse actions and retain the observed full norm."""
    inverse_slice=np.ascontiguousarray(inv[:,columns].T)
    approximate=matmul(scaled,inverse_slice)
    tol=gamma(2*len(columns)+16)
    # Dot error includes source scaling and phase addition at their absolute scales.
    delta=up(tol*upper_norm(inverse_slice.ravel())*raw_scale)
    radius=up((upper_norm(approximate)+delta)/(1.-errors[1]))
    local=up(tol*raw_scale[:,None]*upper_norm(inv[np.ix_(selected,columns)])[None,:]
             +radius[:,None]*errors[0][selected][None,:])
    return approximate,radius,local


def positive_tensor_delta(radius,error):
    # (radius+error)^4 - radius^4 without subtraction near machine precision.
    gap=error*(4.*radius**3+6.*error*radius**2+4.*error**2*radius+error**3)
    return up(gap/(1.-gamma(18)))


def fsum_high(terms):
    return float(up(math.fsum(terms)))


def fsum_low(terms):
    return max(0.,float(down(math.fsum(terms))))


def check_scalar(a,b,plan,al,ah,bl,bh):
    have=al<=a<=ah and bl<=b<=bh
    require(have and a+b>0.,"Invalid selected coordinate interval")
    gap=max(0.,down(al-bh),down(bl-ah))
    necessary=max(0.,float(down(gap/up(ah+bh))))
    return {"value_A":a,"value_B":b,"observed_min_common_relative_enclosure":abs(a-b)/(a+b),
            "conditional_interval_A":[al,ah],"conditional_interval_B":[bl,bh],
            "conditional_certified_min_common_relative_enclosure":necessary,
            "conditional_difference_disproves_common_1e10":necessary>plan["propagation"]["total_relative_gate"]}


def setup(args):
    plan=read(FROZEN)
    require(plan["schema"]=="tdcii-v193-step065a-rebuilt-high-precision-v1","Wrong reference freeze")
    for path,sha in plan["pinned_files"].items():
        require(digest(Path(path))==sha,"Frozen artifact changed "+path)
    tag=f"a-{args.ordinal:03d}"
    require(tag in plan["centers"],"Unexpected center")
    helper=runpy.run_path(str(SCRIPTS/"verify-tdcii-v193-step065a-rebuild-canary.py"))
    eq=read(CONFIG/"rebuilt-equivalence.json")
    left,right=args.source,args.reference
    ma,ids,_=helper["inputs"](eq,left)
    mb,ids_b,_=helper["inputs"](eq,right)
    require(np.array_equal(ids,ids_b),"Original roster changed")
    parent=read(RESULTS/f"canary-{tag}.json")
    archived,_,_=helper["history"](args.ordinal)
    require(parent["A_manifest_sha256"]==digest(left/"source-bank.json")
            and parent["B_manifest_sha256"]==digest(right/"source-bank.json"),"Banks differ from original controls")
    ca,cb,_,weights=helper["assemble"](left,ma,right,mb,np.asarray(archived["center"]["theta"]),
                                       read(CONFIG/"protocol.json"))
    a=DenseGaussian.factor(ca)
    reference_base=DenseGaussian.factor(cb)
    b=DenseGaussian(blocked_factor(cb,reference_base.scale,block_size=160)[0],reference_base.scale)
    return plan,parent,a,b,weights,ma,mb,ids,tag


def evaluate(args):
    start=perf_counter()
    plan,parent,a,b,weights,ma,mb,ids,tag=setup(args)
    a_inv,a_row,a_guard=inverse(a)
    b_inv,b_row,b_guard=inverse(b)
    dims={key:tuple(parent["observed_all_coordinate_discrepancy"][key]["worst_coordinate"])
          for key in ("diagonal","strict_mixed")}
    selected=sorted(set(i for pair in dims.values() for i in pair))
    idx={u:i for i,u in enumerate(selected)}
    source_bound=[]
    chart_bound=[]
    terms={kind:[] for kind in dims}
    seen=np.zeros(len(ids),dtype=bool)
    ratio=a.scale/b.scale
    # Change of inverse charts measured in A's scaled input units. Bounds below
    # include scale division, multiply and subtraction errors in this expression.
    b_common=b_inv*ratio[None,:]
    transform=b_common-a_inv
    print(tag,"prepared",selected,flush=True)

    for number,(ra,rb) in enumerate(zip(ma["coefficient_files"],mb["coefficient_files"],strict=True)):
        with (
            np.load(args.source/ra["file"],allow_pickle=False) as av,
            np.load(args.reference/rb["file"],allow_pickle=False) as bv,
        ):
            columns,rows=(av[k] for k in ("columns","source_rows"))
            require(not seen[rows].any() and np.array_equal(ids[rows],av["source_ids"])
                    and all(np.array_equal(av[k],bv[k]) for k in ("columns","source_rows","source_ids")),
                    "Changed source topology")
            seen[rows]=True
            raw_a=av["cosine"],av["sine"]
            raw_b=bv["cosine"],bv["sine"]

        weight=math.sqrt(weights[ra["band_index"]])
        for k,(aa,bb,bb_common,nn_a,nn_b,nn_b_common,alpha) in enumerate(zip(
                scaled_rays(raw_a,a.scale[columns],weight),
                scaled_rays(raw_b,b.scale[columns],weight),
                scaled_rays(raw_b,a.scale[columns],weight),
                input_rows(raw_a,a.scale[columns],weight),
                input_rows(raw_b,b.scale[columns],weight),
                input_rows(raw_b,a.scale[columns],weight),(.25,.0625,.25,.0625),strict=True)):
            a_approx,a_r,ae=project(aa,a_inv,selected,columns,(a_row,a_guard),nn_a)
            b_approx,b_r,be=project(bb,b_inv,selected,columns,(b_row,b_guard),nn_b)

            u=gamma(2*len(columns)+22)
            # To bound the source leg without charging the A inverse residual for
            # unchanged inputs, apply its inverse to normalized B-A columns.
            if ra["sha256"]!=rb["sha256"]:
                dc,ds=((yy-xx)/a.scale[columns]*weight for xx,yy in zip(raw_a,raw_b,strict=True))
                difference=rays(dc,ds)[k]
                v=np.ascontiguousarray(a_inv[:,columns].T)
                error=u*upper_norm(v.ravel())*upper_norm(up(np.abs(dc)+np.abs(ds)))
                source_perturbation=up((upper_norm(matmul(difference,v))+error)/(1.-a_guard))
            else:
                source_perturbation=np.zeros_like(a_r)
            v=np.ascontiguousarray(transform[:,columns].T)
            raw_norm=upper_norm(v.ravel())
            a_size=upper_norm(a_inv[:,columns].ravel())
            b_size=upper_norm(b_common[:,columns].ravel())
            error=(u*raw_norm+gamma(10)*(a_size+b_size))*nn_b_common
            approximate_transform=upper_norm(matmul(bb_common,v))
            chart_perturbation=up((approximate_transform+error
                                   +b_guard*b_r+a_guard*up(a_r+source_perturbation))/(1.-gamma(10)))
            source_bound.append(fsum_high(alpha*positive_tensor_delta(a_r,source_perturbation)))
            chart_bound.append(fsum_high(alpha*positive_tensor_delta(up(a_r+source_perturbation),chart_perturbation)))
            a_points,b_points=a_approx[:,selected],b_approx[:,selected]
            al,ah=square_range(a_points,ae)
            bl,bh=square_range(b_points,be)
            for key,(i,j) in dims.items():
                ix,jx=idx[i],idx[j]
                def moment(point):
                    return math.fsum(alpha*(point[:,ix]*point[:,jx])**2)
                au=fsum_high(alpha*up(ah[:,ix]*ah[:,jx]))
                bu=fsum_high(alpha*up(bh[:,ix]*bh[:,jx]))
                ad=fsum_low(alpha*np.maximum(0.,down(al[:,ix]*al[:,jx])))
                bd=fsum_low(alpha*np.maximum(0.,down(bl[:,ix]*bl[:,jx])))
                terms[key].append((moment(a_points),moment(b_points),ad,au,bd,bu))
        if (number+1)%180==0:
            print(tag,number+1,"/720",flush=True)

    require(seen.all() and len(source_bound)==4*720,"Incomplete anchor source walk")
    source_F=fsum_high(source_bound)
    whiten_F=fsum_high(chart_bound)
    details={}
    for key,pieces in terms.items():
        a,b,al,ah,bl,bh=map(list,zip(*pieces,strict=True))
        gate=check_scalar(math.fsum(a),math.fsum(b),plan,
                          fsum_low(al),fsum_high(ah),fsum_low(bl),fsum_high(bh))
        details[key]={"entry":dims[key],**gate}
    propagated={}
    budget=plan["propagation"]["additive_forward_budget"]
    for name,ends in parent["candidate_endpoints"].items():
        propagated[name]={}
        for family,row in ends.items():
            positive=row["q"]+2.*row["c"]
            require(positive>0,"Invalid signed endpoint scale")
            coordinate_projection=math.sqrt(24.) if family=="direction" else 1.
            multiplier=2.*coordinate_projection*math.sqrt(row["q"])/positive
            f_source=float(up(multiplier*source_F))
            f_white=float(up(multiplier*whiten_F))
            propagated[name][family]={
                "source_leg_over_positive_scale":f_source,
                "white_chart_leg_over_positive_scale":f_white,
                "source_budget_met_conditionally":f_source<=budget["source_coefficients_at_endpoint"],
                "white_chart_budget_met_conditionally":f_white<=budget["covariance_and_whitening_at_endpoint"],
                "arithmetic_and_summation_for_model_q_and_c_certified":False,
            }
    return {"schema":"tdcii-v193-step065a-highprec-reconditioned-endpoints-v1",
            "protocol_sha256":digest(FROZEN),"prior_canary_sha256":digest(RESULTS/f"canary-{tag}.json"),
            "center":tag,"A_manifest_sha256":digest(args.source/"source-bank.json"),
            "B_manifest_sha256":digest(args.reference/"source-bank.json"),
            "batches":720,"sources":int(seen.sum()),"four_phase_atoms_per_source":4,
            "selected_coordinates":details,
            "conditional_source_leg_Frobenius_upper":source_F,
            "conditional_white_chart_leg_Frobenius_upper":whiten_F,
            "conditional_A_inverse_residual_upper_Frobenius":a_guard,
            "conditional_B_inverse_residual_upper_Frobenius":b_guard,
            "conditional_propagated_endpoints":propagated,
            "conditional_scope":"Envelope over the exact decoded binary64 source coefficients and exact stored factors under ordinary grade-school dot roundoff, including source scaling, inverse residual and arithmetic guards. This does not bound coefficient production or covariance matrix and Cholesky factor construction.",
            "end_to_end_upper_bound_certified":False,"formal_52_started":False,
            "original_sha256_gate_passed":False,"new_observation_draws":0,
            "held_out_physical_confirmation_opened":False,"sealed_streams":plan["sealed_streams"],
            "legacy_sampling":plan["legacy_sampling"],"runner_sha256":digest(Path(__file__)),
            "wall_seconds":perf_counter()-start}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=BANK/"path-a")
    p.add_argument("--reference",type=Path,default=BANK/"path-b")
    p.add_argument("--ordinal",required=True,type=int)
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    require(not args.out.exists(),"Existing receipt")
    r=evaluate(args)
    with args.out.open("x") as f:
        json.dump(r,f,indent=2,allow_nan=False)
        f.write("\n")
    print(f"{r['center']} completed in {r['wall_seconds']:.1f} s",flush=True)


if __name__=="__main__":
    main()
