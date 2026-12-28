#!/usr/bin/env python3
"""Localized forward envelopes for the original fourth-order endpoints."""

import argparse
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular

from tdcii_v193_step062_gaussian import DenseGaussian
from tdcii_v193_step065_direct import matmul
from tdcii_v193_step065_reference import blocked_factor

S = Path("scripts/research/route-b")
C = Path("configs/research/route-b/v193-step065a")
PLAN = C/"spatial-whitening-recheck.json"
HISTORICAL = C/"historical-common-bias.json"
OLD = runpy.run_path(str(S/"audit-tdcii-v193-step065a-cholesky-rounding.py"))
LOCAL = OLD["LOCAL"]
PART = OLD["PART"]
REF = OLD["REF"]
DIM = OLD["DIM"]
BUDGET = OLD["CHART_BUDGET"]
FAMILIES = OLD["FAMILIES"]
PHASES = LOCAL["PHASES"]
TINY = np.nextafter(0.,1.)
up, down, gamma, require, positive_sum, norm, frob = (
    LOCAL["up"],LOCAL["down"],PART["gamma"],LOCAL["require"],LOCAL["positive_sum"],LOCAL["norm"],PART["frob_upper"])
upper = PART["outward_nonnegative"]
abs_product = LOCAL["abs_product"]


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open("x") as output:
        json.dump(value, output, indent=2, allow_nan=False)
        output.write("\n")


def array_pin(values):
    return sha256(np.ascontiguousarray(values,dtype="<f8")).hexdigest()


def two_sum(a,b):
    s = a+b
    z = s-a
    return s, (a-(s-z))+(b-z)


def represented_sum(high, low, error, value):
    h,t = two_sum(high,value)
    l,d = two_sum(low,t)
    new_high,new_low = two_sum(h,l)
    return new_high,new_low,up(error+np.abs(d))


def triple_split(x):
    maximum=np.max(np.abs(x),axis=0)
    _,exponents=np.frexp(maximum)
    normalized=np.ldexp(x,-exponents)
    require(np.array_equal(np.ldexp(normalized,exponents),x),"Exponent shift lost input bits")
    high=np.ldexp(np.trunc(np.ldexp(normalized,20)),-20)
    rest=normalized-high
    middle=np.ldexp(np.trunc(np.ldexp(rest,40)),-40)
    low=rest-middle
    require(np.all((high==0.)|(np.abs(normalized)<=2*np.abs(high)))
            and np.all((middle==0.)|(np.abs(rest)<=2*np.abs(middle))), "Sterbenz ratio failed")
    return high,middle,low,exponents


def factor_product(lower):
    """Return an enclosure of exact L Lᵀ of decoded triangular entries."""
    n=len(lower)
    require(0<n and n*2**40<2**53,"High/middle fixed-point product may lose bits")
    h,m,l,s=triple_split(np.ascontiguousarray(lower.T))
    head=matmul(h.T,h)
    tail=np.zeros_like(head)
    radius=np.zeros_like(head)
    for a,b,mirror in ((h,m,True),(m,m,False),(h,l,True),(m,l,True),(l,l,False)):
        p=matmul(a.T,b)
        head,tail,radius=represented_sum(head,tail,radius,p)
        if mirror:
            head,tail,radius=represented_sum(head,tail,radius,p.T)
        if a is l or b is l:
            inner=abs_product(a.T,b)
            local=upper(gamma(2*n+4)*inner+64*n*TINY,6)
            radius=up(radius+(up(local+local.T) if mirror else local))
    exponents=s[:,None]+s[None,:]
    return pack_product(head,tail,radius,exponents)


def symmetrize(center, radius):
    width = .5*upper(np.abs(center)+np.abs(center.T), 2)
    return .5*(center+center.T), upper(.5*(radius+radius.T)+gamma(3)*width+16*TINY,8)


def pack_product(head, tail, radius, exponents):
    h, l = (np.ldexp(value, exponents) for value in (head, tail))
    r = up(np.ldexp(radius, exponents))
    require(all(np.isfinite(value).all() for value in (h, l, r))
            and np.array_equal(np.ldexp(h,-exponents),head)
            and np.array_equal(np.ldexp(l,-exponents),tail), "Split product exponent lost bits")
    return h,l,r


def inverse_residual(lower, inv):
    """Per-row enclosure of B L − I, with signed split products."""
    n=len(inv)
    h,m,l,s=triple_split(np.ascontiguousarray(inv.T))
    k,j,v,t=triple_split(lower)
    head=matmul(h.T,k)
    tail=np.zeros_like(head)
    radius=np.zeros_like(head)
    for a,b in ((h,j),(m,k),(m,j),(h,v),(m,v),(l,k),(l,j),(l,v)):
        p=matmul(a.T,b)
        head,tail,radius=represented_sum(head,tail,radius,p)
        if a is l or b is v:
            radius=up(radius+upper(gamma(2*n+4)*abs_product(a.T,b)+64*n*TINY,6))
    h,l,e=pack_product(head,tail,radius,s[:,None]+t[None,:])
    old_diagonal=h.diagonal().copy()
    new_diagonal, low_diagonal=two_sum(old_diagonal,-1.)
    h.flat[::n+1]=new_diagonal
    lost=np.zeros_like(e)
    lost.flat[::n+1]=np.abs(low_diagonal)
    p=upper(np.abs(h+l)+e+lost+gamma(4)*(np.abs(h)+np.abs(l))+16*TINY,8)
    rows=norm(p)
    total=frob(p)
    require(total<1.,"Inverse residual is not contractive")
    return rows,total


def congruence(inv, row_inverse, inverse_bound, signed, error):
    """Conservative entrywise enclosure of exact L⁻¹ E L⁻ᵀ."""
    n=len(inv)
    inv_abs=np.abs(inv)
    one=matmul(inv,signed)
    two=matmul(one,inv.T)
    # Signed products are built at binary64, with independent absolute dots.
    # Congruence simplification uses exact decoded operands and a subnormal guard.
    t1=abs_product(inv,signed)
    arithmetic=upper(gamma(2*n+4)*(abs_product(t1,inv.T)+abs_product(one,inv.T)),8)
    data=abs_product(abs_product(inv_abs,error),inv_abs.T)
    # Add an absolute underflow allowance before the second product as well.
    arithmetic=upper(arithmetic+16*n*TINY*(1+inv_abs.sum(axis=1)[None,:])+16*n*TINY,8)
    r=upper(arithmetic+data,5)
    two,r=symmetrize(two,r)
    eta=float(upper((frob(two)+frob(r))/down(1-inverse_bound)**2,16))
    correction=upper(eta*upper(row_inverse[:,None]+row_inverse[None,:]+row_inverse[:,None]*row_inverse[None,:],8),8)
    radius=upper(r+correction,4)
    require(0<=eta<1.,"Conditionally represented covariance is not certified positive")
    return two,radius,{"midpoint_frobenius":float(frob(two)),"certified_congruence_frobenius":eta,
                      "input_radius_after_congruence_frobenius":float(frob(data)),
                      "multiplication_radius_after_congruence_frobenius":float(frob(arithmetic)),
                      "entrywise_cholesky_congruence_radius_frobenius":float(frob(radius))}


def lower_half(matrix):
    part=np.tril(matrix).copy()
    part.flat[::len(matrix)+1]*=.5
    return part


def make_operator(inv, signed, error, eta):
    """Signed first-order whitening correction and a positive support map."""
    phi=-lower_half(signed)
    phi_error=lower_half(error)
    u=matmul(phi,inv)
    radius=upper(abs_product(phi_error,inv)+gamma(2*len(inv)+3)*abs_product(phi,inv)+32*len(inv)*TINY,8)
    # T=chol(I+G), X=T−I. The exact correction W=T⁻¹−I obeys
    # W + Φ(G) = Φ(XXᵀ) + X² T⁻¹. Bound the nonlinear remainder separately.
    lam=down(1.-eta)
    x=upper(up(math.sqrt(up(1.+eta)))*eta/lam,12)
    nonlinear=upper((1.+up(1./down(math.sqrt(lam))))*x*x,12)
    return u,radius,{"map_midpoint_frobenius":float(frob(u)),"map_interval_frobenius":float(frob(radius)),
                     "first_order_congruence_upper":float(upper(frob(phi)+frob(phi_error),5)),
                     "nonlinear_action_operator_upper":float(nonlinear)}


def row_action(rhs, rhs_rad, inv, inv_row_residual, inv_residual):
    n=rhs.shape[1]
    white=matmul(rhs,inv.T)
    white_raw_rad=upper(abs_product(rhs_rad,inv.T)+gamma(2*n+4)*abs_product(rhs,inv.T)+32*n*TINY,8)
    max_norm=upper((norm(white)+norm(white_raw_rad))/down(1.-inv_residual),10)
    radius=upper(white_raw_rad+max_norm[:,None]*inv_row_residual[None,:],8)
    return white,radius,max_norm


def delta_action(rhs,rhs_rad,u,u_rad,white_norm,error_white_raw,nonlinear,phi_norm):
    n=rhs.shape[1]
    delta=matmul(rhs,u.T)
    # Entrywise error from the signed approximate map, and thin radii for
    # mapping sparse right-hand sides with finite support.
    r0=upper(abs_product(rhs_rad,u.T)+gamma(2*n+4)*abs_product(rhs,u.T),8)
    r1=abs_product(upper(np.abs(rhs)+rhs_rad,5),u_rad.T)
    # W true vs first order Φ(G), as well as replacing B by L⁻¹.
    # The latter is bounded as ||Φ(G) R w||.
    r2=upper(white_norm*(nonlinear+phi_norm*error_white_raw),10)
    return delta,upper(r0+r1+r2[:,None]+32*n*TINY,10)


def projection_abs(v, rad, directions):
    p=np.abs(matmul(v,directions.T))
    error=upper(abs_product(rad,directions.T)+gamma(2*v.shape[1]+4)*abs_product(v,directions.T),8)
    return upper(p+error+32*v.shape[1]*TINY,5)


def weighted_norm(v,rad,axes_sq):
    p=upper(np.abs(v)+rad,5)
    return upper(np.sqrt(upper(matmul(p*p,axes_sq.T),2*v.shape[1]+8)),8)


def endpoint_row_bound(base,e_base,delta,e_delta,axes,probes,masses,geometry,alpha):
    p=projection_abs(base,e_base,axes)
    d=projection_abs(delta,e_delta,axes)
    f=positive_sum(LOCAL["positive_quartic_gap"](p,d),0)
    full=upper(matmul(masses,f[:,None])[:,0],2*len(axes)+6)
    p=projection_abs(base,e_base,probes)
    d=projection_abs(delta,e_delta,probes)
    g=positive_sum(LOCAL["positive_quartic_gap"](p,d),0)
    direct=upper(matmul(geometry["probe_model_upper"],g[:,None])[:,0],2*len(probes)+6)
    p=upper(np.abs(base)+e_base,4)
    d=upper(np.abs(delta)+e_delta,4)
    diag=positive_sum(LOCAL["positive_quartic_gap"](p,d),0)
    diag=upper(matmul(geometry["diag_model_upper"],diag[:,None])[:,0],2*base.shape[1]+6)
    p=weighted_norm(base,e_base,geometry["axes_sq"])
    d=weighted_norm(delta,e_delta,geometry["axes_sq"])
    f=positive_sum(LOCAL["positive_quartic_gap"](p,d),0)
    totals=upper(matmul(masses,f[:,None])[:,0],2*len(axes)+6)
    mixed=upper(.5*(totals+diag),5)
    return upper(alpha*np.stack((full,direct,diag,mixed),axis=1),4)


def normalization(parts, scales, weight):
    normal=[x/scales[None,:]*weight for x in parts]
    require(all(np.isfinite(q).all() for q in normal),"Nonfinite source scaling")
    return [(w,upper(gamma(6)*np.abs(w)+32*TINY,8)) for w in normal]


def source_endpoints(source,manifest,names,axes,probes,masses,q,scales,weights,
                     inv,inv_radius,inv_rows,maps,metrics):
    """Bound six hypotheses × four endpoint types, separately for both targets."""
    roster_path=source/manifest["source_ids_file"]["file"]
    require(digest(roster_path)==manifest["source_ids_file"]["sha256"],"Frozen source roster changed")
    ids=np.load(roster_path,allow_pickle=False)
    seen=np.zeros(len(ids),dtype=bool)
    geometry=LOCAL["model_geometry"](axes,probes,masses)
    sums={name:[] for name in maps}
    max_coordinate={name:0. for name in maps}
    for k,info in enumerate(manifest["coefficient_files"]):
        path=source/info["file"]
        require(digest(path)==info["sha256"],"Frozen coefficient bytes changed")
        with np.load(path,allow_pickle=False) as batch:
            rows,cols,c,s=(batch[name] for name in ("source_rows","columns","cosine","sine"))
            require(len(rows)==len(np.unique(rows))==len(batch["source_ids"])
                    and len(cols)==len(np.unique(cols)) and np.all((cols>=0)&(cols<len(scales)))
                    and np.all((rows>=0)&(rows<len(ids))) and not seen[rows].any()
                    and np.array_equal(ids[rows],batch["source_ids"]),"Frozen source support changed")
        seen[rows]=True
        part=normalization((c,s),scales[cols],math.sqrt(weights[info["band_index"]]))
        active={name:(u[:,cols],r[:,cols]) for name,(u,r) in maps.items()}
        v=inv[:,cols]
        for a,b,alpha in PHASES:
            rhs,rad=LOCAL["phase_value"](part,a,b)
            white,w_rad,w_norm=row_action(rhs,rad,v,inv_rows,inv_radius)
            for name,(u,r) in active.items():
                m=metrics[name]
                change,err=delta_action(rhs,rad,u,r,w_norm,inv_radius,
                                        m["nonlinear_action_operator_upper"],m["first_order_congruence_upper"])
                values=endpoint_row_bound(white,w_rad,change,err,axes,probes,masses,geometry,alpha)
                sums[name].append(values)
                max_coordinate[name]=max(max_coordinate[name],float(np.max(upper(np.abs(change)+err,5))))
        if (k+1)%180==0:
            print(k+1,"/720 source coefficient batches",flush=True)
    require(seen.all() and len(ids)==218547 and all(len(values)==2880 for values in sums.values()),
            "Incomplete source denominator")
    output={}
    for name,values in sums.items():
        scaled=upper(2*positive_sum(np.asarray(values),0)/q,10)
        output[name]={"maximum_per_source_whitening_coordinate_absolute_upper":max_coordinate[name],
                      "endpoints":{label:{fam:{"positive_q_lower":float(q[i,j]),
                        "conditional_whitening_upper_over_q_lower":float(scaled[i,j]),
                        "whitening_allocation_passed":bool(scaled[i,j]<=BUDGET)}
                        for j,fam in enumerate(FAMILIES)} for i,label in enumerate(names)}}
    return output


def known_answer(native):
    """Independent rational residual and multiprecision endpoint enclosure."""
    from fractions import Fraction as F
    import mpmath as mp
    controls=[]
    for width in (1.,4e-6):
        lower=np.asarray([[1.,0.,0.],[.3,width,0.],[-.125,.2,1.25]])
        scales=np.asarray([.3,.9,1.4])
        difference=np.asarray([[6.,-2.,3.],[-2.,5.,1.],[3.,1.,4.]])*1e-17
        rounded=lower@lower.T
        starts=rounded*(scales[:,None]*scales[None,:])
        h,l,e=factor_product(lower)
        for i in range(3):
            for j in range(3):
                exact=sum(F(float(x))*F(float(y)) for x,y in zip(lower[i],lower[j],strict=True))
                require(abs(exact-F(float(h[i,j]))-F(float(l[i,j])))<=F(float(e[i,j])),
                        "Independent rational factor product failed")
        denom=DenseGaussian(lower,scales)
        signed,rad=OLD["compensated_residual"](native,(starts,difference,np.zeros_like(starts)),
                                                denom,h,l,e)
        signed,rad=symmetrize(signed,rad)
        inv=solve_triangular(lower,np.eye(len(lower)),lower=True,check_finite=False)
        rows, r=inverse_residual(lower, inv)
        g,g_r,stats=congruence(inv,rows,r,signed,rad)
        u,u_r,op=make_operator(inv,g,g_r,stats["certified_congruence_frobenius"])
        rhs=np.asarray([[.7,1.3,.8],[-1.,.02,-.5]])
        rhs_r=np.zeros_like(rhs)
        w,w_r,size=row_action(rhs,rhs_r,inv,rows,r)
        change,change_r=delta_action(rhs,rhs_r,u,u_r,size,r,op["nonlinear_action_operator_upper"],
                                     op["first_order_congruence_upper"])
        axes=np.asarray([[1.,0.,0.],[.6,.8,0.]])
        probes=np.asarray([[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
        masses=np.asarray([[.25,.75],[.5,.2]])
        geom=LOCAL["model_geometry"](axes,probes,masses)
        local=endpoint_row_bound(w,w_r,change,change_r,axes,probes,masses,geom,.25)
        with mp.workdps(90):
            exact=mp.matrix([[ (mp.mpf(float(starts[i,j]))+mp.mpf(float(difference[i,j])))/
                              (mp.mpf(float(scales[i]))*mp.mpf(float(scales[j]))) for j in range(3)] for i in range(3)])
            target=mp.cholesky(exact)
            old=mp.matrix(lower.tolist())
            t_g=old**-1*(exact-old*old.T)*(old.T**-1)
            for i in range(3):
                for j in range(3):
                    require(abs(t_g[i,j]-mp.mpf(float(g[i,j])))<=mp.mpf(float(g_r[i,j])),
                            "Multiprecision inverse congruence escaped enclosure")
            cuts=[]
            for k,row in enumerate(rhs):
                b=mp.matrix(row.tolist())
                x=mp.lu_solve(old,b)
                y=mp.lu_solve(target,b)
                for j in range(3):
                    require(abs(x[j]-mp.mpf(float(w[k,j])))<=mp.mpf(float(w_r[k,j]))
                            and abs(y[j]-x[j]-mp.mpf(float(change[k,j])))<=mp.mpf(float(change_r[k,j])),
                            "Multiprecision vector escaped whitening enclosure")
                def contractions(vec, mass):
                    act=[mp.matrix(r.tolist()) for r in axes]
                    probe=[mp.matrix(r.tolist()) for r in probes]
                    mass=list(map(mp.mpf,mass.tolist()))
                    dot=lambda a,b: (a.T*b)[0]
                    full=sum(v*dot(row,vec)**4 for v,row in zip(mass,act,strict=True))
                    direction=sum(sum(v*dot(row,u)**4 for v,row in zip(mass,act,strict=True))
                                  *dot(u,vec)**4 for u in probe)
                    diagonal=sum(sum(v*row[i]**4 for v,row in zip(mass,act,strict=True))
                                 *vec[i]**4 for i in range(3))
                    mixed=sum(sum(v*row[i]**2*row[j]**2 for v,row in zip(mass,act,strict=True))
                              *vec[i]**2*vec[j]**2 for i in range(3) for j in range(i+1,3))
                    return full,direction,diagonal,mixed
                cuts.append([[abs(a-b)/4 for a,b in zip(contractions(x,m),contractions(y,m),strict=True)]
                             for m in masses])
            for m in range(len(masses)):
                for j in range(len(FAMILIES)):
                    require(sum(chunk[m][j] for chunk in cuts)<=mp.mpf(float(local[m,j])),
                            "Multiprecision model endpoint escaped local bound")
        controls.append({"balanced_factor_parameter":width,"exact_product_checks":9,
                         "congruence_checks":9,"whitened_component_checks":12,
                         "strict_endpoint_upper_checks":8,"multiprecision_dps":90})
    return {"passed":True,"synthetic_cases":controls}


def archived_inputs(args,reg,plan):
    dirs={"A":args.source,"B":args.reference}
    roots={"A":args.gram_a,"B":args.gram_b}
    prior=reg["pair"]=="prior-delay"
    selected=HISTORICAL if prior else PLAN
    expected_schema=("tdcii-v193-step065a-history-compensated-Gram-v1" if prior else
                     "tdcii-v193-step065a-spatial-compensated-Gram-v1")
    result={}
    for side in "AB":
        bank=dirs[side]/"source-bank.json"
        receipt_path=roots[side]/"receipt.json"
        manifest=read(bank)
        receipt=read(receipt_path)
        require(digest(bank)==reg["bank_manifest_sha256"][side]==receipt["bank_manifest_sha256"]
                and digest(receipt_path)==reg["gram_receipt_sha256"][side]
                and receipt["schema"]==expected_schema and receipt["label"]==side
                and receipt["registration_sha256"]==reg["gram_registration_sha256"]
                and receipt["protocol_sha256"]==digest(selected)
                and len(receipt["bands"])==len(manifest["moments"])==7
                and [x["band"] for x in receipt["bands"]]==list(range(7))
                and receipt["batches"]==720 and receipt["sources"]==218547
                and receipt["historical_sha_matches"]=={"moments":3,"coefficient_files":606}
                and not receipt["held_out_physical_confirmation_opened"],"Invalid Gram or manifest")
        result[side]=(dirs[side],roots[side],manifest,receipt)
    return result


def build_model(theta, history):
    frames=REF["load"](REF["FRAMES"])["f395-0__axis"]
    axes=frames.reshape(-1,frames.shape[-1])
    cfg=read(C/"protocol.json")
    names=[f"{a}-{s}" for a in cfg["method_arms"] for s in cfg["seeds"]]
    mod=runpy.run_path(str(S/"verify-tdcii-v193-step065-stress-tensor.py"))
    masses=np.array([mod["checkpoint_weights"](
        OLD["PREVIOUS"].parent/"v193-step064"/f"model-f395-0-{nm}.npz",theta,frames.shape[0]) for nm in names])
    require(np.all(masses>=0),"Nonnegative model weights required")
    key=cfg["physical_runner"]
    probes=LOCAL["rng"](key["tail_projection_root"],key["root_roles"]["diagnostic_projection"]
                       ).standard_normal((24,DIM))[:,np.arange(DIM)]
    probes=probes/np.linalg.norm(probes,axis=1,keepdims=True)
    require(LOCAL["array_sha"](probes)==history["custody"]["source_and_model_custody"][
        "independent_probe_sha256"]["f395-0"],"Frozen probes changed")
    geo=LOCAL["model_geometry"](axes,probes,masses)
    q=OLD["endpoint_q_lower"](geo,axes,probes,masses)
    return names,axes,probes,masses,q


def run_side(side,lib,args,center,input_row,stationary,weights,model):
    source,gram,manifest,receipt=input_row
    rounded=stationary.copy()
    high=stationary.copy()
    low,rad=np.zeros_like(high),np.zeros_like(high)
    for b,x in enumerate(receipt["bands"]):
        plane=source/manifest["moments"][b]["file"]
        bundle=gram/f"band-{b:02}.npy"
        require(digest(plane)==x["stored_plane_sha256"]==manifest["moments"][b]["sha256"]
                and digest(bundle)==x["bundle_sha256"],"Decoded stored or compensated Gram changed")
        rounded+=weights[b]*np.load(plane,mmap_mode="r")
        lib.tdcii_cov_dense_add(DIM*DIM,high,low,rad,*np.load(bundle,mmap_mode="r"),float(weights[b]))
    rounded=(rounded+rounded.T)*.5
    native=DenseGaussian.factor(rounded)
    factor=native if side=="A" else DenseGaussian(blocked_factor(rounded,native.scale,block_size=160)[0],native.scale)
    print(center,side,"building compensated factor closure",flush=True)
    factor_parts=factor_product(factor.lower)
    inv=solve_triangular(factor.lower,np.eye(DIM),lower=True,check_finite=False)
    inv_rows,inv_radius=inverse_residual(factor.lower,inv)
    maps={}
    metrics={}
    empty=np.zeros_like(rounded)
    for name,parts in (("factor_only",(rounded,empty,empty)),("combined",(high,low,rad))):
        r,e=OLD["compensated_residual"](lib,parts,factor,*factor_parts)
        center_r,radius=symmetrize(r,e)
        g,g_r,stats=congruence(inv,inv_rows,inv_radius,center_r,radius)
        u,ur,norms=make_operator(inv,g,g_r,stats["certified_congruence_frobenius"])
        maps[name]=(u,ur)
        metrics[name]={**stats,**norms}
        del r,e,center_r,radius,g,g_r
    accumulation=upper(frob((high-rounded)+low)+frob(rad),8)
    del high,low,rad,empty,rounded,factor_parts,native
    print(center,side,"compensated matrix bounds complete",flush=True)
    endpoints=source_endpoints(source,manifest,*model,factor.scale,weights,inv,inv_radius,inv_rows,maps,metrics)
    return {"bank_manifest_sha256":receipt["bank_manifest_sha256"],"gram_receipt_sha256":digest(gram/"receipt.json"),
            "factor_representation_sha256":array_pin(factor.lower),"scale_sha256":array_pin(factor.scale),
            "represented_inverse_residual_frobenius":float(inv_radius),
            "decoded_covariance_accumulation_absolute_frobenius_display_upper":float(accumulation),
            "matrix_enclosures":metrics,"local_endpoint_enclosures":endpoints}


def run(args,lib,compiled):
    began=perf_counter()
    plan=read(PLAN)
    registration=read(args.registration)
    require(plan["schema"]=="tdcii-v193-step065a-spatial-whitening-recheck-v1"
            and registration["runner_sha256"]==digest(Path(__file__))
            and registration["native_sha256"]==compiled["c_source_sha256"]
            and registration["protocol_sha256"]==digest(PLAN)
            and registration["known_answer_sha256"]==digest(args.known_answer_receipt)
            and registration["pair"] in ("prior-delay","spatial-replacement")
            and not plan["new_observation_draws"] and not plan["held_out_physical_confirmation_opened"]
            and plan["validation"]["absolute_forward_budget"]["covariance_and_whitening_at_endpoint"]==BUDGET,
            "Incomplete freeze")
    for item, value in plan["pinned_files"].items():
        require(digest(Path(item))==value,"Frozen input changed: "+item)
    center=f"a-{args.ordinal:03d}"
    require(center in plan["centers"],"Outside four preregistered centers")
    known=known_answer(lib)
    require(known==read(args.known_answer_receipt)["known_answer"],"Synthetic known answer changed")
    inputs=archived_inputs(args,registration,plan)
    history,_,_=REF["history"](args.ordinal)
    theta=np.asarray(history["center"]["theta"])
    model=build_model(theta,history)
    stationary,weights=OLD["centered_stationary"](theta,inputs["A"][2])
    results={}
    for side in "AB":
        results[side]=run_side(side,lib,args,center,inputs[side],stationary,weights,model)
    return {"schema":"tdcii-v193-step065a-local-construction-whitening-v1","center":center,
            "protocol_sha256":digest(PLAN),"runner_sha256":digest(Path(__file__)),
            "registration_sha256":digest(args.registration),"native":compiled,
            "known_answer":known,"pair":registration["pair"],"banks":results,
            "stationary_sha256":array_pin(stationary),"represented_weights":weights.tolist(),
            "sources_each":218547,"coefficient_batches_each":720,"phase_rays_each_source":4,
            "endpoint_hypotheses":6,"endpoint_families":list(FAMILIES),
            "conditional_covariance_should_be_positive":True,
            "full_absolute_forward_budget_certified":False,"eligible_to_start_52":False,
            "scope":"Bank-preserving conditional construction check. Signed first-order whitening correction, local per-coordinate radii and independent quartic endpoint enclosures. Factor-only and full decoded compensated covariance targets. Historical coefficient provenance, physical stationary generation, waveform and source precision and arithmetic of q−2c are separate.",
            "original_whitening_allocation":BUDGET,"original_total_relative_gate":1e-10,
            "original_sha256_gate_passed":False,"formal_52_started":False,"new_observation_draws":0,
            "held_out_physical_confirmation_opened":False,"sealed_streams":plan["sealed_streams"],
            "legacy_sampling":plan["legacy_sampling"],"wall_seconds":perf_counter()-began}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path)
    p.add_argument("--reference",type=Path)
    p.add_argument("--gram-a",type=Path)
    p.add_argument("--gram-b",type=Path)
    p.add_argument("--ordinal",type=int)
    p.add_argument("--registration",type=Path)
    p.add_argument("--known-answer-receipt",type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--known-answer",action="store_true")
    args=p.parse_args()
    require(not args.out.exists(),"Do not overwrite a receipt")
    native=Path(__file__).with_name("tdcii_cov_eft.c")
    if not native.exists():
        native=S/native.name
    lib,compiled=PART["native_engine"](native,args.out.with_suffix(".dylib"))
    result=({"known_answer":known_answer(lib),"native":compiled,"runner_sha256":digest(Path(__file__))}
            if args.known_answer else run(args,lib,compiled))
    write(args.out,result)


if __name__=="__main__":
    main()
