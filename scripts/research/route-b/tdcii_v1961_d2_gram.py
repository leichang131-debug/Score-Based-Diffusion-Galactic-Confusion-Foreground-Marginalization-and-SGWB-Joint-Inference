"""Round-six fixed-pi box and hinge supports. No physical-label certificate."""
from fractions import Fraction
from itertools import product
from pathlib import Path
import runpy

import numpy as np

from tdcii_v194_d2_r2_common import require
from tdcii_v194_d2_r3_common import raw_weights


SCRIPTS = Path("scripts/research/route-b")
r4 = runpy.run_path(str(SCRIPTS / "verify-tdcii-v194-d2-r4-gram.py"))
base = runpy.run_path(str(r4["ROUND2"]))
r3 = runpy.run_path(str(r4["ROUND3"]))
routines = runpy.run_path(str(r4["BLOCKS"]))
exact, root = base["exact"], base["upper_root"]


def lipschitz(atoms):
    """Absolute projection slope in the ORIGINAL tensor coordinates.

    For fixed nonnegative weights and one active set, the map from the
    target tensor to its box projection is affine. With both axes free
    this is ordinary projection (the residual is orthogonal to both
    axes), with both at their bounds it is constant. For one free axis
    a, other b, the slope is outer(a, (1+p*x)*a+q*z*b) / ((1+p*x)*x+q*z²)
    with x=a.a, z=a.b. Active hinge weights p,q may be zero. For z>0,
    this is a convex combination of the Euclidean projection and
    outer(a,b)/z. Another bound follows by discarding q*z² in the
    denominator. The minimum covers every face, including duplicates
    and threshold crossings by continuity of the fitted tensor.
    """
    inner = base["inner"]
    x, y = (inner(a,a) for a in atoms)
    z = abs(inner(*atoms))
    if not z:
        return 1.
    # Coefficients in the full chart are <= .25 * S / max(1e-12,Sweak).
    # S<=1 checked at entry. No clipping to the historical R4 cap.
    Q = Fraction(1,4)/exact(1e-12)
    second = 1 + Q*z*exact(root(max(x/y,y/x)))
    bound = min(exact(root(x*y/(z*z))),second)
    return np.nextafter(float(bound),np.inf).item()


def certificate(weak, g, atoms, radii):
    bound = r4["certify_geometry"](g,atoms,weak,base)[1]
    L = lipschitz(atoms)
    return root((exact(L)*exact(radii[0]))**2 +
                (1+exact(bound)/4)*exact(radii[1])**2)


def masks_for(strength):
    w = np.zeros(128,dtype=bool)
    s = np.zeros_like(w)
    w[[0,2,4,5,6,7,8,9]] = True
    if strength != "weak":
        s[[1,3,10,11]] = True
    return {k:np.tile(v,2) for k,v in zip(("weak","strong","other"),(w,s,~(w|s)))}


def scales(q, labels, mask, local, u=None):
    """Return both chart maxima for one block, including empty blocks."""
    total = np.maximum(np.square(labels).sum(1),1e-12)
    require(total.max()<=1., "Labels outside the certified source domain")
    local_s = np.maximum(np.square(labels[:,mask]).sum(1),1e-12)
    if u is not None:
        local_s = np.maximum(local_s,np.square(u[:,mask]).sum(1))
    old = float((total[:,None]*q[:,mask]).max(initial=0.))
    new = float((local_s[:,None]*q[:,mask]).max(initial=0.))
    effective = new if local else old
    cap = np.nextafter(.25/effective,0.).item() if effective else 0.
    return old,new,cap


def coefficients(cfg, b0, b1, masks, local, policy):
    labels = np.stack([b0,b1])
    raw = raw_weights(labels,masks,None,cfg["training"])["stratified_symmetric"]
    full = np.maximum(np.square(labels).sum(1),1e-12)
    # Fixed-W uses one safe cap for both endpoints. Recomputed-W uses
    # independently saturated block gains. All lower gains use the same proof.
    result = np.zeros_like(raw)
    for k,mark in masks.items():
        use_local = local and k=="weak"
        for i in range(2):
            rows = slice(i,i+1) if policy=="recomputed_W" else slice(None)
            weights = raw[rows] if policy=="recomputed_W" else np.repeat(raw[:1],2,axis=0)
            old,new,cap = scales(weights,labels[rows],mark,use_local)
            require((new if use_local else old)*cap <= .25, "Cap failed")
            result[i,mark] = weights[0,mark]*cap*full[i]
    return result


def branch(cfg, arm, policy, case, h, spill, atoms, radii, tau,
           target, g, masks, geom, probes, limits, ref_radius):
    w = masks["weak"]
    b0,b1 = (base["to_solver_labels"](x,128) for x in case)
    q0,q1 = coefficients(cfg,b0,b1,masks,arm in "CD",policy)
    robust = certificate(w,g,atoms,radii)
    storage,reached,source = r4["storage_and_observed_energy"](
        w,q1,*case,h,spill,atoms,base)
    mode = r4["ARMS"][int(arm in "AC")]
    def solve(b,q):
        return r4["fit"](g,limits,b,q,w,mode,geom,probes,r3,routines,cfg["d2"]["tensor_relative"])
    clean,shifted,end = solve(b0,q0),solve(b0,q1),solve(b1,q1)
    slack = cfg["gram"]["subspace_roundoff_fraction"]*tau
    diff = lambda a,b: float(np.linalg.norm(a-b))
    bias = diff(clean[0],target)+ref_radius
    drift = diff(shifted[0],clean[0])
    obs = diff(end[0],clean[0])
    same = diff(end[0],shifted[0])
    probe = float(np.max(abs(end[1]-clean[1])))
    bound = np.nextafter(robust+storage+slack+drift,np.inf).item()
    box = lambda x: (x[2]==0.)|(x[2]==limits)
    old_max = float(max(q0[w].max(),q1[w].max()))
    new_max = max(q[w].max()*max(b[w]@b[w],1e-12)/max(b@b,1e-12) for b,q in ((b0,q0),(b1,q1)))
    checks = dict(storage=storage<=cfg["gram"]["weighted_storage_relative_radius"]*tau,
                  energy=reached<=source+storage+8*np.finfo(float).eps*tau,
                  bias=bias<=slack, source= same<=robust+storage+slack,
                  original_budget=max(bound,obs,probe)<=tau)
    return dict(arm=arm,policy=policy,passed=bool(all(checks.values())),checks={k:bool(v) for k,v in checks.items()},
                source_bound=robust, storage=storage, arithmetic=slack, drift=drift, bound=bound,
                tau=tau, direct_change=obs, probe_change=probe, bias=bias, same=same,
                energy=reached,source_energy=source, weak_old_max=old_max,weak_local_max=float(new_max),
                kkt=max(x[4] for x in (clean,shifted,end)), direct_error=max(x[5] for x in (clean,shifted,end)),
                box_switch=bool(np.any(box(clean)!=box(end))),
                hinge_switch=bool(arm in "AC" and np.any(w&((clean[3]>0)!=(end[3]>0)))))


def run(cfg, rng):
    rules,spec = cfg["gram"],cfg["d2"]
    modes = ["orthogonal","overlap","actual_overlap","near_singular","duplicate"]
    cases = [(f"{s}_{name}",a,s,"inner") for (name,a),s in
             product(zip(modes,rules["angles"],strict=True),("weak","mixed","strong"))]
    cases.extend([("weak_lower",.49,"weak","lower"),("mixed_upper",.49,"mixed","upper")])
    rows = []
    for name,angle,strength,face in cases:
        masks = masks_for(strength)
        cap_pair = np.array([.45,.55])*2*spec["lambda"]*np.nextafter(spec["delta_cap"],0.)**4
        cap = np.repeat(cap_pair,128)
        values = rng.uniform(.017,.081,(4,2))
        values[[0,2]] *= 1e-5
        if strength=="weak":
            values[[1,3]]=0.
        if strength=="strong":
            values[[0,2]]=0.
        if face=="lower":
            values[0,0]=0.
        elif face=="upper":
            values[0,0]=cap_pair[0]
        atoms = base["block_atoms"](angle)
        clean = tuple(base["combo"](atoms,tuple(map(exact,mass))) for mass in values)
        sqnorm = sum((base["inner"](k,k) for k in clean),Fraction())
        tau = max(rules["abs_limit"],np.nextafter(rules["relative_limit"]*base["lower_root"](sqnorm),0.).item())
        radii = r4["envelope_radii"](rules,tau)
        flat = np.array([[float(q) for q in k] for k in clean])
        target = np.zeros((128,2,2,2,2))
        target[:4] = flat.reshape(-1,2,2,2,2)
        ref_radius = root(sum((exact(x)-y)**2 for a,b in zip(flat,clean) for x,y in zip(a,b)))
        axes,g = base["make_frame"](128,angle)
        require(np.max(abs(axes@axes.transpose(0,2,1)-np.eye(128)))<=spec["orthogonality_abs"],"Nonorthogonal")
        geom = routines["direct_pair_blocks"](axes.reshape(256,-1),128)
        probes = routines["probe_directions"](rng,256).reshape(-1,2,128).transpose(0,2,1)
        for mode,sign in product(("common","contrast","rotated_source"),(-1,1)):
            h = r4["source_witness"](atoms,mode,radii,sign,base,rng)
            r4["bounded_envelope"](h,(0,2),radii,base)
            old,changed,spill = base["labels_and_roundoff"](atoms,clean,h)
            for policy,arm in product(rules["normal_equation_modes"],"ABCD"):
                row = branch(cfg,arm,policy,(old,changed),h,spill,atoms,radii,tau,target,
                             g,masks,geom,probes,cap,ref_radius)
                rows.append(dict(case=name,mode=mode,angle=angle,sign=sign,L=lipschitz(atoms),**row))
    reject=r4["false_if_changed"]
    broken=g.copy()
    weak=masks["weak"]
    broken[128,1]=broken[1,128]=.125
    wrong=weak.copy()
    wrong[0]=False
    negatives={
        "historical":base["analytic_historical_failure"](rules),"r2":base["refusals"](rules),
        "coupled":reject(lambda:certificate(weak,broken,atoms,radii),"Coupling"),
        "incomplete":reject(lambda:certificate(wrong,g,atoms,radii),"Split pair"),
        "domain":reject(lambda:scales(np.ones((1,256)),np.ones((1,256)),weak,True),"Domain"),
        "radius":reject(lambda:r4["bounded_envelope"](h,(0,2),(0.,radii[1]),base),"Out of bounds"),
    }
    # Cross the local cap continuously from the free to the saturated side.
    labels=np.zeros((2,256))
    labels[0,0]=3.e-7
    labels[1,0]=3.e-4
    u=np.zeros_like(labels)
    u[0,0]=4e-6
    q=raw_weights(labels,masks,u,cfg["training"])["stratified_symmetric"]
    _,new,cap=scales(q,labels,weak,True,u)
    switch=[min(cap,cap*ratio)*new for ratio in (.99,1.01)]
    require(switch[0]<switch[1]<=.25,"No coefficient switch")
    require(len(rows)==816 and any(x["box_switch"] for x in rows) and any(
        x["hinge_switch"] for x in rows), "Missing Gram cases")
    return dict(passed=all(x["passed"] for x in rows),cases=len(cases),branches=len(rows),
                certificate_ratio=max(x["bound"]/x["tau"] for x in rows),
                old_scale_max=max(x["weak_old_max"] for x in rows),cap_switch=switch,
                negative_controls=negatives, historical_failure_retained=True,rows=rows)
