"""Certify round seven on isolated synthetic pairs."""
from fractions import Fraction
from itertools import product
import math

import numpy as np

from tdcii_v194_d2_r2_common import require
import tdcii_v1961_d2_gram as r6


def probe_kernel(axes, weak, angle):
    u = np.asarray(axes, dtype=float).reshape(256, 256)
    ids = np.flatnonzero(weak[:128])
    require(len(ids)==8 and np.array_equal(weak[:128],weak[128:]),"Incomplete weak pairs")
    require(np.array_equal(u[:128],np.eye(256)[:128]),"First atom coordinates differ")
    for i in range(128):
        require(np.count_nonzero(np.delete(u[i+128],[i,i+128]))==0,"Out-of-pair axis")
    p = np.zeros((8,256))
    p[np.arange(8),ids] = math.cos(angle)
    p[np.arange(8),ids+128] = math.sin(angle)
    require(np.allclose(np.sum(p*p,axis=1),1,rtol=0,atol=2e-16),"Fit probe normalization")
    k = (p @ u.T)**4
    for row, i in enumerate(ids):
        require(np.count_nonzero(np.delete(k[row],[i,i+128]))==0,"Probe escaped its pair")
    return k


def box_optimum(atoms, p, target, weight, gamma, strength, cap):
    """Exact rational KKT enumeration of two hinges and box faces."""
    b, exact = r6.base, r6.exact
    g = tuple(b["project"](atoms,row) for row in atoms)
    t = b["project"](atoms,target)
    v = b["project"](atoms,p)
    l = b["inner"](p,target)
    for signs in product((True,False),repeat=2):
        w = tuple(exact(a)*(1 if positive else exact(gamma)) for a,positive in zip(weight,signs,strict=True))
        M = tuple(tuple(g[i][j]+sum(g[k][i]*w[k]*g[k][j] for k in (0,1))+strength*v[i]*v[j]
                        for j in (0,1)) for i in (0,1))
        f = tuple(t[i]+sum(g[k][i]*w[k]*t[k] for k in (0,1))+strength*v[i]*l for i in (0,1))
        for face in product((0,2,1),repeat=2):
            m = [Fraction(0) if side==0 else cap[i] if side==2 else None for i,side in enumerate(face)]
            free = [i for i in (0,1) if face[i]==1]
            if len(free)==1:
                i,=free
                m[i]=(f[i]-M[i][1-i]*m[1-i])/M[i][i]
            if len(free)==2:
                det=M[0][0]*M[1][1]-M[0][1]*M[1][0]
                if det<=0:
                    continue
                m=[(f[i]*M[1-i][1-i]-f[1-i]*M[i][1-i])/det for i in (0,1)]
            if any(x<0 or x>bound for x,bound in zip(m,cap,strict=True)):
                continue
            residual=[sum(row[j]*m[j] for j in (0,1))-t[i] for i,row in enumerate(g)]
            if any(r!=0 and (r>0)!=positive for r,positive in zip(residual,signs,strict=True)):
                continue
            grad=[sum(row[j]*m[j] for j in (0,1))-f[i] for i,row in enumerate(M)]
            if all(x>=0 if side==0 else x<=0 if side==2 else x==0 for x,side in zip(grad,face,strict=True)):
                return b["combo"](atoms,m),face,signs
    raise ValueError("Unresolved exact box/hinge KKT")

def certify(cfg, rules, seed):
    # Re-evaluate original storage, joint source radii and rejection cases.
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    old = r6.run(cfg, rng)
    require(old["passed"],"Original common envelope failed")
    b, ex = r6.base, r6.exact
    gram = cfg["gram"]
    alpha=rules["probe_angle_rad"]
    p=b["atom"]((ex(math.cos(alpha)),ex(math.sin(alpha))))
    p2=b["inner"](p,p)
    c=Fraction(1,100)/max(1,p2)
    cap=tuple(ex(v) for v in np.array([.45,.55])*np.nextafter(.97,0.)**4)
    gamma=rules["weak_negative_factor"]
    rows=[]
    # In a fixed active face, the old metric M >= I is invertible in
    # the ambient free span. Sherman-Morrison plus ||M^-1|| <= 1 gives
    # the rank-one change of the projection slope <= c ||p||² (1+L).
    # The bound extends across the sign and box faces by continuity.
    for theta,case in product(gram["angles"],("weak","mixed","null","lower","upper")):
        atoms=b["block_atoms"](theta)
        masses=(0.,0.) if case=="null" else (0.,3e-6) if case=="lower" else (
            (float(cap[0]),2e-6) if case=="upper" else (2e-7,3e-6))
        w=b["combo"](atoms,tuple(map(ex,masses)))
        k=b["combo"](atoms,(Fraction(1,25),Fraction(1,17))) if case in ("mixed","null") else tuple(ex(0.) for _ in w)
        sq=b["inner"](w,w)+b["inner"](k,k)
        tau=max(gram["abs_limit"],np.nextafter(gram["relative_limit"]*b["lower_root"](sq),0.))
        radii=r6.r4["envelope_radii"](gram,tau)
        mark=np.zeros(256,dtype=bool)
        mark[[0,128]]=True
        masks={"weak":mark,"strong":np.zeros(256,dtype=bool),"other":~mark}
        for mode,sign,policy in product(("common","contrast","rotated_source"),(-1,1),("fixed","reweighted")):
            hv=(r6.r4["mode_atoms"](atoms,mode,b,rng),b["combo"](atoms,(1,1)))
            h=tuple(r6.r4["normalize_tensor_block"](v,sign*rad,b) for v,rad in zip(hv,radii,strict=True))
            r6.r4["bounded_envelope"](h,(0,),radii,b)
            clean=(w,k)
            changed=tuple(tuple(a+d for a,d in zip(v,err,strict=True)) for v,err in zip(clean,h,strict=True))
            def coeff(target):
                labels=np.zeros((1,256))
                for i,row in enumerate(target):
                    labels[0,[i,i+128]]=list(map(float,b["project"](atoms,row)))
                q=r6.raw_weights(labels,masks,None,cfg["training"])["stratified_symmetric"]
                sq=max(1e-12,float(np.sum(labels*labels)))
                _,_,weak_gain=r6.scales(q,labels,mark,True)
                _,_,other_gain=r6.scales(q,labels,~mark,False)
                return (.96*sq*q[0,[0,128]]*weak_gain/gamma,sq*q[0,[1,129]]*other_gain)
            q0=coeff(clean)
            q1=q0 if policy=="fixed" else coeff(changed)
            def solve(target, q):
                a,face,sides=box_optimum(atoms,p,target[0],q[0],gamma,c,cap)
                d,_,_=box_optimum(atoms,p,target[1],q[1],1.,Fraction(0),cap)
                return (a,d),face,sides
            before,face0,signs0=solve(clean,q0)
            same,_,_=solve(clean,q1)
            after,face1,signs1=solve(changed,q1)
            def distance(x,y):
                delta=[tuple(a-d for a,d in zip(v,z,strict=True)) for v,z in zip(x,y,strict=True)]
                return r6.root(sum(b["inner"](v,v) for v in delta))
            L=ex(r6.lipschitz(atoms))
            U=max(sum(b["inner"](x,y) for y in atoms) for x in atoms)
            slope=L+c*p2*(1+L)
            src=r6.root((slope*ex(radii[0]))**2+(1+U/4)*ex(radii[1])**2)
            measurement,drift,bias=distance(after,before),distance(same,before),distance(before,clean)
            slack=gram["subspace_roundoff_fraction"]*tau
            bound=np.nextafter(src+drift+slack,np.inf).item()
            ok=bool(bias<=slack and max(bound,measurement)<=tau and distance(after,same)<=src+slack)
            rows.append(dict(angle=theta,case=case,mode=mode,sign=sign,policy=policy,tau=float(tau),
                source=src,drift=drift,measurement=measurement,bound=bound,bias=bias,
                box_change=face0!=face1,hinge_change=signs0!=signs1,passed=ok))
    # Cross-support rejection here is independent of R6's support mask tests.
    u,_=r6.base["make_frame"](128,.49)
    support=np.zeros(256,dtype=bool)
    support[np.r_[np.arange(8),np.arange(128,136)]]=True
    k=probe_kernel(u,support,alpha)
    u=u.copy()
    u.reshape(256,256)[128,2]=.10
    try:
        probe_kernel(u,support,alpha)
    except ValueError as exc:
        refused=str(exc)
    else:
        raise ValueError("Coupled new fixture was admitted")
    require(len(rows)==300 and any(r["box_change"] for r in rows) and any(r["hinge_change"] for r in rows),
            "Incomplete new box/hinge witness roster")
    return dict(passed=old["passed"] and all(r["passed"] for r in rows),old=old,
                witness_rows=rows,probe_kernel_shape=list(k.shape),coupling_rejected=refused,
                maximum_probe_bound_over_tau=max(r["bound"]/r["tau"] for r in rows))

