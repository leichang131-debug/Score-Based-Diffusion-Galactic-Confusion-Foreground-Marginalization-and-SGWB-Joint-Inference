from fractions import Fraction as F
import json
from pathlib import Path
import sys
import numpy as np
def vec(vals):
    return list(map(F, map(float,vals)))
def dd(a,b):
    return sum((x*y for x,y in zip(a,b,strict=True)),F())
def mul(a,b):
    return [dd(x,b) for x in a]
p=Path(sys.argv[1])
r = json.loads((p/'reachability.json').read_text())
for c, res in r["controls"].items():
    v=np.load(p/f"{c}-labels.npz")
    b,d,dr=map(vec,(v['label'],v['trace'],v['trace_radius']))
    br=[x+y for x,y in zip(vec(v['arithmetic_radius']),vec(v['whitening_radius']),strict=True)]
    g,gr=[[vec(row) for row in v[k]] for k in ('gram','gram_radius')]
    tlo,thi=map(F, res["label_receipt"]["bounds_from_prior_trace_receipt"])
    exceed=0
    for a in res["trace_bands"]:
        f=a['trace_relative_tolerance']
        if a['status']=='infeasible_by_group_cap':
            assert tlo*(1-F(f)) > F(97,100)**4 * max(sum(x+y for x,y in zip(d[:128],dr[:128])),sum(x+y for x,y in zip(d[128:],dr[128:])))
            print(c,f,'infeasible ok')
            continue
        t=a["tangent_certificate"]
        m=vec(t["tangent_candidate_box_only"][:-1])
        dual=list(map(F,t["linear_dual_y"]))
        cap=F(t["solver_group_cap"])
        # Recompute exact dual lower, using exact intended outer trace weights and trace ends.
        const=cap*sum(dual[128:256])
        group_coeff=cap*(sum(dual[128:256])-sum(dual[:128]))
        ct=[z for z in dual[:256]]
        if f is not None:
            lo=tlo*(1-F(f)); hi=thi*(1+F(f))
            const += -lo*dual[256]+hi*dual[257]
            ct=[z-(x+y)*dual[256]+(x-y)*dual[257] for z,x,y in zip(ct,d,dr)]
        applied=mul(g,m)
        grad=[2*(x-y) for x,y in zip(applied,b)]
        grad_noise=[2*(x+y) for x,y in zip(mul(gr,m),br)]
        val=dd(m,applied)-2*dd(b,m)
        noise=dd(m,mul(gr,m))+2*dd(br,m)+dd(grad_noise,[max(x,cap-x) for x in m])
        support=const+cap*sum(min(F(),x-y) for x,y in zip(grad,ct))+min(F(),-group_coeff)
        lb=val-dd(grad,m)+support-noise
        assert F(a["lower"])<=lb,(c,f,float(lb),a['lower'])
        for k,w in enumerate(a["strict_witnesses"]):
            x=vec(w['m'])
            pi=F(w["pi_group0"])
            assert all(0<=y<=(F(97,100)**4 * (pi if i<128 else 1-pi)) for i,y in enumerate(x))
            dlo=dd(x,[y-z for y,z in zip(d,dr)]); dhi=dd(x,[y+z for y,z in zip(d,dr)])
            if f == 0:
                assert dhi<=tlo if k==0 else dlo>=thi
            elif f is not None:
                assert dlo>=thi*(1-F(f)) and dhi<=tlo*(1+F(f)), (c,f)
            exact_upper=dd(x,mul(g,x))-2*dd(b,x)+dd(x,mul(gr,x))+2*dd(br,x)
            assert exact_upper<=F(w["upper"])
        print(c,f,'bounds exact rational ok')
