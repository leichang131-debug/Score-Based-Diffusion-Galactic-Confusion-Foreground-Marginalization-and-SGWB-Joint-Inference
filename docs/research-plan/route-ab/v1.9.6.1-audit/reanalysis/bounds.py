"""Read-only audit of v1.9.6 fixed bases. Run at repository root with NumPy.
Only archived labels from four opened controls. No training, random draws or held data.
Results are post-hoc structural bounds, not acceptance gates. No assumptions of iid axes.

Coordinates:
P = physical phase sum; G_ij = (u_i . w_j)^4. For probes u_i=w_i,
archived d_i=||u_i||^4. The universal unit-direction bound uses b_i/d_i.
The inequalities on both moments and all relative comparisons are homogeneous
in u_i, so the raw probe is retained for all fixed-basis calculations.
Use label ± (arithmetic + whitening radii), G ± G_radius, d ± d_radius.
All final yes/no decisions use rational comparisons. The roots are enclosed by
dyadics with 135 bits after the point. FP64 scans propose valid dual points only.

Assumptions: lambda=.5, two groups, group weights summing to 1, |delta|<=.97,
archived cumulant formula with common covariance, independent symmetric axes
within groups. Universal bounds refer to the ideal orthonormal rank family.
The optional nested calculation assumes extra axes only in those two groups,
same existing axes, and a squared analysis-operator norm at most 1+1e-8
in each enlarged group (the extra allowance here is a sensitivity assumption
for a Bessel bound; no new bases have been generated or certified).
"""
from fractions import Fraction as F
from math import isqrt
from pathlib import Path
import csv, hashlib, json
import numpy as np

SOURCE=Path("results/research/route-b/v196-first-parallel/capacity")
OUT=Path(__file__).resolve().parent
UNIT=1<<135
D2=F(97,100)**2
CRITICAL=(10*F(1,2)*D2/4)**2/F(3,2)**3
EPS=(0,1,5,10)
EXTRA=F(1,10**8)
ZERO=F(0)
RANK=128
GRID=np.arange(1,1500)/1000

def lo(x):
    assert x>=0
    return F(isqrt((x.numerator*UNIT**2)//x.denominator),UNIT)

def hi(x):
    return lo(x)+F(1,UNIT)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def vec(a):
    return [F(float(x)) for x in a]

def best_sigma(caps, rem, b):
    """Choose a valid dual point only. Non-optimal choices cannot give false exclusions."""
    y=np.minimum(np.array(caps,dtype=float),2*GRID[:,None]/3)
    cost=(y*y*(GRID[:,None]-y)).reshape(len(GRID),2,RANK).sum(-1)
    cost+=GRID[:,None]**2/4*float(D2)*np.array(rem,dtype=float)
    return F(1+int(np.argmax(GRID*float(b)-cost.max(-1))),1000)

def exclude(caps, rem, b, p6):
    """For x_j=delta_j^2 (u.w_j)^2, x_j<=c_j, b_B=sum pi x^2 and k6_B=8 sum pi x^3.
    t x^2-x^3 <= h_t(c) = y^2(t-y), y=min(c,2t/3). Therefore the following
    one-dimensional supporting inequality holds for any t>=0, even when
    the model mass and pi can be chosen separately for each probe.
    Extra axes get a conservative upper cost via x*(t-x)<=t^2/4.
    """
    t=best_sigma(caps,rem,b)
    h=[y*y*(t-y) for y in (min(c,2*t/3) for c in caps)]
    support=max(sum(h[j*RANK:(j+1)*RANK])+t*t/4*D2*rem[j] for j in range(2))
    gaps=[8*(t*b*(1-F(e,100))-support)-p6*(1+F(e,100)) for e in EPS]
    return t,gaps

def audit(center,record):
    receipt=record['label_receipt']
    path=SOURCE/f'{center}-labels.npz'
    assert digest(path)==receipt['npz_sha256']
    with np.load(path,allow_pickle=False) as f:
        assert f['passed'].all()
        G,GR=f['gram'],f['gram_radius']
        b,ar,wr,d,dr=map(vec,(f['label'],f['arithmetic_radius'],f['whitening_radius'],f['trace'],f['trace_radius']))
    assert len(b)==256 and G.shape==GR.shape==(256,256)
    assert GR.min()>=0 and min(ar+wr+dr)>=0
    band=record['trace_bands'][-1]
    assert band['trace_relative_tolerance'] is None and len(band['strict_witnesses'])==1
    qp=band['strict_witnesses'][0]
    pi=F(qp['pi_group0'])
    prob=[pi]*RANK+[1-pi]*RANK
    m=vec(qp['m'])
    assert 0<pi<1 and all(0<=mass<=D2**2*p for mass,p in zip(m,prob))
    rows=[]
    for i in range(2*RANK):
        bL=b[i]-ar[i]-wr[i]
        bU=b[i]+ar[i]+wr[i]
        bunit=bL/(d[i]+dr[i])
        assert bunit>0 and d[i]-dr[i]>0
        p6=10*hi((bU*F(2,3))**3)
        gs,grs=vec(G[i]),vec(GR[i])
        gl=[max(ZERO,x-y) for x,y in zip(gs,grs)]
        caps=[D2*hi(x+y) for x,y in zip(gs,grs)]
        q6=8*sum(lo((g*z)**3/p) for g,z,p in zip(gl,m,prob) if g*z>0)
        row=dict(center=center,axis=i,b_unit_lower_display=float(bunit),
                 above_fourth_cap=int(bunit>D2**2),above_general_cap=int(bunit>1),
                 above_joint_cap=int(bunit>CRITICAL),
                 qp_sixth_lower_display=float(q6),physical_sixth_upper_display=float(p6),
                 qp_gt_upper=int(q6>p6),qp_gt_105pct=int(q6>F(105,100)*p6),
                 qp_gt_double=int(q6>2*p6),qp_abs_excess_over_0p01=int(q6-p6>F(1,100)))
        # Optional bound on the squared length of additional projections by Bessel.
        u2=hi(d[i]+dr[i])
        used=[lo(x) for x in gl]
        rem=[max(ZERO,u2*(1+EXTRA)-sum(used[j*RANK:(j+1)*RANK])) for j in range(2)]
        for tag,r in [('fixed',[ZERO,ZERO]),('nested',rem)]:
            sigma,gaps=exclude(caps,r,bL,p6)
            row[tag+'_sigma_milli']=int(sigma*1000)
            for eps,gap in zip(EPS,gaps):
                row[f'{tag}_exclude_{eps}pct']=int(gap>0)
                row[f'{tag}_gap_{eps}pct_display']=float(gap)
        rows.append(row)
    return rows

if __name__=='__main__':
    src=SOURCE/'reachability.json'
    if not __debug__:
        raise RuntimeError('Run without -O')
    assert digest(src)=='a4083f386b6c223f0d179a9788847e19acc90e08d231ab03f3ec2e793d00bb69'
    data=json.loads(src.read_text())['controls']
    assert sorted(data)==['a-010','a-012','a-013','a-040']
    rows=[]
    stats={'reachability_sha256':digest(src),'universal_joint_threshold':float(CRITICAL),
           'read_only_diagnostic':True,'nested_assumed_operator_norm_squared_excess':float(EXTRA),
           'controls':{}}
    for center,r in data.items():
        subset=audit(center,r)
        rows.extend(subset)
        keys=[k for k in subset[0] if k not in ('center','axis') and not k.endswith(('_display','_milli'))]
        stats['controls'][center]={k:sum(row[k] for row in subset) for k in keys}
    stats['totals']={k:sum(row[k] for row in rows) for k in keys}
    with (OUT/'bounds.csv').open('w', newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    text=json.dumps(stats,indent=2,allow_nan=False)
    (OUT/'bounds.json').write_text(text+'\n')
    print(text)
