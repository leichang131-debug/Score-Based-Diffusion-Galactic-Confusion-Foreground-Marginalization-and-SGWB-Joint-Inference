"""Read-only exploratory checks for the 2026-12-30 archive, not formal receipts.
Run with Python 3.11 + NumPy from repository root. Pass an empty output directory.
"""
import csv, json, math, sys, io, hashlib, tarfile
from pathlib import Path
from fractions import Fraction as F
import numpy as np
root=Path("results/research/route-b")
archive=root/"v193-step065a-formal-execution/a800-handoff/20261230-morning-evidence/snapshot-20261230-morning.tar.gz"
assert hashlib.sha256(archive.read_bytes()).hexdigest()=="27339aa457082f51f667718d98241ee0077c545999f95f43bcfb8ee92ec9f7bf"
t=tarfile.open(archive)
names=t.getnames()
def data(i,f):
    return t.extractfile(f"snapshot-20261230-morning/production/worker-{i%2}/a-{i:03}/{f}").read()
def read(i,f):
    return json.loads(data(i,f+'.json'))
def sf(x):
    v=float(x)
    if F(v)<x: v=math.nextafter(v,math.inf)
    assert F(v)>=x
    return v
def sq(x):
    v=math.sqrt(sf(x))
    if F(v)**2<x:v=math.nextafter(v,math.inf)
    assert F(v)**2>=x
    return F(v)
cfg=json.loads(Path('configs/research/route-b/v193-step065a/protocol.json').read_text())
keys=cfg["physical_runner"]
probes=np.random.Generator(np.random.PCG64(np.random.SeedSequence([keys['tail_projection_root'],keys['root_roles']['diagnostic_projection']]))).standard_normal((24,4740))[:,np.arange(4740)]
probes/=np.linalg.norm(probes,axis=1,keepdims=True)
buf=io.BytesIO()
np.save(buf,probes)
psha=hashlib.sha256(buf.getvalue()).hexdigest()
# Exact dyadic integer Gram, common denominator
nums=[[float(z).as_integer_ratio() for z in row] for row in probes]
den=max(b for row in nums for a,b in row)
ints=[[a*(den//b) for a,b in row] for row in nums]
G=[[F(sum(a*b for a,b in zip(v,w)),den*den) for w in ints] for v in ints]
spectral=max(sum(map(abs,row)) for row in G)
print("Probe array",psha,"lambda upper",sf(spectral))
# Old stable norm bound. Check against exact diagonal on every row.
u=2.**-53
def out(x,n):return np.nextafter(x/(1-np.nextafter(n*u/(1-n*u),np.inf)),np.inf)
scales=np.max(abs(probes),axis=1)
p=probes/scales[:,None]
norms=out(np.sqrt(out(np.sum(p*p,axis=1)+16*4740*np.nextafter(0.,1.),9492))*scales+16*np.nextafter(0.,1.),10)
assert all(F(v)**2>=G[j][j] for j,v in enumerate(norms))
ids=sorted(int(s.split('/')[3][2:]) for s in names if s.endswith('/directions/receipt.json'))
assert len(set(ids))==len(ids)==22
table=[];risks=[];timing=[];peaks=[];diffs=[]
for i in ids:
    for stage in ('chart','contraction')+ (('coordinates',) if i not in [17,24] else ()):
        ck=read(i,stage+'/checkpoint')
        for f,sha in ck['artifacts_sha256'].items():
            if f.endswith('.json'):assert hashlib.sha256(data(i,stage+'/'+f)).hexdigest()==sha
    chart=read(i,'chart/chart/chart')
    assert chart['array_sha256']['probes']==psha
    reg=read(i,'contraction/directions/receipt')
    assert reg['probes']==24 and reg['source_count']==218547 and reg['coefficient_batches']==720
    target=reg['targets']['combined']
    dom=read(i,'chart/dominance')
    eps=F(target['factor_relative'])
    k=F(target['foreground_ratio'])
    assert k==dom['certified_foreground_upper_ratio_fine']==1 and dom['stationary_positive_definite']['positive_definite']
    assert eps==read(i,'chart/factor/receipt')['targets']['combined']['factor_refinement']['reference_left_relative_to_exact_factor_error_frobenius_upper']
    pr=target['per_projection']
    qvec=[sum(F(pr[field][l]) for field in ('midpoint','arithmetic_radius','input_map_radius')) for l in range(24)]
    D=[sq(2*k)*eps*F(float(v)) for v in norms]
    h=[sq(sq(F(8,3)*q)) for q in qvec]
    for name,mu in zip(chart['model_names'],target['model_projection_upper'],strict=True):
        e=target['direction'][name]
        q=F(e['q_lower'])
        assert q>0 and len(mu)==24 and min(mu)>=0
        c=[F(3,4)*F(v)*(4*x**3+d*(6*x*x+d*(4*x+d))) for v,x,d in zip(mu,h,D,strict=True)]
        old=sum(a*b for a,b in zip(c,D))/q
        diffs.append(abs(sf(old)/e['factor_reference_upper_over_q']-1))
        # Proved L2 bound and original L1 bound control the same quantity.
        joint=eps*sq(2*k*spectral*sum(a*a for a in c))/q
        white=sf(min(F(e['factor_reference_upper_over_q']),joint)+F(e['two_limb_solve_upper_over_q']))
        total=sf(F(white)+F(e['arithmetic_upper_over_q']))
        assert e['zero_increment_verified']
        table.append(dict(center=reg['center'],model=name,old_white=e['whitening_upper_over_q'],joint_white=white,arithmetic=e['arithmetic_upper_over_q'],conditional_total=total,old_fail=int(not e['whitening_pass']),new_fail=int(white>2e-11 or e['arithmetic_upper_over_q']>4e-11 or total>1e-10)))
    if i in [17,24]:continue
    cells=read(i,'coordinates/coordinates')
    geometry=read(i,'contraction/model-geometry')['rows']
    assert cells['cells_passed'] and cells['all_source_double_trace']['passed']
    for name,rows in cells['model_rows'].items():
        for family,r in rows.items():
            qr=geometry[name][family]
            rad=F(qr['q_lower'])*(F(r['white_relative_upper'])+F(r['arithmetic_relative_upper']))
            lo,hi=r['signed_loss']['interval']
            assert lo<=F(qr['low'])+F(r['minus_2c'])-rad<=F(qr['high'])+F(r['minus_2c'])+rad<=hi
            risks.append(dict(center=reg['center'],original_numeric_pass=cells['passed'],model=name,family=family,lo=lo,hi=hi))
    if i in [5,7,8,9,11,14,15,16,18,20,22]:
        timing.append(dict(center=reg['center'],**{s:read(i,s+'/timing')['wall_seconds'] for s in ('chart','contraction','coordinates')}))
print("Max relative deviation from archived scalar factor",max(diffs))
assert max(diffs)<1e-12
print("direction rows, old_fail, new_fail, maximum",len(table),sum(m['old_fail'] for m in table),sum(m['new_fail'] for m in table),max(m['joint_white'] for m in table))
for i in ('a-004','a-008','a-022'):
    print(i,[max(m[key] for m in table if m['center']==i) for key in ('old_white','joint_white')])
print("Risk count",len(risks))
for model in ('B-2612930742','B-2612930743'):
    print(model,'positive full delta at passed centers', [m['center'] for m in risks if m['original_numeric_pass'] and m['model']==model and m['family']=='full' and m['lo']>0])
totals=[sum(m[k] for m in timing) for k in ('chart','contraction','coordinates')]
print('phase times and shares',totals,[v/sum(totals) for v in totals])
print("Combined cold workflow speed (hypothetical coordinates x2)",1/(1-.5*totals[-1]/sum(totals)))
assert len(risks)==480 and len(table)==132
for key,rows in [('direction',table),('original_risks',risks),('cold_seconds',timing)]:
    with (Path(sys.argv[1])/(key+'.csv')).open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

# Fixed basis scalar diagnostic. s is a scale of the fourth tensor only.
coeff=[]
for i in ids:
    if i in (17,24):continue
    c=read(i,'coordinates/coordinates')
    geo=read(i,'contraction/model-geometry')['rows']
    for model,v in c['model_rows'].items():
        full=v['full']
        q=(geo[model]['full']['low']+geo[model]['full']['high'])*.5
        inner=-.5*full['minus_2c']
        coeff.append(dict(center=c['center'],model=model,original_numeric_pass=c['passed'],H_P_lower=c['all_source_double_trace']['positive_minus_fourth_double_trace_direct_interval'][0],Q_mid=q,physical_inner_mid=inner,tensor_change_mid=q-2*inner,unconstrained_tensor_scale=inner/q,unconstrained_best_diagnostic=-(inner**2)/q))
with (Path(sys.argv[1])/'scalar_diagnostic.csv').open('x') as f:
    w=csv.DictWriter(f,fieldnames=list(coeff[0]));w.writeheader();w.writerows(coeff)
# Reproduce original bootstrap indices on the complete low-ACC cluster (no new physical draws).
layer='low_acc_only'
index=[c['id'] for c in cfg['center_layers']].index(layer)
registry=json.loads((root/'v193-step065a/development-a-registry.json').read_text())
idx=[r['ordinal'] for r in registry['centers'] if r['layer']==layer]
assert idx==[12,13,14,15] and all(read(i,'receipt')['passed'] for i in idx)
seed=keys['stream_roots']['development_a']+2**32*keys['root_roles']['bootstrap']
R=cfg['statistics']['bootstrap_draws']
keys_drawn=np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed,index]))).integers(0,4,size=(R,4),dtype=np.int64)
previous=json.loads((root/'v193-step065a/independent-verification.json').read_text())
assert hashlib.sha256(keys_drawn.astype('<u4').tobytes()).hexdigest()==previous['statistical_moment_result']['status_by_stratum'][layer]['bootstrap_index_sha256']
y=np.array([[c['hi'] for c in risks if c['center']==f'a-{i:03}' and c['model'].startswith('B-') and c['family']=='full'] for i in idx])
print("low ACC worst-only draws",int(np.all(keys_drawn==2,axis=1).sum()),"raw mean and upper",y.mean(axis=0),np.quantile(y[keys_drawn].mean(axis=1),1-.05/(13*3*8),axis=0))
# Optimistic iid count thresholds alone (not a signed sample size).
def count_power(n,rate):
    u=math.exp(n*math.log1p(-rate)); series=[u]
    for j in range(1,40):
        u*=((n-j+1)*rate)/(j*(1-rate));series.append(u)
    return 1.-math.fsum(series)
for rate in (0.001,0.0001):
    low,high=40,1000000
    while low<high:
        m=(low+high)//2
        if count_power(m,rate)<.80:low=m+1
        else:high=m
    print('rate',rate,'independent draws for 80% chance of 40 events',low)
print('iid at 32768 for 0.001',count_power(32768,0.001))
