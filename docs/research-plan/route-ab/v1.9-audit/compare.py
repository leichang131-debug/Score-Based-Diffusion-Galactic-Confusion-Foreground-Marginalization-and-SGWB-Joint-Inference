"""Exploratory local replay at 2ae542b7. Run in repository root. No refitting."""
from pathlib import Path
import argparse,hashlib,json,runpy
import numpy as np
from scipy.stats import t
from types import SimpleNamespace
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--archive-only", action="store_true")
args=parser.parse_args()
D=Path('results/research/route-b')
out=Path(__file__).resolve().parent
nll=runpy.run_path(str(out/'tdcii-review-nll.py'))
def f(s):return D/('p66-tdcii-lc5'+s)
plan=json.loads(f('9/plan.json').read_bytes())
grid=np.load(f('8-lc4/lc4/lc4-grids.npz'))
s=np.load(f('8-lc3/lc3/lc3-scores.npz'))
p=np.load(f('8-lc3-precision/retest/retest-scores.npz'))
pp=json.loads(f('8-prep/confirmation-plan.json').read_bytes())
def stat(a,xx,ret=False):
    check=[]
    for k in a["required_tests"]:
        pre='' if ret else 'center-%d/%s/'%(k['center'],k['law'])
        q=xx[pre+'finite']
        if not ret:q=q[:,:,:,pp['direction_names'].index(k['direction'])]
        coarse,fine=q[:,:,k['seed']-261267570]
        buffer=np.abs(fine-coarse).max()+k['ode_buffer']
        half=t.ppf(1-.05/96,len(fine)-1)*fine.std(ddof=1)/len(fine)**.5+buffer
        np.testing.assert_allclose([fine.mean(),half],[k['mean_nat_per_u'],k['buffered_halfwidth']],atol=1e-9)
        good=abs(fine.mean())+half<=.5 and half<=.25 and k['two_sided_power_at_0_5_shift']>=.8 and k['numeric_passed']
        assert good==(k['status']=='passed_equivalent')
        check.append(bool(good))
    return [sum(check),len(check)]
h=np.concatenate([s[k] for k in s.files if k.endswith('observation_hash')])
assert len(np.unique(h))==19200 and not np.intersect1d(h,p['observation_hash']).size and len(np.unique(p['observation_hash']))==3200
record=dict(original_equivalent_and_total=stat(json.loads(f('8-lc3/acceptance.json').read_bytes()),s),
            replication_equivalent_and_total=stat(json.loads(f('8-lc3-precision/acceptance.json').read_bytes()),p,True),
            scope='Post hoc. Log density at the generating parameter, natural log per 60-dimensional observation. Frozen four centers weighted equally. SE conditional on centers. No new data or posterior draws.')
if args.archive_only:
    record["nodes"] = 0
    for law in ['G','P']:
        for center in range(4):
            key='center-%d/%s/'%(center,law)
            record['nodes'] += len(grid[key+'raw'])
            np.testing.assert_allclose(grid[key+'delta_B_minus_dense'] + grid[key+'delta_dense_minus_matched'][:,None],
                                       grid[key+'delta_B_minus_matched'],atol=1e-10,rtol=0)
    print(json.dumps(record, indent=2, allow_nan=False))
    raise SystemExit(0)
R=runpy.run_path('scripts/research/route-b/run-tdcii-p66-lc57.py')
O=runpy.run_path('scripts/research/route-b/audit-tdcii-p66-lc54.py')
H=json.loads((D/'p4-tdcii-b2-handoff/p5-interface.json').read_bytes())['observation']['paths']
def fixture():return Path(H['engineering_fixture']),Path(H['band_cache'])
target=SimpleNamespace(ref=SimpleNamespace(fft_psd_factor=float(np.load(fixture()[0])['fft_psd_factor'])))
matched=R['matched_blocks']()
weights=[nll['read'](Path(pp['weights']['physical'][str(i)])) for i in nll['SEEDS']]
ix=plan['positions']
check=np.load(f("4/models.npz"))
def original(t):
    return O['original_blocks'](t,dict(reference_inputs=fixture),target)
for j in range(2):
    np.testing.assert_allclose(original(check['theta'][j]),check['blocks'][j,0],rtol=1e-8,atol=1e-69)
    np.testing.assert_allclose(matched(check['theta'][j]),check['blocks'][j,1],rtol=1e-8,atol=1e-69)
record['nodes']=0
record['comparisons']=['matched - original','dense - matched','571 - dense','572 - dense','571 - matched','571 - original']
for law in ['G','P']:
    vv=[];err=0
    for i in range(4):
        key='center-%d/%s/'%(i,law)
        a=grid[key+'raw']
        record['nodes']+=len(a)
        np.testing.assert_allclose(grid[key+'delta_B_minus_dense']+grid[key+'delta_dense_minus_matched'][:,None],
                                  grid[key+'delta_B_minus_matched'],atol=1e-10)
        theta=grid[key+'theta'][0]
        raw=[nll['read'](q) for q in sorted(Path('runs/research/route-b/tdcii-lc58-confirmation/chunks').glob(f'{i}-{law}-*/data.npz'))]
        y=np.concatenate([r['y'] for r in raw])
        np.testing.assert_array_equal([hashlib.sha256(row.tobytes()).hexdigest() for row in y],s[key+'observation_hash'])
        C=raw[0]['C']
        z=nll['whiten'](y,C)
        dense=20*np.log(6)-.5*(np.linalg.slogdet(C)[1]+(z*z).sum(1)+60*np.log(2*np.pi))
        b=nll['gains'](y,C,nll['displacement'](theta,np.array(pp['bounds']),weights))
        m,o=[R['matched_density'](y,c[:,ix].reshape(-1,6,6)) for c in (matched(theta),original(theta))]
        gap=np.max(abs(np.r_[m[0],dense[0],dense[0]+b[0]]-a[0]))
        err=max(err,gap)
        assert gap<1e-7
        vv.append(np.column_stack((m-o,dense-m,b,b[:,0]+dense-m,b[:,0]+dense-o)))
    z=np.array([v.mean(0) for v in vv])
    se=np.stack([v.std(0,ddof=1)/np.sqrt(len(v)) for v in vv])
    record[law]=dict(n=[len(v) for v in vv],max_grid_anchor_error=err,by_center=z,mean=z.mean(0),se=np.linalg.norm(se,axis=0)/4)
print(json.dumps(record,indent=2,default=lambda x:x.tolist(),allow_nan=False))
