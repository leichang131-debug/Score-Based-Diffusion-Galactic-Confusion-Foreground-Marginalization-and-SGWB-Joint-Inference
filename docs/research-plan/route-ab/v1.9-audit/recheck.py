"""Run at git commit 2ae542b7 from the repository root with NumPy. Does not sample a posterior."""
from pathlib import Path
import hashlib,json
import numpy as np
root=Path("results/research/route-b/p66-tdcii-lc54")
def data(file, receipt):
    path=root/(file+'.npz')
    sig=hashlib.sha256(path.read_bytes()).hexdigest()
    assert sig in (root/(receipt+'.json')).read_text()
    return np.load(path,allow_pickle=False)
a=data("known-answer","verification")
c=data("curvature","curvature")
cfg=json.loads(Path("configs/research/route-b/tdcii-p66-lc54.json").read_text())
assert a['G_observations'].shape==(64,4740)
assert np.array_equal(a['theta'][a['far']],a['theta'][0]+a['directions'][:,None,:]*np.asarray(cfg['far_offsets'])[None,:,None])
values={}
for k in ('full','marginal'):
    s=a[k+'_analytic_direction']
    np.testing.assert_allclose(s,c[k+'_richardson_score'],rtol=0,atol=1e-6)
    values[k]=s
# Bootstrap pairs over the 64 existing independent draws only. No new observations.
take=np.random.default_rng(20261217).integers(0,64,(10000,64))
out={"scope":"Post hoc diagnostic only. 64 LC5.4 G draws at one joint interior center. 'ratio' is the sample variance ratio of directional likelihood scores. Percentile intervals are descriptive paired bootstrap, 10000 resamples. These are not fractions of global posterior information.","theta":a['theta'][0].tolist(),"far_offset":cfg['far_offsets'][1],"directions":{}}
for j,name in enumerate(cfg["direction_names"]):
    x,y=[values[k][j] for k in ('full','marginal')]
    ratio=y.var()/x.var()
    boot=y[take].var(1)/x[take].var(1)
    d=dict(direction=a['directions'][j].tolist(),var_395=x.var(ddof=1),var_5=y.var(ddof=1),ratio=ratio,interval=np.quantile(boot,[.025,.975]).tolist())
    for k in ('full','marginal'):
        logp=c[k+'_stable_reference']
        delta=logp[a['far'][j,1]]-logp[0]
        d['mean_log_ratio_'+k]=delta.mean()
    out['directions'][name]=d
print(json.dumps(out,indent=2))
