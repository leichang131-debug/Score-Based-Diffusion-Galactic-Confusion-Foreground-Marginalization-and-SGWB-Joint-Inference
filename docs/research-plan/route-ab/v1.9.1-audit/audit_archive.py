"""Reproduce sealed results descriptively at 97d3937 without new samples.
Requires NumPy, SciPy, and the registered repository. Run from repository root.
"""
from pathlib import Path
import numpy as np, json, csv, hashlib
from scipy.special import expit
base=Path('results/research/route-b')
out=Path(__file__).resolve().parent
folder=base/'v19-step02'
def read(path):
    return json.loads(path.read_bytes())
cfg=read(Path("configs/research/route-b/tdcii-v19-step02.json"))
v=read(folder/'verification.json')
for name,sha in cfg['pinned_sha256'].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==sha
for name,sha in [('cumulants.npz',v['cumulants_sha256']),('development-cumulants.npz',v['development']['data_sha256'])]:
    assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==sha
z=np.load(folder/'cumulants.npz')
dev=np.load(folder/'development-cumulants.npz')
for k in dev.files: np.testing.assert_array_equal(z[k],dev[k])
D=z['physical_dev']
K=z['physical_eval']
p=z['evaluation_centers']
u=np.triu_indices(60,1)
d=np.diag_indices(60)
X=K[:,d[0],d[1]]
Y=K[:,u[0],u[1]]
dss=(X**2).sum(1)
uss=(Y**2).sum(1)
top=np.argsort(-np.mean(np.diagonal(D,axis1=1,axis2=2)**2,axis=0))[:8]
H=-K.sum((1,2))
data={'axis_indices_1based':(top+1).tolist(),
'old_axes_share':float(np.sum(X[:,:8]**2)/np.sum(dss)),
'retrospective_dev_best8_share':float(np.sum(X[:,top]**2)/np.sum(dss)),
'dominant_axis13_count':int(np.sum(np.argmax(abs(X),axis=1)==12)),
'mixed_Frob_share':float(2*uss.sum()/(dss+2*uss).sum()),
'H_min_mean_max':[H.min(),H.mean(),H.max()],'variance_fraction':H.mean()/120,
'physical_control_delta_range':[H.min()**.25,H.max()**.25],
'eval_min':p.min(0).tolist(),'eval_max':p.max(0).tolist()}
for s,j in [('diag',dss),('mixed',uss)]:
    data[s+'_top5_share']=np.sort(j)[-5:].sum()/j.sum()
    data[s+'_corr_with_ACC_log_energy']=np.corrcoef(p[:,0],np.log(j))[0,1]
data['old_max_diagonal_RMSE_drop']=1-np.sqrt(1-data['old_axes_share'])
bounds=np.asarray(cfg['design']['bounds_code'])
q=(p-bounds.mean(1))/(.5*np.ptp(bounds,axis=1))
sc=np.array([np.sqrt(np.mean(D[:,a,b]**2)) for a,b in (d,u)])
bs=np.random.default_rng([cfg['design']['streams']['evaluation'],3]).integers(64,size=(16000,64))
for index,seed in enumerate(cfg['model']['seeds']):
    weights=np.load(cfg['model']['physical_weights'][str(seed)])
    h=np.tanh(q@weights['ema_encoder']+weights['ema_bias'])@weights['ema_head']+weights['ema_offset']
    diag=-(.97*expit(h))**4
    mat=np.zeros_like(K)
    mat[:,np.arange(8),np.arange(8)]=diag
    np.testing.assert_allclose(mat,z['model_eval'][:,index],rtol=1e-12,atol=1e-14)
    extra=diag@(z['directions'][:,:8].T**4)
    np.testing.assert_allclose(extra,z['model_extra_eval'][:,index],rtol=1e-12,atol=1e-14)
    r={}
    for typ,ab,scale in zip(['diag','mixed'],[d,u],sc):
        orig=K[:,ab[0],ab[1]]
        model=mat[:,ab[0],ab[1]]
        change=((model-orig)**2-orig**2).mean(axis=1)/scale**2
        upper=np.quantile(change[bs].mean(axis=1),1-.05/4)
        r[typ]={'B_to_D_ratio':np.linalg.norm(model-orig)/np.linalg.norm(orig),'upper':upper,
                'centers_worse':int(sum(change>0))}
    r['projection_ratio']=np.linalg.norm(extra-z['physical_extra_eval'])/np.linalg.norm(z['physical_extra_eval'])
    r['global_rescale_post_hoc_max_diag_MSE_reduction']=(np.sum(X[:,:8]*diag)**2/np.sum(diag**2)/np.sum(X**2))
    data[str(seed)]=r
c=np.load(base/"p66-tdcii-lc59/P/continuous/checkpoint.npz")
a=c["actions"][3]==2
g=~c["local"][3]
tail=np.arange(1024)>=443
data["P4"]={'last_global':int(np.max(np.where(a&g)[0])+1),
'global_after':[int(sum(a&g&tail)),int(sum(g&tail))],
'local_after':[int(sum(a&~g&tail)),int(sum(~g&tail))],
'retained_half_global_accepts':[int(sum((a&g)[128:576])),int(sum((a&g)[576:]))],
'medians_after_443':np.median(c['draws'][3,443:],axis=0).tolist()}
data['physical_control_count']=126308*8
print(json.dumps(data,indent=2))
(out/'archive.json').write_text(json.dumps(data,indent=2)+'\n')
