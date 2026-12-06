import json,runpy,sys
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
s=runpy.run_path(str(Path(__file__).with_name("sample-tdcii-p66.py")))
p,m=s['P'],s['M']
w=Path(sys.argv[1])
ev=Path('results/research/route-b/p66-tdcii')
key=sys.argv[2]
d=m['read'](w/f'{key}-wide.json')
ad=m['read'](ev/'admission.json')
post=p['load_posterior'](ev/f'targets/{key}.json',ev/'observation',expected_sha256=ad['receipt_sha256'][key])
rng=np.random.default_rng([2606606,ord(key[0])])
cfg=m['read'](m['CONFIG'])
orig=d
rows=[]
for iteration in range(4):
 q=m['Proposal'](d,cfg)
 t=q.draw(rng,8192)
 val=np.array([post(x) for x in t])
 keep=[]
 for j in range(len(orig['tail_mixture']['components'])):
  model=q.models[j]
  keep.append(np.log(q.weights[j])+model.logpdf(t))
 r=np.array(keep)
 qv=logsumexp(r,axis=0)
 val=val-qv
 v=np.exp(val-logsumexp(val))
 print(iteration,'IS ESS',1/(v@v),flush=True)
 rows.append(float(1/(v@v)))
 responsibilities=np.exp(r-qv)
 ms=[]; ws=[]
 for comp, share in zip(orig['tail_mixture']['components'], responsibilities,strict=True):
  weights=v*share
  mass=weights.sum()
  ws.append(mass)
  weights/=mass
  mean=weights@t
  x=t-mean
  cov=(x.T*weights)@x
  ess=1/(weights@weights)
  strength=min(1,ess/100)
  base=np.array(comp['shape'])
  cov=.85*strength*cov+(1-.85*strength)*base
  ms.append(dict(center=(strength*mean+(1-strength)*np.array(comp['center'])).tolist(),shape=cov.tolist(),df=9))
 ws=.9*np.asarray(ws)+.1*np.array(orig['tail_mixture']['weights'])
 d=dict(orig,tail_mixture=dict(version=1,weights=(ws/ws.sum()).tolist(),components=ms))
best=d['tail_mixture']['components'][np.argmax(d['tail_mixture']['weights'])]
d['local_kernel']=dict(version=1,probability=.45,axes=list(range(10)),covariance=(.36*np.asarray(best['shape'])).tolist())
d['importance_ess']=rows
p['S']['write'](w/f'{key}-refined.json',d)
