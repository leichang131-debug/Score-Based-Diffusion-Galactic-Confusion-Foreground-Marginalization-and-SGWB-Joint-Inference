import numpy as np,json
from pathlib import Path
from tdcii_item05_target import Target
from dataclasses import replace
cfg=json.load(open("configs/research/route-b/tdcii-v191-step05-acc-formal.json"))
root=Path('results/research/route-b/v191-step05-acc-confirmations')
weights=root.parent/'v191-step028-redo'/'weights'
seeds=[2612692931,2612692932]
states=tuple(dict(np.load(weights/f'physical-{kind}-{seed}.npz')) for seed in seeds for kind in ['B','B_noDSM'])
for law in ['P','G']:
    t=Target(cfg,law)
    m=replace(t.model,states=states,seeds=tuple(np.repeat(seeds,2)))
    for bi in [1,2]:
        with np.load(root/f'confirmation_{bi}'/law/'checkpoint-12288.npz') as f:
            sl=(slice(None),slice(256,None,94))
            th=f['theta'][sl].reshape(-1,10)
            stored=(f['target'][sl]-t.log_prior_eta(f['eta'][sl])).ravel()
        L=np.array([m.clean_log_likelihood(t.y,x)[0] for x in th])
        print(law,bi,len(th),np.max(np.abs(L[:,1]-stored)),flush=True)
        for i in [1,3]:
            for name,diff in [('B-D',L[:,i]-L[:,0]),('B-N',L[:,i]-L[:,i+1]),('B1-B2',L[:,1]-L[:,3])]:
                print(i,name,'std,absMed,absMax',diff.std(),np.median(abs(diff)),np.max(abs(diff)),flush=True)
