import json,runpy,sys
from pathlib import Path
import numpy as np
m=runpy.run_path(str(Path(__file__).with_name('run-tdcii-p6-mixing.py')))
p=runpy.run_path(str(Path(__file__).with_name('prepare-tdcii-p66.py')))
r=Path('results/research/route-b/p66-tdcii')
key=sys.argv[1]
d=json.loads((r/f'targets/{key}.json').read_text())
c=d['contract']
_,_,_,_,t=p['bind'](r/'observation',c['run']['id'],c['run']['cell'],c['run']['method'],c['generation_sha256'])
x=np.array([q['theta'] for q in d['probes'].values()])
ref=np.array([q['strict_log_likelihood'] for q in d['probes'].values()])-t.normalization
for n in (48,96,192):
 f=m['FlowBatch'](t,n).compile()
 y=np.asarray(f(x))
 delta=y-ref
 print(key,n,np.isfinite(delta).all(),np.ptp(delta),max(abs(delta)),flush=True)
