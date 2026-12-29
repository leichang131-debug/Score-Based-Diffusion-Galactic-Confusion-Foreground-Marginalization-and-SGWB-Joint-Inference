import json, numpy as np
from pathlib import Path
from math import fsum
r=Path('/Users/leichang/Documents/Codex/tdcii-065a-formal-execution/pilot/continuous/a-012')
ch=r/'chart/chart'
p=Path('/Users/leichang/Documents/Codex/tdcii-065a-forward-coordinate-completion-745fbdf/sheets/a-012/A/upper.npy')
s=np.load(p,mmap_mode='r',allow_pickle=False)
axes=np.load(ch/'axes.npy')**2
masses=np.load(ch/'masses.npy')
names=json.loads((ch/'chart.json').read_text())['model_names']
actual=json.loads((r/'coordinates/coordinates.json').read_text())
ar=[]
for name,mass in zip(names,masses,strict=True):
    weighted=axes.T*mass
    mid_diag=-2*fsum(s.diagonal()*np.sum(weighted*axes.T,axis=1))
    partial=[]
    for start in range(0,len(s),100):
        rows=np.arange(start,min(start+100,len(s)))
        i,j=np.where(rows[:,None]<np.arange(len(s)))
        partial.append(fsum(s[rows[i],j]*(weighted[rows] @ axes)[i,j]))
    mid_mixed=-2*fsum(partial)
    for fam,val in (('diagonal',mid_diag),('mixed',mid_mixed)):
        row=actual['model_rows'][name][fam]
        q=row['q_lower']; lo,hi=row['independent_cell_reduction']['physical_cross_interval']
        ar.append({'name':name,'family':fam,'archive_point':val,'primary_point':row['minus_2c'],
                   'old_vs_primary_signed_over_q':(val-row['minus_2c'])/q,
                   'old_versus_coordinate_interval_signed_over_q':[(val-lo)/q,(val-hi)/q]})
print(json.dumps(ar,indent=2))
