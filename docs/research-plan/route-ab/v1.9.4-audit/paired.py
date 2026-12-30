# Paired diagnostic for the 17 archived numerically certified centers only.
from pathlib import Path
import csv, sys
r=list(csv.DictReader((Path(sys.argv[1])/'scalar_diagnostic.csv').open()))
for seed in ['2612930742','2612930743']:
    b,n,e=[{x['center']:x for x in r if x['model']==m+'-'+seed and x['original_numeric_pass']=='True'} for m in ['B','B_noDSM','E_group']]
    assert set(b)==set(n)==set(e) and len(b)==17
    for a in (n,e):
        v=[float(x['tensor_change_mid'])-float(a[c]['tensor_change_mid']) for c,x in b.items()]
        print('B minus',next(iter(a.values()))['model'],'centers',len(v),'negative',sum(i<0 for i in v),'mean',sum(v)/len(v),'max absolute',max(map(abs,v)))
    print('max common fixed ray scale for non-positive loss at all 17 (descriptive only)',min((2*float(x['unconstrained_tensor_scale']),c) for c,x in b.items()))
