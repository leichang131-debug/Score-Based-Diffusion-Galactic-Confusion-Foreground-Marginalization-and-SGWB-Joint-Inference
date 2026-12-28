import json
from pathlib import Path
import runpy
import numpy as np
from tdcii_v193_step062_gaussian import DenseGaussian
from tdcii_v193_step065_direct import direct_tensor
from tdcii_v193_step065_tensor import audit_tensor
from tdcii_v193_step065_reference import NativeReference

d=8
circulant=np.linalg.qr(np.cos(1+np.arange(d*d).reshape(d,d)**1.5))[0]
covariance=circulant@np.diag(np.arange(1,9))@circulant.T
factor=DenseGaussian.factor(covariance)
axes=circulant.T.copy()
masses=np.stack((np.arange(1,9),np.arange(8,0,-1),np.zeros(d)))*.001
probes=np.eye(d)
batches=[]
for a in range(8):
    col=np.flatnonzero((np.arange(d)+a)%3!=0)
    c=np.sin(1+np.arange(17)[:,None]*np.arange(1,len(col)+1)+a)*.14
    s=np.cos(1+np.arange(17)[:,None]*np.arange(1,len(col)+1)+a)*.12
    batches.append((col,c,s))

def rows():
    yield from batches

r=direct_tensor(factor,rows,axes,masses,probes,retained_atoms=36,block_rows=8,
                reference_batches=[0,1,4,7])
q=audit_tensor(factor,rows,axes,masses,probes,retained_atoms=9999,exact_slices=True)
a=r['tensor']
eps=0.
for case, expected in q['candidates'].items():
    val=a['candidates'][case]
    for endpoint in ('full','diagonal','mixed','direction'):
        er=float(np.max(np.abs(np.asarray(val[endpoint]['raw_squared_error_delta'])-
                               np.asarray(expected[endpoint]['raw_squared_error_delta']))))
        assert er<1e-12,(case, endpoint,er)
        eps=max(eps,er)
    approx=val['mixed_retention_history']['36']['guarded_delta']
    assert approx[0]<=val['mixed']['raw_squared_error_delta'][0]<=approx[1]
assert np.isclose(a['physical']['total_atom_mass'],q['physical']['total_atom_mass'],atol=1e-12,rtol=0.)
assert a['physical']['source_count']==136
reference=NativeReference(covariance,factor,coordinates=True)
for cols,x,y in rows():
    reference.add(cols,x,y)
comparison=reference.coordinate_summary(axes,masses,list(a["candidates"]))
# The production endpoint contract uses the 4,096 branch. The small toy keeps
# only 36 so that its nonzero models exercise truncated and exact contractions.
for candidate in a["candidates"].values():
    candidate["mixed_retention_history"]["4096"]=candidate["mixed_retention_history"]["36"]
callback=runpy.run_path(str(Path(__file__).with_name("run-tdcii-v193-step065a-numerics.py")))
endpoints,positive_error=callback["guarded_coordinates"](a,comparison,1e-10)
signs={}
for key,methods in endpoints.items():
    signs[str(key)]={}
    for endpoint,row in methods.items():
        left,right=row["guarded_interval"]
        sign=row["sign"]
        indep=comparison["candidate"][key][endpoint]["signed_squared_error_delta"]
        assert left<=indep<=right
        signs[str(key)][endpoint]=sign
assert signs["2"]=={"diagonal":"unresolved","mixed":"unresolved"}
assert endpoints["2"]["mixed"]["fallback_used"]
print(json.dumps({"passed":True,"maximum_absolute_error_vs_literal_tensor":eps,
                  "maximum_independent_positive_relative_error":positive_error,
                  "signs":signs,"closed_zero_retained_fallback_exercised":True,
                  "whitening":a["whitening"],"source_count":a["physical"]["source_count"]},indent=2))
