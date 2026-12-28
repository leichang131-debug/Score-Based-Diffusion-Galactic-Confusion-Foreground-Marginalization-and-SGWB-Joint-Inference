import json

import numpy as np
from tdcii_v193_step065_reference import NativeReference, ActionCertificate, OmissionCertificate, phase_norm2_intervals
from tdcii_v193_step062_gaussian import DenseGaussian
from scipy.linalg import solve_triangular

n=9
m=4
column=np.arange(n)
h=np.arange(1.,n*n+1).reshape(n,n)
Q,_=np.linalg.qr(np.sin(h*.13)+np.cos(h*.01)+np.eye(n))
physical=np.sin(h[:m]*.17)*.003
balance=np.diag(np.geomspace(1,1e-5,n))
C=balance@Q@np.diag(np.geomspace(1,1e-4,n))@Q.T@balance
p=DenseGaussian.factor(C)
four=np.zeros((n,n,n,n))
ref=NativeReference(C,p,coordinates=True,factor_block=3)
inverse=solve_triangular(p.lower,np.eye(n),lower=True,check_finite=False)
guard=ActionCertificate.build(p.lower,inverse)
out=OmissionCertificate()
for mask in (np.array([1,3,5,7]),np.array([0,1,2,4,8])):
    a=physical[:,mask]*p.scale[mask]
    b=np.cos(physical[:,mask]*23)*.002*p.scale[mask]
    ref.add(mask,a,b)
    Xa=np.zeros((n,m)); Xb=np.zeros((n,m)); Xa[mask]=a.T; Xb[mask]=b.T
    x,y=p.whiten(Xa).T,p.whiten(Xb).T
    xa,dx=guard.action(a/p.scale[mask],mask)
    xb,dy=guard.action(b/p.scale[mask],mask)
    assert np.all(np.linalg.norm(x-xa,axis=1)<=dx)
    assert np.all(np.linalg.norm(y-xb,axis=1)<=dy)
    low,high=phase_norm2_intervals(xa,xb,dx,dy)
    out.add(low,high)
    for angle in np.pi*np.arange(4)/4:
        s=x*np.cos(angle)+y*np.sin(angle)
        four+=np.einsum("ni,nj,nk,nl->ijkl",s,s,s,s)*.25

ea=[np.eye(n)[2],np.eye(n)[4],np.eye(n)[7]]
mass=[.1,.12,.15]
z=ref.coordinate_summary(ea,[mass],["test"])
truth=np.einsum("iijj->ij",four)
fitted=(np.asarray(ea).T**2*np.asarray(mass))@(np.asarray(ea)**2)
upper=np.triu_indices(n,1)
np.testing.assert_allclose(z["physical_mixed_norm_squared"],float(np.sum(truth[upper]**2)),rtol=1e-10)
np.testing.assert_allclose(z["physical_diagonal_norm_squared"],float(np.sum(truth.diagonal()**2)),rtol=1e-10)
np.testing.assert_allclose(z["candidate"]["test"]["mixed"]["physical_contraction"],
                           float(np.sum(truth[upper]*fitted[upper])),rtol=1e-10)
g=out.finalize([0,5,9])
assert g["total_H_interval"][0]<=truth.sum()<=g["total_H_interval"][1]
print(json.dumps({"passed":True,"all_source_reference":ref.finish(),
                  "inverse_action_guard":guard.report(),"omission_interval":g},
                 indent=2,allow_nan=False))
