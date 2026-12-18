"""Deterministic small tensor cross-check for signs, factors, and nonorthogonal mixture."""
import numpy as np, json
from pathlib import Path
d=5
a=np.sin(np.arange(35).reshape(7,5)**1.27)*.15
b=np.cos(np.arange(35).reshape(7,5)**1.32)*.12
phi=np.pi*np.arange(8)/4
x=np.cos(phi)[None,:,None]*a[:,None]+np.sin(phi)[None,:,None]*b[:,None]
C=np.einsum('sta,stb->sab',x,x)/8
tensor=np.einsum('sta,stb,stc,std->abcd',x,x,x,x)/8
for order in ['sab,scd','sac,sbd','sad,sbc']:
    tensor-=np.einsum(order+'->abcd',C,C)
def q4(U,c):
    return -np.einsum('ak,bk,ck,dk,k->abcd',U,U,U,U,c)
def compare(U,c):
    m=q4(U,c)
    reference=np.sum((tensor-m)**2)-np.sum(tensor**2)
    proj=-np.einsum('abcd,ak,bk,ck,dk->k',tensor,U,U,U,U)
    fast=c@((U.T@U)**4)@c-2*c@proj
    np.testing.assert_allclose(reference,fast,rtol=1.e-11,atol=1.e-17)
    return float(abs(fast-reference))
axes=np.linalg.qr(a.T)[0][:,:3]
X=x.reshape(-1,d)
n=np.linalg.norm(X,axis=1)
dirs=(X/n[:,None]).T
q=n**4/8
err=float(np.max(abs(q4(dirs,q)-tensor)))
assert err<1.e-14
v={'orthogonal':compare(axes,np.arange(1,4)*.001),'nonorthogonal':compare(dirs,q),'max_control_error':err}
print(v)
Path(__file__).with_name('tensor_unit.json').write_text(json.dumps(v,indent=2)+'\n')
