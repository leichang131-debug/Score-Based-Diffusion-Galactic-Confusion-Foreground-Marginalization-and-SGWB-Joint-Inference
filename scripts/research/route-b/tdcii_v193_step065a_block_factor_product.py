"""Memory-bounded compensated products for Cholesky and inverse certificates."""

from pathlib import Path
import runpy

import numpy as np

SCRIPTS = Path("scripts/research/route-b")
BASE = runpy.run_path(str(SCRIPTS / "verify-tdcii-v193-step065a-refined-cholesky.py"))
CORE = BASE["CORE"]
matmul, upper, up, gamma, require, abs_product = (
    BASE[k] for k in ("matmul","upper","up","gamma","require","abs_product"))
TINY = CORE["TINY"]


def _tile(a, b, xa, xb, n, symmetric_same):
    mid = matmul(a[0].T, b[0])
    tail = np.zeros_like(mid)
    radius = np.zeros_like(mid)
    for i, a_part in enumerate(a):
        for j, b_part in enumerate(b):
            if i == j == 0 or (symmetric_same and j < i):
                continue
            current = matmul(a_part.T, b_part)
            mid, tail, radius = CORE["represented_sum"](mid, tail, radius, current)
            mirror = symmetric_same and i != j
            if mirror:
                mid, tail, radius = CORE["represented_sum"](mid, tail, radius, current.T)
            if i == 3 or j == 3:
                span = abs_product(a_part.T, b_part)
                bounded = upper(gamma(2*n+4)*span+128*n*TINY, 10)
                radius = up(radius+(up(bounded+bounded.T) if mirror else bounded))
    return CORE["pack_product"](mid,tail,radius,xa[:,None]+xb[None,:])


def dot_enclosure(left, right, symmetric=False, block_size=448):
    """Keep at most two split panels live while enclosing the full product."""
    count=len(left)
    require(left.ndim==right.ndim==2 and 0<count==len(right)
            and count*2**(2*BASE["LIMB_BITS"])<2**53 and block_size>0,
            "Invalid exact product panel geometry")
    if symmetric:
        require(left is right, "Symmetric operands must share storage")
    width,height=left.shape[1],right.shape[1]
    out=tuple(np.empty((width,height)) for _ in range(3))
    for row0 in range(0,width,block_size):
        row=slice(row0,min(width,row0+block_size))
        a,xa=BASE["split_20"](left[:,row])
        for col0 in range(0,row0+1 if symmetric else height,block_size):
            col=slice(col0,min(height,col0+block_size))
            same=symmetric and row0==col0
            b,xb=(a,xa) if same else BASE["split_20"](right[:,col])
            tile=_tile(a,b,xa,xb,count,same)
            for dst, src in zip(out,tile,strict=True):
                dst[row,col]=src
                if symmetric and not same:
                    dst[col,row]=src.T
    return out


def known_answer():
    from fractions import Fraction as Q
    from hashlib import file_digest

    first=np.array([[1.,2.**-53,.3,-.2],[-1.,2.**-60,3.4,0.],
                    [124.,2.**-45,0.,.4],[.7,0.,-.55,1.3],[1e-65,-3.6,8.2,1.]])
    second=first[:,::-1].copy()
    cases=[]
    for a,b,sym in ((first,first,True),(first,second,False)):
        base=BASE["dot_enclosure"](a,b,sym)
        h,l,e=dot_enclosure(a,b,sym,block_size=2)
        for i in range(a.shape[1]):
            for j in range(b.shape[1]):
                exact=sum(Q(x)*Q(y) for x,y in zip(a[:,i],b[:,j],strict=True))
                require(abs(exact-Q(h[i,j])-Q(l[i,j])) <= Q(e[i,j])
                        and abs(exact-Q(base[0][i,j])-Q(base[1][i,j])) <= Q(base[2][i,j]),
                        "Independent exact rational product escaped either enclosure")
        cases.append({"symmetric":sym,"exact_cells":a.shape[1]*b.shape[1]})
    with Path(__file__).open("rb") as stream:
        sha=file_digest(stream,"sha256").hexdigest()
    return {"passed":True,"cases":cases,"implementation_sha256":sha}


if __name__=="__main__":
    import json
    print(json.dumps(known_answer(),indent=2))
