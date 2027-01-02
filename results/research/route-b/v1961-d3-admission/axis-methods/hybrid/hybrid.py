"""Temporary, predeclared rectangular-solve benchmark for d3-002 only."""
import argparse,copy,hashlib,json,math,runpy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular

from tdcii_v193_step062_gaussian import DenseGaussian
from tdcii_v193_step065a_block_factor_product import dot_enclosure, known_answer as product_answer
from tdcii_v193_step065a_direction_contract import exact, add, mul, outward, quartic, sum_batches, twosum
from tdcii_v193_step065a_full_contraction_vector import row_norm

BASE=runpy.run_path('scripts/research/route-b/audit-tdcii-v1961-d3-formal-axes.py')
DIMENSION=BASE['DIMENSION']; TINY=BASE['TINY']
RAY=BASE['method']()
stage=Path("scripts/research/route-b")
orig=runpy.run_path(str(stage/"build-tdcii-v193-step065a-repaired-chart-blocked.py"))
core=orig["CORE"]; base=orig["FACTOR"]
gemm, up, upper, gamma, frob, require=(base[k] for k in ("matmul","up","upper","gamma","frob","require"))
tiny=core["TINY"]
def split(a,bits):
    _,k=np.frexp(np.max(np.abs(a),axis=0))
    scaled=np.ldexp(a,-k)
    require(np.array_equal(np.ldexp(scaled,k),a),"Inexact column scale")
    high=np.ldexp(np.trunc(np.ldexp(scaled,bits)),-bits)
    require(np.all((high==0.)|(np.abs(scaled)<=2*np.abs(high))),"Sterbenz failed")
    return high,scaled-high,k

def ordinary(a,b):
    n=a.shape[0]
    point=gemm(a.T,b)
    g=gamma(2*n+8)
    # Nonnegative returned sum can be rounded low, so divide by (1-g).
    bound=upper((g*gemm(abs(a).T,abs(b))+(8*n+8)*tiny)/np.nextafter(1-g,-np.inf),16)
    return point,bound

def one_limb_product(left,right,symmetric=False,block_size=None):
    n=len(left)
    bits=20
    require(0<n==len(right) and n*2**(2*bits)<2**53,"Exact high product bound failed")
    x,xt,ex=split(left,bits)
    if symmetric:
        require(left is right,"Mismatched symmetric operands")
        y,yt,ey=x,xt,ex
    else:
        y,yt,ey=split(right,bits)
    h=gemm(x.T,y)
    l,r=np.zeros_like(h),np.zeros_like(h)
    p,b=ordinary(x,yt)
    h,l,r=core["represented_sum"](h,l,r,p)
    r=up(r+b)
    if symmetric:
        h,l,r=core["represented_sum"](h,l,r,p.T)
        r=up(r+b.T)
    else:
        p,b=ordinary(xt,y)
        h,l,r=core["represented_sum"](h,l,r,p)
        r=up(r+b)
    p,b=ordinary(xt,yt)
    h,l,r=core["represented_sum"](h,l,r,p)
    r=up(r+b)
    return core["pack_product"](h,l,r,ex[:,None]+ey[None,:])




def residual(axes, qhi, qlo, fhi, flo, full=False):
    """r = F_ref.T q − w with compensation; two independent matrix directions."""
    if full:
        # Both leading arrays retain 20 + 20 exact binary64 limb products.
        quantities = [dot_enclosure(a, b) for a,b in ((fhi,qhi),(fhi,qlo),(flo,qhi),(flo,qlo))]
        center, radius = exact(np.zeros_like(axes.T))[:2]
        for value, low, ra in quantities:
            one, tail=twosum(value,low)
            center, lost=twosum(center,one)
            radius=outward(radius+ra+abs(tail)+abs(lost)+16*TINY,12)
    else:
        center, radius=RAY.combine_dot(qhi.T, fhi, flo, True)
        second, second_rad=RAY.combine_dot(qlo.T, fhi, flo, True)
        center, tail=twosum(center,second)
        center, radius=center.T, outward(radius+second_rad+abs(tail)+16*TINY,12).T
    middle, tail=twosum(center,-axes.T)
    return middle, outward(radius+abs(tail)+16*TINY,12)


def rectangular(fhi,flo,axes):
    a=solve_triangular(fhi,axes.T,lower=True,trans='T',check_finite=False)
    b=np.zeros_like(a)
    for _ in range(2):
        center, _ = residual(axes,a,b,fhi,flo)
        corr=solve_triangular(fhi,-center,lower=True,trans='T',check_finite=False)
        a,t=twosum(a,corr)
        b,u=twosum(b,t)
        a,b=twosum(a,b+u)
    r1,e1=residual(axes,a,b,fhi,flo)
    r2,e2=residual(axes,a,b,fhi,flo,True)
    assert np.all(abs(r1-r2)<=outward(e1+e2,8))
    which=np.minimum(row_norm(outward(abs(r1)+e1,10).T),row_norm(outward(abs(r2)+e2,10).T))
    return a,b,which


def ratio_action(fhi,flo):
    # Auxiliary known-value check: residual evaluated with unknown input vector is prohibited.
    import mpmath as mp
    dims=len(fhi)
    known_axes=np.eye(dims)
    a,b,bound=rectangular(fhi,flo,known_axes)
    with mp.workdps(80):
        f=mp.matrix(fhi.tolist())+mp.matrix(flo.tolist())
        q=mp.matrix(a.tolist())+mp.matrix(b.tolist())
        raw=f.T*q-mp.eye(dims)
        assert all(mp.norm([raw[i,j] for i in range(dims)]) <= mp.mpf(float(bound[j])) for j in range(dims))
    return dict(passed=True, maximum_radius=float(bound.max()))


def main(args):
    code=Path(__file__); root=BASE['RESULTS']/"v1961-d3-admission"
    axes=BASE['load_axes'](); policy=BASE['bind_protocol'](BASE['D3_CONFIG'],axes)
    reg=root/'registry.json'; row=BASE['fixed_centers'](reg,policy)['d3-002']
    obs=BASE['registered_observations'](root/'centers/d3-002/receipt.json',row,axes)
    bank, fine=BASE['frozen_bank'](args.bank)
    old=runpy.run_path('scripts/research/route-b/build-tdcii-v193-step065a-repaired-chart-blocked.py')
    engine, refinement=old['CORE'],old['FACTOR']; t={}
    known=ratio_action(np.array([[1.,0,0],[.7,1e-6,0],[-.125,.13,1.4]]),
                       np.tril(np.array([[1.,0,0],[-.0004,.001,0],[1.,.3,-1.]]))*1e-20)
    with TemporaryDirectory(dir=args.scratch) as folder:
        lib,_=old['RAYS']['native_library'](Path(folder)/'native.json')
        t0=perf_counter()
        stationary, weights=engine['OLD']['centered_stationary'](np.asarray(row['theta']),bank)
        assert BASE['array_sha'](weights)==obs['foreground_weights_sha256'] and BASE['array_sha'](stationary)==obs['stationary_sha256']
        t['stationary']=perf_counter()-t0
        t0=perf_counter()
        positive=runpy.run_path(str(Path(__file__).with_name('fast-lib.py')))['certify_stationary'](lib,stationary)
        assert positive['positive_definite']
        t['positivity']=perf_counter()-t0
        print('d3-002 projected: positivity proved',flush=True)
        t0=perf_counter()
        rounded=stationary.copy(); hi=stationary; lo=np.zeros_like(hi); rad=np.zeros_like(hi)
        for j,infile in enumerate(bank['moments']):
            old_plane=np.load(args.bank/infile['file'],allow_pickle=False,mmap_mode='r')
            fresh=np.load(args.bank/f'fine/band-{j:02d}.npy',allow_pickle=False,mmap_mode='r')
            rounded+=weights[j]*old_plane
            lib.tdcii_cov_dense_add(DIMENSION**2,hi,lo,rad,*fresh,float(weights[j]))
        native=DenseGaussian.factor((rounded+rounded.T)*.5)
        del rounded
        t['assembly']=perf_counter()-t0
        t0=perf_counter(); inv=solve_triangular(native.lower,np.eye(DIMENSION),lower=True,check_finite=False)
        anchor_call=old['block_inverse_certificate']
        original_block_dot=anchor_call.__globals__['blocked'].dot_enclosure
        anchor_call.__globals__['blocked'].dot_enclosure=one_limb_product
        try:
            inv_rows, inv_radius, _, _ = anchor_call(inv,native.lower)
        finally:
            anchor_call.__globals__['blocked'].dot_enclosure=original_block_dot
        lowtri=np.ascontiguousarray(native.lower.T); product=dot_enclosure(lowtri,lowtri,symmetric=True)
        del lowtri
        t['anchor']=perf_counter()-t0
        print('d3-002 projected: anchor proved',flush=True)
        t0=perf_counter()
        fh,fl,correction,certificate=refinement['cholesky_reference']((hi,lo,rad),native.scale,native.lower,
                                                                     inv,inv_rows,inv_radius,product,lib)
        t['factor']=perf_counter()-t0
        del hi,lo,rad,correction,inv,product,inv_rows
        eps=certificate['reference_left_relative_to_exact_factor_error_frobenius_upper']
        t0=perf_counter(); qh,ql,radius=rectangular(fh,fl,axes); t['rectangular']=perf_counter()-t0
        print('d3-002 projected: rectangular solve proved',flush=True)
        t0=perf_counter()
        exact_chart_error=outward(radius+eps*(row_norm(axes)+radius)+32*TINY,18)
        fourth_root_error=outward(outward(np.sqrt(np.sqrt(1.5)),10)*exact_chart_error,14)
        operator, low_limb = twosum(qh/native.scale[:,None], ql/native.scale[:,None])
        operator_rad=outward(abs(low_limb)+8*2.**-53*(abs(qh/native.scale[:,None])+abs(ql/native.scale[:,None]))+32*TINY,18)
        roster=RAY.verified(args.bank/bank['source_ids_file']['file'],bank['source_ids_file']['sha256'],True)
        seen=np.zeros(len(roster),dtype=bool); first=[]; second=[]; sentinels=0
        for batch,item in enumerate(bank['coefficient_files']):
            cols, raw_c, raw_s=RAY.checked_batch(args.bank,item,roster,seen,DIMENSION)
            sub=operator[cols]; sub_rad=operator_rad[cols]
            c,ca=RAY.project_axis(raw_c,sub,sub_rad,True)
            s,sa=RAY.project_axis(raw_s,sub,sub_rad,True)
            zero=np.zeros_like(c); w=float(weights[item['band_index']]); first.append(RAY.phase_reduce(quartic((c,ca,zero),(s,sa,zero),weight=w)))
            second.append(RAY.phase_reduce(RAY.independent_quartic(c,s,ca,sa,zero,zero,w)))
            if batch%90==0:
                # Independent native white-then-axis, enclosed by its own compensated solve residual.
                rhs=np.zeros((DIMENSION,2)); rhs[cols,0]=raw_c[0]/native.scale[cols]; rhs[cols,1]=raw_s[0]/native.scale[cols]
                y=solve_triangular(fh,rhs,lower=True,check_finite=False)
                for _ in range(2):
                    r=(RAY.dot(fh,y,True)[0]+RAY.enclosing_gemm(fl,y)[0])-rhs
                    y-=solve_triangular(fh,r,lower=True,check_finite=False)
                p,pa=RAY.project_axis(y.T,axes.T,np.zeros_like(axes.T),True)
                h,herr=RAY.dot(fh,y,True); l,lerr=RAY.enclosing_gemm(fl,y)
                mid,loss=twosum(h,l); rr, lost=twosum(mid,-rhs)
                residual_y=outward(abs(rr)+herr+lerr+abs(loss)+abs(lost)+32*TINY,16)
                # Do not use generic norm(F^-1): use the bounded projected solve vector q.
                span=outward(abs(qh)+abs(ql),10)
                e=outward(RAY.enclosing_gemm(residual_y.T,span)[0],4*DIMENSION+22)
                discrepancy=e + pa + row_norm(y.T)[:,None]*radius[None,:]
                discrepancy+=outward((16*2.**-53*np.abs(rhs).T)@span,4*DIMENSION+22)
                assert np.all(abs(p-np.vstack((c[:1],s[:1])))<=outward(discrepancy+np.vstack((ca[:1],sa[:1]))+32*TINY,32))
                sentinels+=p.size
            if (batch+1)%180==0: print('d3-002 projected:',batch+1,'batches',flush=True)
        assert seen.all() and sentinels==4096
        v,a,_=sum_batches(first); q,b,_=sum_batches(reversed(second))
        def white(x,z):
            y=outward(np.sqrt(np.sqrt(outward(x+z,8))),8); h=fourth_root_error
            return outward(h*(4*y**3+h*(6*y*y+h*(4*y+h)))+32*TINY,30)
        gram=BASE['axis_geometry'](RAY,axes)
        arrays=dict(zip(BASE['LAYOUT'],(v,a,white(v,a),q,b,white(q,b),*gram),strict=True)); t['projection']=perf_counter()-t0
    rows=BASE['axis_passes'](arrays)
    maxima={f'{k}_{part}':max(i[k]['relative'][part] or 0 for i in rows) for k in ('phase','four_ray')
            for part in ('arithmetic','whitening','total')}
    result=dict(center=row['id'],benchmark_only=True,axis_passed=sum(r['passed'] for r in rows),
                sentinels=sentinels,timings=t,maxima=maxima,projected_solve_residual=float(radius.max()),
                inherited_factor_error=eps,known_answer=known,bank_sha=BASE['sha'](args.bank/'source-bank.json'),
                registry_sha=BASE['sha'](reg),benchmark_sha=BASE['sha'](code))
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result,indent=2))

p=argparse.ArgumentParser(); p.add_argument('--bank',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--scratch',type=Path,required=True); main(p.parse_args())
