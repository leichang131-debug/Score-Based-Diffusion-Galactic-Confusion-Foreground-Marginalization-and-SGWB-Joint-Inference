"""Two-block canonical compression tests. Both marginal Cholesky factors remain dense."""
from pathlib import Path
import numpy as np, csv, sys, json, time
from scipy.linalg import cholesky,solve_triangular,svd
dest=Path(__file__).resolve().parent
root=Path('results/research/route-b')
def solve(L,Y):
    return solve_triangular(L,Y,lower=True)
def ll(C,Y):
    l=cholesky(C,lower=True)
    return -.5*np.sum(solve(l,Y)**2,axis=0)-np.log(l.diagonal()).sum()
def cuts(C,Y,a,b):
    L=cholesky(C[np.ix_(a,a)],lower=True)
    R=cholesky(C[np.ix_(b,b)],lower=True)
    u,v=solve(L,Y[a]),solve(R,Y[b])
    base=-np.log(L.diagonal()).sum()-np.log(R.diagonal()).sum()-.5*((u*u).sum(0)+(v*v).sum(0))
    A=solve(R,solve(L,C[np.ix_(a,b)]).T).T
    U,rho,V=svd(A,full_matrices=False)
    assert rho[0]<1
    s=rho[:,None]
    x=U.T@u
    y=V@v
    inc=-.5*np.log1p(-s*s)-.25*((x-y)**2*s/(1-s)-(x+y)**2*s/(1+s))
    return base+np.vstack([np.zeros_like(base),np.cumsum(inc,axis=0)])
def small():
    d=np.load(root/'v191-step04-confirmation/probe-physical.npz')
    b=np.load(root/'v191-step028-redo/physical.npz')
    y=d['obs'].reshape(8,60).T
    flipped=y.copy()
    flipped[30:]*=-1
    Y=np.c_[y,flipped]
    pref=-30*np.log(2*np.pi)-np.log(d['scale']).sum()
    scores=[]; approx=[]; proj=[]
    for k,c in enumerate(d['covariance']):
        l=ll(c,Y)+pref
        np.testing.assert_allclose(l[2*k:2*k+2],d['base_loglike'][k,0],atol=1e-8,rtol=0)
        scores.append(l)
        approx.append(cuts(c,y,np.arange(30),np.arange(30,60))+pref)
        L=cholesky(c,lower=True)
        T=b['raw_basis'].T
        z=solve(L,y[:,2*k:2*k+2]).T@b['basis']
        w=solve(L,T).T@b['basis']
        x=(w/np.linalg.norm(w,axis=1,keepdims=True))@z.T
        t=T.T@np.linalg.solve(c,y[:,2*k:2*k+2])
        val=t/np.sqrt(np.diag(T.T@np.linalg.solve(c,T)))[:,None]
        proj.append(float(abs(val-x).max()))
    S=np.asarray(scores)
    gap=np.ptp(S[:,:8]-S[:,8:],axis=0)
    dec=np.max(np.ptp(np.array(approx)-S[:,None,:8],axis=0),axis=-1)
    info=dict(sign_flip_max_delta_per_observation=gap.tolist(),sign_flip_center_index_1_P_galaxy_0_vs_1=float(abs(np.diff(S[:2,3]-S[:2,11])[0])),max_delta_error_by_day_rank_0_to_30=dec.tolist(),max_template_projection_error_512=max(proj))
    (dest/'probes.json').write_text(json.dumps(info,indent=2)+'\n')
    print('flip, rank18, full rank, projections',gap.max(),dec[18],dec[30],max(proj),flush=True)
def full(path):
    ka=np.load(root/'p66-tdcii-lc54/known-answer.npz')
    data=ka['G_observations'].T
    idx=np.arange(4740).reshape(2,395,6)
    splits={'frequency':(idx[:,:197].ravel(),idx[:,197:].ravel()),'days':tuple(idx.reshape(2,-1))}
    err={}
    for i in ka['far'].ravel():
        fn=path/f'far-{i}.npy'
        for _ in range(240):
            if fn.is_file() and fn.stat().st_size>=4740**2*8+128:break
            time.sleep(1)
        C=np.load(fn)
        s=np.sqrt(C.diagonal())
        Y=data/s[:,None]
        C=C/s[:,None]/s
        pref=1580*np.log(6)-2370*np.log(2*np.pi)-np.log(s).sum()
        ref=ka['full_reference'][i]
        err[i]={'dense':(ll(C,Y)+pref-ref)[None]}
        for m,(a,b) in splits.items():err[i][m]=cuts(C,Y,a,b)+pref-ref
        print('row',i,'full absolute logL discrepancies',[(m,abs(x[-1]).max()) for m,x in err[i].items()],flush=True)
        assert max(abs(x[-1]).max() for x in err[i].values())<.001
    with open(dest/'full_pairs.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow('cut,rank,galaxy_max,acc_ast_max,sound_max,all_max,all_rms,full_abs_check'.split(','))
        for m in ['dense',*splits]:
            count=len(err[19][m])
            for rank in sorted(set([r for r in (0,18,24,32,48,64,96,128,256,512,1024,1536,2048,count-1) if r<count])):
                x=np.stack([err[i][m][rank]-err[j][m][rank] for i,j in ka['far']])
                w.writerow([m,rank,*np.max(abs(x),axis=1),abs(x).max(),np.sqrt(np.mean(x*x)),max(abs(v[m][-1]).max() for v in err.values())])
if __name__=='__main__':
    small()
    if len(sys.argv)>1:full(Path(sys.argv[1]))
