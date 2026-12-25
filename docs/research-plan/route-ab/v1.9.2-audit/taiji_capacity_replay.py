"""Diagnostic only. Run from the repository root in the Triangle environment.
Construct the two-day equal-arm anchor at the archived Item 04/05 truth.
Use about 2 GiB of temporary storage. No MCMC or random simulations.
"""
import runpy, json, time, tempfile
import numpy as np
from pathlib import Path
from scipy.linalg import cho_solve, cholesky
from sgwb_diffusion.physics.tdcii_finite_window import real_fft_projection
from sgwb_diffusion.physics.foreground import frequency_band_indices
from sgwb_diffusion.physics.tdcii_convergence import complex_envelope,windowed_branches
from sgwb_diffusion.physics.tdcii_detector import xyz2_p_strings
from sgwb_diffusion.physics.tdcii_gb import tdifly_parameters
from tdcii_dictionary_training import chart, training_config
from tdcii_dictionary_fit import _numpy_parameters
start=time.perf_counter()
def msg(*s): print(round(time.perf_counter()-start,2),*s,flush=True)
script = "scripts/research/route-b/"
root= Path('results/research/route-b')
s1=runpy.run_path(script+"verify-tdcii-v19-step01.py")
s5=runpy.run_path(script+"audit-tdcii-p66-lc5.py")
pn=runpy.run_path(script+"run-tdcii-p6-pn.py")
ctx=pn["load_context"](point_index=1)
from Triangle.TDIFly import TDIFlyGB
_, _, layout, frequency, driver, orbit, theta, rows, amp,engine,pilot,pair,hubble=ctx
check = np.load(root/"v191-step04-confirmation/probe-physical.npz")
np.testing.assert_array_equal(check["theta"][0],theta)
cfg=json.load(open("configs/research/route-b/tdcii-v191-step028-redo.json"))
training=training_config(cfg,"physical")
weights=root/'v191-step028-redo/weights'
q=chart(cfg,theta)[None]
for seed in check["seeds"]:
  d,lp,a,*_=_numpy_parameters(q,dict(np.load(weights/f"physical-B-{seed}.npz")),dict(np.load(weights/"physical-anchor.npz")),training)
  msg("Seed",seed,"H_B",a.sum(),"delta",d)
U=s5["XYZ_BASIS"]
n,dt=len(driver.time_tcb_s),driver.cadence_s
nb=395
index=np.arange(nb*12).reshape(2,nb,6)
fft=layout["rfft_bin_indices"]
nfft=layout['fft_samples']
count=layout['raw_samples_per_segment']
crop=(count-nfft)//2
carrier=np.rint(rows[:,1]*nfft*dt).astype(int)
with np.load(s1["CACHE"]) as cache: bands=frequency_band_indices(rows[:,1],cache["band_edges_hz"])
generators=[TDIFlyGB(orbit, xyz2_p_strings(), driver.time_tcb_s[d*count+crop:d*count+crop+nfft], Nsparse=engine["envelope_samples"],drop_points=pilot["waveform_drop_points"]) for d in range(2)]
harmonic=np.arange(-engine["half_period_harmonics"],engine["half_period_harmonics"]+1)
def bank():
  for center,ix,subset in s1["batches"](rows,carrier,bands,engine["batch_size"],False):
    active=np.flatnonzero(np.abs(fft-center)<=engine["radius_bins"])
    if not len(active): continue
    params=tdifly_parameters(subset)
    cs,ss=[],[]
    for gen in generators:
      env=complex_envelope(gen(params,domain="frequency"),gen,subset[:,1],harmonic)
      a,b=windowed_branches(env,subset[:,1],fft[active][None],harmonic,nfft,dt)
      cs.append(s1["pack"](a+b));ss.append(s1["pack"](1j*(a-b)))
    yield active,np.stack(cs,axis=1).reshape(len(ix),-1)*amp[ix,None],np.stack(ss,axis=1).reshape(len(ix),-1)*amp[ix,None]
temp_sources=tempfile.TemporaryDirectory(prefix='tdcii-cap-check-')
scratch=Path(temp_sources.name)
scratch.mkdir(exist_ok=True)
if not (scratch/'gb.npy').exists():
 gb=np.zeros((4740,4740))
 m=0
 for j,(active,c,s) in enumerate(bank()):
  ix=index[:,active].ravel()
  gb[np.ix_(ix,ix)]+=(c.T@c+s.T@s)/2
  m+=len(c)
  np.savez(scratch/f'b{j:05}.npz',active=active,c=c,s=s)
  if j%150==0: msg("bank",j,m)
 assert m == len(rows) == 218547
 msg("gb complete",m)
 np.save(scratch/'gb.npy',gb)
gb=np.load(scratch/'gb.npy',mmap_mode='r')
rows_files=sorted(scratch.glob('b*.npz'))
msg('gb-rows',len(rows_files))
f=np.fft.rfftfreq(n,dt)[1:-1]
nodes, weights = np.polynomial.legendre.leggauss(pair["sky_quadrature"]["latitude_nodes"])
nlon=pair["sky_quadrature"]["longitude_nodes"]
sky = [(2*np.pi*i/nlon, np.arcsin(x), w/(2*nlon)) for i in range(nlon) for x, w in zip(nodes, weights)]
t = s1["snapshot_xyz_tables"](s1["midpoint_sensitivity"](orbit, driver.time_tcb_s[0], n*dt), f, sky)
_,ast,sw = s1["spectrum_components"](f, theta)
psd=theta[0]**2*(t["acc_transfer"]*1e-30)+theta[1]**2*(t["oms_transfer"]*1e-24)+s1["sgwb_xyz_psd"](f,ast+sw,t["response"],hubble)
psd=U@psd@U.T
def calc(width,pos):
 pos=np.array(pos)
 ix=index[:,pos].ravel()
 b=len(pos);dim=12*b
 order=np.arange(dim).reshape(2,2,b,3).transpose(1,2,0,3).ravel()
 sign=np.tile([1,1,1,-1,-1,-1],b*2)
 tf=np.fft.rfft(real_fft_projection(layout,pos),axis=-1)[:,1:-1].copy()
 ac=s5["project_stationary"](tf,psd,n,dt)
 A=ac[order[:,None],order]*sign[:,None]*sign
 del tf,ac
 B=gb[np.ix_(ix,ix)]
 C=A+B;C=(C+C.T)/2
 sd=np.sqrt(np.diag(C))
 if width==5:
  scale=check["scale"]
  for key,arr in [('covariance',C),('foreground_covariance',B)]:
   actual=arr/scale[:,None]/scale
   msg(key,"check vs .04",np.max(np.abs(actual-check[key][0]))/np.max(np.abs(check[key][0])))
 L=cholesky(C/sd[:,None]/sd,lower=True,check_finite=False)
 from scipy.linalg import lu_factor,lu_solve,solve_triangular
 W=C/sd[:,None]/sd
 R=B/sd[:,None]/sd
 LRB=solve_triangular(L,R,lower=True,check_finite=False)
 WB=solve_triangular(L,LRB.T,lower=True,check_finite=False)
 msg('chol independent trace',np.trace(WB),np.trace(WB)**2/len(rows),'dim',dim)
 msg('Chol residual', np.linalg.norm(L@L.T-W,ord=np.inf)/np.linalg.norm(W,ord=np.inf))
 F=lu_factor(W,check_finite=False)
 UQ=lu_solve(F,np.eye(dim),check_finite=False)
 chol_Q=cho_solve((L,True),np.eye(dim),check_finite=False)/sd[:,None]/sd
 msg('Lu normalized', np.linalg.norm(W@UQ-np.eye(dim),ord=np.inf),np.linalg.norm(W,ord=np.inf)*np.linalg.norm(UQ,ord=np.inf))
 Q=UQ/sd[:,None]/sd
 tr=np.einsum('ij,ij->',B,Q)
 msg("C",b,pos[0],"rho",tr/dim,"lower",tr**2/len(rows),"Q",np.linalg.norm(Q@C-np.eye(dim),ord=np.inf))
 
 hp=0.;hsq=0.;tr2=0.;pop=0; hp_chol=0.
 for p in rows_files:
  with np.load(p) as z:
   active=z['active']
   ix1,rel,loc=np.intersect1d(active,pos,assume_unique=True,return_indices=True)
   if not len(ix1): continue
   cols=np.arange(12*len(active)).reshape(2,-1,6)[:,rel].ravel()
   kc=np.arange(12*len(pos)).reshape(2,-1,6)[:,loc].ravel()
   c,s=z['c'][:,cols],z['s'][:,cols]
  ch=chol_Q[np.ix_(kc,kc)]
  ac0,bc0=c@ch,s@ch
  ca,cb,cs=np.einsum('ij,ij->i',ac0,c),np.einsum('ij,ij->i',bc0,s),np.einsum('ij,ij->i',ac0,s)
  hp_chol+=np.sum((3*(ca**2+cb**2)+2*ca*cb+4*cs**2)/8)
  q=Q[np.ix_(kc,kc)]
  a0=c@q;b0=s@q
  aa=np.einsum('ij,ij->i',a0,c);bb=np.einsum('ij,ij->i',b0,s);ab=np.einsum('ij,ij->i',a0,s)
  hp+=np.sum((3*(aa**2+bb**2)+2*aa*bb+4*ab**2)/8)
  hsq+=np.sum(((aa+bb)/2)**2);tr2+=np.sum((aa+bb)/2);pop+=len(c)
 msg('H_chol',hp_chol,'solver_gap',abs(hp_chol-hp))
 msg("H",b,pos[0],pop,"rho",tr/dim,"lower",tr**2/pop,"H",hp,"Jensen",hsq,"traceDiff",tr2-tr,"N_eff",tr**2/hsq)
msg('theta',theta,'N',len(rows),'rFFT locations',fft[[0,1,197,198,394]])
calc(5,[0,1,197,198,394])
for spec in json.load(open(root/'p66-tdcii-lc5/dense-stable.json'))['bands']:
 w,k=spec['width'],spec['start']
 if w in [16,32,64,128,395]: calc(w,np.arange(k,k+w))

temp_sources.cleanup()
