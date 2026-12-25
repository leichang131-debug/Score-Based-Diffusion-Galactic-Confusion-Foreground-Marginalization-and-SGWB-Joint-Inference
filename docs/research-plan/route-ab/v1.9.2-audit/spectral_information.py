"""Gaussian expected point-wise contrast. Run at repository root with the item's environment."""
from pathlib import Path
import runpy, json, time, sys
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
f=np.fft.rfftfreq(n,dt)[1:-1]
nodes, weights = np.polynomial.legendre.leggauss(pair["sky_quadrature"]["latitude_nodes"])
nlon=pair["sky_quadrature"]["longitude_nodes"]
sky = [(2*np.pi*i/nlon, np.arcsin(x), w/(2*nlon)) for i in range(nlon) for x, w in zip(nodes, weights)]
t = s1["snapshot_xyz_tables"](s1["midpoint_sensitivity"](orbit, driver.time_tcb_s[0], n*dt), f, sky)
_,ast,sw = s1["spectrum_components"](f, theta)
psd=theta[0]**2*(t["acc_transfer"]*1e-30)+theta[1]**2*(t["oms_transfer"]*1e-24)+s1["sgwb_xyz_psd"](f,ast+sw,t["response"],hubble)
psd=U@psd@U.T
from scipy.linalg import solve_triangular
gb=np.zeros((4740,4740))
for j,(active,c,s) in enumerate(bank()):
    ix=index[:,active].ravel()
    gb[np.ix_(ix,ix)]+=(c.T@c+s.T@s)/2
msg('gb built',len(rows))
alt=theta.copy()
alt[9]=np.log10(.020732)
_,_,sw2=s1["spectrum_components"](f,alt)
def swpsd(wx):
    return U@s1["sgwb_xyz_psd"](f,wx,t["response"],hubble)@U.T
pos=np.arange(395); b=len(pos); dim=12*b
order=np.arange(dim).reshape(2,2,b,3).transpose(1,2,0,3).ravel()
sign=np.tile([1,1,1,-1,-1,-1],b*2)
tf=np.fft.rfft(real_fft_projection(layout,pos),axis=-1)[:,1:-1].copy()
def mat(p):
    x=s5["project_stationary"](tf,p,n,dt)
    x=x[order[:,None],order]*sign[:,None]*sign
    return (x+x.T)*.5
C=gb+mat(psd)
del gb
msg('C built')
sd=np.sqrt(np.diag(C))
C=C/sd[:,None]/sd
def compute(C,shift):
    # X = chol(C_alt)^-1 C chol(C_alt)^-T = I + D. Avoid cancellation via stable logdet.
    altC=C-shift
    L=cholesky(altC,lower=True,check_finite=True)
    tmp=solve_triangular(L,shift,lower=True,check_finite=False)
    d=solve_triangular(L,tmp.T,lower=True,check_finite=False)
    d=(d+d.T)*.5
    e=cholesky(np.eye(len(C))+d,lower=True,check_finite=False)
    score=.5*np.trace(d)-np.log(np.diag(e)).sum()
    return score, np.sqrt(.5*np.sum(d*d)), np.log(np.diag(L)).sum()+.5*np.trace(d)-np.log(np.diag(cholesky(C,lower=True))).sum()
for label,spec in [('no_sw',sw),('new_fp',sw-sw2)]:
    shift=mat(swpsd(spec))/sd[:,None]/sd
    for loc in [[0,1,197,198,394]]+[list(range(s['start'],s['start']+s['width'])) for s in json.load(open(root/'p66-tdcii-lc5/dense-stable.json'))['bands'] if s['width'] in [16,32,64,128,395]]:
        ix=index[:,loc].ravel(); sub=np.ix_(ix,ix)
        msg('KL_SD_check',label,len(loc),loc[0],*compute(C[sub],shift[sub]))
