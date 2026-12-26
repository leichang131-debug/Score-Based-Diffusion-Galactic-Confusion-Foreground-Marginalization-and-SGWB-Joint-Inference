"""Timing prototype, not a production likelihood. Run from TDC II repo with src in PYTHONPATH.
Synthetic, known, frequency-coloured Hermitian positive XYZ PSD. Cyclic whole-record
stationarity with DC and Nyquist excluded, as in the finite stationary draw.
No foreground, parameter-dependent PSD build, inverse, determinant, GPU or MCMC.
"""
import json, platform, resource, sys, time
from pathlib import Path
import numpy as np
from scipy import fft
import scipy
from sgwb_diffusion.physics.tdcii_finite_window import real_fft_projection, stationary_real_covariance

DT = 5.
CHANNEL = np.array([[1.,.31+.16j,.05j],[.31-.16j,1.1,.18],[-.05j,.18,.95]])
assert np.min(np.linalg.eigvalsh(CHANNEL)) > 0
def colour(n):
    f = np.fft.rfftfreq(n, DT)
    p = 1. + 6./(1. + (f/.002)**2) + .4*np.cos(1000*f)
    p[[0,-1]] = 0.
    return p

def make_operator(days, raw, crop, bins):
    n = raw - 2*crop
    assert n%2 == raw%2 == 0 and bins.min() > 0 and bins.max() < n//2
    taper = np.hanning(n)
    sl = slice(crop,crop+n)
    power = colour(days*raw)/(2*DT)
    def window(z):
        w = z.reshape(3,days,raw)[:,:,sl].copy()
        w -= w.mean(axis=-1,keepdims=True)
        w *= taper
        h = fft.rfft(w,workers=1)[:,:,bins].transpose(1,2,0)
        return np.stack([h.real,-h.imag],axis=2)
    def trans(y):
        a = np.zeros((3,days,n//2+1),np.complex128)
        a[:,:,bins] = (y[:,:,0,:]-1j*y[:,:,1,:]).transpose(2,0,1)
        w = fft.irfft(a,n=n,workers=1)
        w *= (n/2)*taper
        w -= w.mean(axis=-1,keepdims=True)
        return np.pad(w,((0,0),(0,0),(crop,crop))).reshape(3,-1)
    def matvec(y):
        v = fft.rfft(trans(y),workers=1)
        v *= power
        h = np.einsum('ij,jf->if',CHANNEL.conj(),v)
        del v
        x = fft.irfft(h,workers=1)
        del h
        return window(x)
    return window,trans,matvec

def normrel(a,b):
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))

def check(rng):
    days,raw,crop = 3,256,5
    bins = np.array([1,4,5,8,27,33,34])
    n = raw*days
    layout = dict(fft_samples=raw-2*crop,raw_samples_per_segment=raw,
                  raw_start_indices=np.arange(days)*raw,rfft_bin_indices=bins)
    t = real_fft_projection(layout,np.arange(len(bins)))
    p = colour(n)[1:-1,None,None]*CHANNEL
    c = stationary_real_covariance(np.fft.rfft(t)[:,1:-1],p,n,DT)
    order = np.arange(len(c)).reshape(2,days,len(bins),3).transpose(1,2,0,3).ravel()
    s = np.tile([1.,1.,1.,-1.,-1.,-1.],days*len(bins))
    c = c[np.ix_(order,order)]*s[:,None]*s
    window,trans,mv = make_operator(days,raw,crop,bins)
    x = rng.normal(size=(3,n))
    y = rng.normal(size=(days,len(bins),2,3))
    dense = np.column_stack([mv(e.reshape(y.shape)).ravel() for e in np.eye(y.size)])
    r = dict(dimension=y.size,adjoint_absolute_error=float(abs(np.vdot(window(x),y)-np.vdot(x,trans(y)))),
             covariance_relative_frobenius=normrel(dense,c),symmetry_relative=normrel(dense,dense.T),
             min_eigenvalue=float(np.linalg.eigvalsh(dense)[0]))
    assert r['covariance_relative_frobenius'] < 1e-11 and r['min_eigenvalue']>0
    assert r['adjoint_absolute_error'] < 1.e-9 and r['symmetry_relative'] < 1.e-11
    return r

def timing(rng, high):
    days,raw,crop = 90,17280,33
    f = np.fft.rfftfreq(raw-2*crop,DT)
    bins = np.flatnonzero((f>=.001)&(f<=high))
    assert len(bins)==(395 if high==.0056 else 946)
    _,_,mv = make_operator(days,raw,crop,bins)
    y = rng.normal(size=(days,len(bins),2,3))
    z = rng.normal(size=y.shape)
    cy = mv(y)
    ray = float(np.vdot(y,cy)/np.vdot(y,y))
    times = []
    for j in range(5):
        start=time.perf_counter()
        cz = mv(z)
        times.append(time.perf_counter()-start)
    err=float(abs(np.vdot(z,cy)-np.vdot(y,cz))/(np.linalg.norm(z)*np.linalg.norm(cy)))
    assert err<1e-11 and ray>0
    return dict(days=days,bins=[int(bins[0]),int(bins[-1])],bins_per_day=len(bins),dimension=y.size,
                wall_seconds=times,median_s=float(np.median(times)),bilinear_relative_error=err,
                one_rayleigh_quotient=ray,process_high_water_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform=='darwin' else 2**10))

if __name__=='__main__':
    rng = np.random.default_rng(90913)
    out=dict(note="Only synthetic cyclic stationary XYZ covariance matvec. 1 FFT worker. One warm-up then 5 repeats. RSS process peak inclusive of previous runs. No DWD, determinants, solves, parameter rebuild or inference.",
             system=[platform.system(),platform.machine()],python=platform.python_version(),
             numpy=np.__version__,scipy=scipy.__version__,small_dense=check(rng),
             benchmark=[timing(rng,hi) for hi in (.0056,.012)])
    print(json.dumps(out,indent=2))
    Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2)+'\n')
