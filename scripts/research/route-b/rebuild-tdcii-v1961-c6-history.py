#!/usr/bin/env python3
"""Attempt SHA-256-exact 06.2 and LC5.4 three-matrix regeneration, no draw routines."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
from time import perf_counter as now
import numpy as np
from sgwb_diffusion.physics.foreground import target_band_power
from sgwb_diffusion.physics.tdcii_detector import midpoint_sensitivity, snapshot_xyz_tables
from sgwb_diffusion.physics.tdcii_finite_window import real_fft_projection
from sgwb_diffusion.physics.tdcii_sgwb import sgwb_xyz_psd
from sgwb_diffusion.likelihoods.gaussian import spectrum_components
from sgwb_diffusion.likelihoods.tdcii_stationary_spectrum import stationary_component_psds

SRC=Path('scripts/research/route-b')
RES=Path('results/research/route-b')
CFG=Path('configs/research/route-b')


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def check(x,name):
    if not x:
        raise ValueError(name)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['protocol','work','out']:
        p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    check(digest(a.protocol)=="2df8b659cc252fe1fa2e25f12e069ed101762271e4b491c9ed16a48de69fb3b6","Protocol")
    plan=json.loads(a.protocol.read_bytes())
    check(all(digest(k)==v for k,v in plan['inputs_sha256'].items()),"Child inputs")
    cfg=json.loads((CFG/'v193-step062/protocol.json').read_bytes())
    for k,v in {**cfg['pinned_repository_sha256'],**cfg['pinned_local_sha256']}.items():
        check(digest(k)==v,k)
    old=RES/'p66-tdcii-lc54'
    files=[old/'physical.json',old/'verification.json',SRC/'audit-tdcii-p66-lc5.py',
           SRC/'verify-tdcii-v19-step02.py',SRC/'audit-tdcii-v193-step0602-population.py']
    legacy=json.loads(files[0].read_bytes())
    check(digest(files[0])==json.loads(files[1].read_bytes())['physical_receipt_sha256'],'Original legacy receipt')
    bank=json.loads((RES/'v193-step062/covariance-bank.json').read_bytes())['nodes']
    receipt=dict(protocol=digest(a.protocol),implementation=digest(__file__),
                 input_sha256={str(f):digest(f) for f in files},nodes={})
    start=now()
    builder=runpy.run_path(str(SRC/'build-tdcii-v193-step0604-physical.py'))
    lc5=runpy.run_path(str(SRC/'audit-tdcii-p66-lc5.py'))
    context, old_impl, kernel, dim, bins, positions, ids, layout, ref=builder['layout_setup']()
    # Same Triangle coefficient generation, no random phase or background jobs.
    moments,_,quality=builder['coherent_moments'](context,old_impl,kernel,dim,positions,ids)
    receipt.update(moment_checks=quality,source_seconds=now()-start,
                   source_count=len(ids),held_draws_opened=False)
    print("Triangle",receipt["source_seconds"],flush=True)
    spectra=builder['load'](builder['SPECTRA'])
    theta=np.asarray(cfg['panel']['theta'])
    check(np.array_equal(theta,legacy['theta']),"Historical panel")
    h=spectra["hubble_si"].item()
    ratio=target_band_power(kernel['band_edges_hz'],theta[:,2:6],h,
        kernel['reference_frequency_hz'].item(),order=kernel['quadrature_order'].item())
    ratio=ratio[:,kernel['populated_band_indices']]/kernel['uncut_catalogue_power']
    nraw,nfft,dt=(layout[k] for k in ("raw_samples_per_day","fft_samples","cadence_s"))

    def save(name,i,cov,expected):
        path=a.work/f"{name}-{i:02d}.npy"
        np.save(path,cov,allow_pickle=False)
        actual=digest(path)
        receipt['nodes'].setdefault(name,{})[i]=dict(expected=expected,actual=actual,
                                                   match=actual==expected)
        print(name,i,actual==expected,now()-start,flush=True)

    for i in plan['curvature_order']:
        spectrum=sum(stationary_component_psds(spectra, theta[i], h).values()).conj()/(2*dt)
        cov=ref["dense_band_periodic"](spectrum,nraw,nfft,bins)
        cov+=np.einsum('b,bij->ij',ratio[i],moments)
        save('v062',i,(cov+cov.T)*.5,bank[i]["sha256"])
        del cov

    # LC5.4's own spectral decomposition and FFT geometry. Recompute detector tables.
    _,_,old_layout,freq,driver,orbit,_,_,_,_,_,pair,hubble=context
    n=len(driver.time_tcb_s)
    nb=len(freq)
    f=np.fft.rfftfreq(n,dt)[1:-1]
    nodes,weights=np.polynomial.legendre.leggauss(pair["sky_quadrature"]["latitude_nodes"])
    nlon=pair["sky_quadrature"]["longitude_nodes"]
    sky=[(2*np.pi*i/nlon,np.arcsin(x),w/(2*nlon)) for i in range(nlon) for x,w in zip(nodes,weights)]
    tables=snapshot_xyz_tables(midpoint_sensitivity(orbit,driver.time_tcb_s[0],n*dt),f,sky)
    order=np.arange(nb*12).reshape(2,2,nb,3).transpose(1,2,0,3).ravel()
    sign=np.tile([1,1,1,-1,-1,-1],nb*2)
    tf=np.fft.rfft(real_fft_projection(old_layout,np.arange(nb)),axis=-1)[:,1:-1].copy()
    basis=lc5["XYZ_BASIS"]
    def project(psd):
        z=lc5["project_stationary"](tf,basis@psd@basis.T,n,dt)
        return z[order[:,None],order]*sign[:,None]*sign
    fixed=theta[0,0]**2*project(tables["acc_transfer"]*1e-30)+theta[0,1]**2*project(tables["oms_transfer"]*1e-24)
    dwd=np.empty_like(fixed)
    np.einsum("b,bij->ij",ratio[0],moments,out=dwd)
    fixed+=dwd
    del moments,dwd
    ast=spectrum_components(f,theta[0])[1]
    fixed+=project(sgwb_xyz_psd(f,ast,tables["response"],hubble))
    for i in plan['curvature_order']:
        check(np.array_equal(theta[i,:8],theta[0,:8]),"SW only")
        sw=spectrum_components(f,theta[i])[2]
        cov=fixed+project(sgwb_xyz_psd(f,sw,tables["response"],hubble))
        save('lc54',i,lc5["sym"](cov),legacy['dense_sha256'][i])
    receipt["wall_seconds"]=now()-start
    with (a.out/"history-identity.json").open("x") as file:
        json.dump(receipt,file,indent=2,allow_nan=False)
        file.write("\n")


if __name__=="__main__":
    main()
