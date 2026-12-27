"""Independent seed, covariance and physical likelihood smoke test for 06.5a."""
from hashlib import sha256,file_digest
import json
from pathlib import Path
import runpy

import numpy as np
from scipy.linalg import cholesky,solve_triangular
from scipy.special import expit,logsumexp

S=Path("scripts/research/route-b")
R=Path("results/research/route-b")
P=Path("configs/research/route-b/v193-step065a/protocol.json")

def read(path):
    return json.loads(path.read_text())

def digest(path):
    with path.open("rb") as file:
        return file_digest(file,"sha256").hexdigest()

def hash_any(array):
    return sha256(np.ascontiguousarray(array,dtype="<f8")).hexdigest()

def local(center,registry,protocol):
    a=center["custody"]
    cfg=read(protocol)
    register=read(registry)
    entry=register["centers"][center["center"]["ordinal"]]
    assert entry==center["center"] and digest(protocol)==a["protocol_sha256"]
    assert digest(registry)==a["registry_sha256"] and register["stream_root"]==a["stream_root"]
    assert cfg["foreground"]["source_ids_count"]==center["independent_source_count"]

def physical(center,archive,source_bank,protocol):
    cfg=read(protocol)
    theta=np.asarray(center["center"]["theta"])
    model=runpy.run_path(str(S/"measure-tdcii-v193-step063-information.py"))
    stationary=runpy.run_path(str(S/"verify-tdcii-v193-step0603-reference.py"))
    with np.load(R/"p66-tdcii-lc57/kernel/kernel.npz",allow_pickle=False) as bank:
        kernel=dict(bank)
    with np.load(R/"v193-step0603/spectral-tables.npz",allow_pickle=False) as bank:
        tables=dict(bank)
    h0=tables["hubble_si"].item()
    primary=model["target_band_power"](kernel["band_edges_hz"],theta[2:6],h0,
                                        float(kernel["reference_frequency_hz"]),int(kernel["quadrature_order"]))
    weights=primary[kernel["populated_band_indices"]]/kernel["uncut_catalogue_power"]
    source=read(source_bank/"source-bank.json")
    nsource=source["source_count"]
    d=source["matrix_dimension"]
    fg=np.zeros((d,d))
    for entry in source["moments"]:
        fg+=weights[entry["band_index"]]*np.load(source_bank/entry["file"],mmap_mode="r",allow_pickle=False)
    layout=cfg["layout"]
    stationary_psds=model["stationary_component_psds"](tables,theta,h0)
    covn=stationary["dense_band_periodic"](sum(stationary_psds.values()).conj()/(2*layout["cadence_s"]),
                                          layout["raw_samples_per_day"],layout["fft_samples"],
                                          np.asarray(source["frequency_bins"]))
    covariance=fg+covn
    noise_scale=np.sqrt(covn.diagonal())
    noise_corr=covn/noise_scale[:,None]/noise_scale[None,:]
    noise_chol=cholesky((noise_corr+noise_corr.T)*.5,lower=True)
    stream=cfg["physical_runner"]["stream_roots"]["development_a"]
    roles=cfg["physical_runner"]["root_roles"]
    index=center["center"]["ordinal"]
    count=cfg["physical_runner"]["draws_per_center"]
    for unit in center["draw_blocks"]:
        intervals=range(unit["draw_index_first"],unit["draw_index_stop"])
        assert unit["ordinal"]==index and unit["source_count"]==nsource

        def make(role, ii):
            return np.random.default_rng(np.random.SeedSequence([stream,roles[role],index,ii]))

        g=np.stack([make("matched_foreground",ii).normal(size=(2,nsource)) for ii in intervals],axis=-1)/np.sqrt(2)
        p=np.stack([make("random_phase",ii).uniform(0,2*np.pi,size=nsource) for ii in intervals],axis=1)
        n=np.column_stack([make("stationary",ii).normal(size=d) for ii in intervals])
        assert hash_any(g)==unit["matched_gaussian_coefficient_sha256"]
        assert hash_any(p)==unit["phase_sha256"] and hash_any(n)==unit["stationary_innovations_sha256"]
        if unit["draw_index_first"]==0:
            common=noise_scale*(noise_chol@n[:,0])
            gg=common.copy()
            pp=common.copy()
            first_pair_vars=(g[:,:,0],p[:,0])
    g,p=first_pair_vars
    visited=np.zeros(nsource,dtype=bool)
    for entry in source["coefficient_files"]:
        with np.load(source_bank/entry["file"],allow_pickle=False) as batch:
            c,s= batch["cosine"],batch["sine"]
            col,rows=batch["columns"],batch["source_rows"]
        assert not visited[rows].any()
        visited[rows]=True
        amplitude=np.sqrt(weights[entry["band_index"]])
        gg[col]+=amplitude*(c.T@g[0,rows]+s.T@g[1,rows])
        pp[col]+=amplitude*(c.T@np.cos(p[rows])+s.T@np.sin(p[rows]))
    assert visited.all()
    report={}
    path=archive/center["witness_file"]
    assert digest(path)==center["witness_sha256"]
    with np.load(path,allow_pickle=False) as data:
        raw=data["raw_GP"]
        assert raw.shape==(2,count,d)
        assert hash_any(raw.transpose(0,2,1))==center["raw_GP_sha256"]
        replay=np.stack([gg,pp])
        diff=float(np.linalg.norm(replay-raw[:,0])/np.linalg.norm(raw[:,0]))
        assert diff<=1e-11
        report["physical_pair_relative"]=diff
        old=read(Path("configs/research/route-b/v193-step064/protocol.json"))
        for window in old["windows"]:
            name=window["id"]
            take=np.arange(d).reshape(2,d//12,6)[:,np.asarray(window["fft_bins"])-source["frequency_bins"][0]].ravel()
            stacked=raw[:,:,take].reshape(-1,len(take))
            cd=covariance[np.ix_(take,take)]
            sc=np.sqrt(cd.diagonal())
            eq=cd/sc[:,None]/sc[None,:]
            lc=cholesky((eq+eq.T)*.5,lower=True)
            z=solve_triangular(lc,stacked.T/sc[:,None],lower=True).T
            v=-.5*(len(take)*np.log(2*np.pi)+np.sum(z*z,axis=1))-np.log(sc*lc.diagonal()).sum()
            dlog=v+(len(take)//3)*np.log(6.)
            error=float(np.max(np.abs(dlog.reshape(2,count)-data[name+"__dense_logpdf"])))
            assert error<1e-7, (name,error)
            ratios={}
            with np.load(R/"v193-step064/frames.npz",allow_pickle=False) as frames:
                u=frames[name+"__axis"]
            pos=np.einsum("grd,nd->ngr",u,z)
            for arm in cfg["method_arms"]:
                for seed in cfg["seeds"]:
                    label=f"{arm}-{seed}"
                    with np.load(R/"v193-step064"/f"model-{name}-{label}.npz",allow_pickle=False) as f:
                        bounds=f["bounds"]
                        q=2*(theta-bounds[:,0])/np.ptp(bounds,axis=1)-1.
                        h = f["output_bias"]+np.tanh(q@f["hidden_in"]+f["hidden_bias"])@f["hidden_out"]
                        strength= float(f["lam"])
                        width=np.nextafter(float(f["delta_cap"]),0.)*expit(h[2:]).reshape(u.shape[:2])**.25
                    pw = h[:2]-logsumexp(h[:2])
                    var=1-width**2
                    qplus=-.5*((pos-width)**2/var+np.log(var))-np.log(2)
                    qminus=-.5*((pos+width)**2/var+np.log(var))-np.log(2)
                    rr=np.logaddexp(np.log1p(-strength),np.log(strength)+logsumexp(pw+np.sum(
                        np.logaddexp(qplus,qminus)+pos**2*.5,axis=2),axis=1)).reshape(2,count)
                    e=float(np.max(np.abs(rr-data[name+"__"+label+"_log_ratio"])))
                    assert e<1e-7, (name,label,e)
                    ratios[label]=e
            report[name]={"dense_logpdf_max_nat":error,"max_ratio_nat":max(ratios.values())}
    return report


def main():
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("center",type=int,nargs="+")
    ap.add_argument("--protocol",type=Path,default=P)
    ap.add_argument("--registry",type=Path,required=True)
    ap.add_argument("--archive",type=Path,required=True)
    ap.add_argument("--source-bank",type=Path,required=True)
    p=ap.parse_args()
    report={"implementation_sha256":digest(Path(__file__)),"protocol_sha256":digest(p.protocol),
            "registry_sha256":digest(p.registry),"centers":{},"passed":True}
    for number in p.center:
        path=p.archive/f"center-{number:03d}.json"
        center=read(path)
        local(center,p.registry,p.protocol)
        report["centers"][center["center"]["id"]]={"center_receipt_sha256":digest(path),
            "checks":physical(center,p.archive,p.source_bank,p.protocol)}
    print(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__":
    main()
