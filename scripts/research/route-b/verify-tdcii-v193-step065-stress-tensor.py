"""Independent fourth tensor sign via all-source central moments and Wick subtraction."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.special import expit, softmax


SCRIPTS = Path("scripts/research/route-b")
RESULTS = Path("results/research/route-b")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle,"sha256").hexdigest()


def load(path):
    with np.load(path,allow_pickle=False) as handle:
        return dict(handle)


def dense_covariance(theta,src,manifest,protocol,bank,table,physics,stationary):
    h0 = table["hubble_si"].item()
    power = physics["target_band_power"](bank["band_edges_hz"],theta[2:6],h0,
            float(bank["reference_frequency_hz"]),int(bank["quadrature_order"]))
    ratio = power[bank["populated_band_indices"]]/bank["uncut_catalogue_power"]
    spectra = sum(physics["stationary_component_psds"](table,theta,h0).values())
    layout = protocol["layout"]
    cov = stationary(spectra.conj()/(2*layout["cadence_s"]),layout["raw_samples_per_day"],
                     layout["fft_samples"],np.asarray(manifest["frequency_bins"]))
    for band in manifest["moments"]:
        cov += ratio[band["band_index"]]*np.load(src/band["file"],mmap_mode="r")
    return cov,ratio


def checkpoint_weights(path,theta,groups):
    file = load(path)
    bounds = file["bounds"]
    u = 2*(theta-bounds[:,0])/np.ptp(bounds,axis=1)-1
    coeff = np.tanh(u@file["hidden_in"]+file["hidden_bias"])@file["hidden_out"]+file["output_bias"]
    prob = softmax(coeff[:groups])
    delta4 = np.nextafter(float(file["delta_cap"]),0.)**4*expit(coeff[groups:]).reshape(groups,-1)
    return (2*float(file["lam"])*prob[:,None]*delta4).ravel()


def unpack_frames(cov,frames,book,cfg):
    states = {}
    fft_begin,fft_end = book["frequency_bins"][0],book["frequency_bins"][-1]
    packed = np.arange(len(cov)).reshape(2,fft_end-fft_begin+1,6)
    for window in cfg["windows"]:
        name = window["id"]
        model_frame = frames[name+"__axis"]
        indices = packed[:,np.asarray(window["fft_bins"])-fft_begin].ravel()
        cut = cov if len(indices)==len(cov) else cov[np.ix_(indices,indices)]
        sig = np.sqrt(cut.diagonal())
        scaled = cut/sig[:,None]/sig[None,:]
        lower = cholesky((scaled+scaled.T)*.5,lower=True,check_finite=False)
        axes = model_frame.reshape(-1,len(indices))
        pull = solve_triangular(lower.T,axes.T,lower=False,check_finite=False)/sig[:,None]
        source_coordinates = np.full(len(cov),-1,dtype=int)
        source_coordinates[indices] = np.arange(len(indices))
        states[name] = {"axes":axes,"source_coordinates":source_coordinates,
                        "pull":pull,"physical":np.zeros(len(pull.T)),"active_batches":0}
    return states


def source_cumulants(args,states,book,ratio):
    visited = np.zeros(book["source_count"],dtype=bool)
    phases = np.pi/11+np.arange(8)*np.pi/4
    # Shifted uniform phases evaluate E[X^4] separately from E[X^2].
    for batch in book["coefficient_files"]:
        with np.load(args.source/batch["file"],allow_pickle=False) as f:
            col,row,c,s = (f[key] for key in ("columns","source_rows","cosine","sine"))
        if len(np.unique(row))!=len(row) or visited[row].any():
            raise ValueError("Independently checked source traversal found a duplicate")
        visited[row] = True
        amp = np.sqrt(ratio[batch["band_index"]])
        for state in states.values():
            selected = state["source_coordinates"][col]
            keep = selected>=0
            if not keep.any():
                continue
            state["active_batches"] += 1
            pull = state["pull"][selected[keep]]
            real = (c[:,keep]@pull)*amp
            imag = (s[:,keep]@pull)*amp
            moment2,moment4 = np.zeros_like(real),np.zeros_like(real)
            for phi in phases:
                values = (np.cos(phi)*real+np.sin(phi)*imag)**2
                moment2 += values
                moment4 += values*values
            kappa = moment4/len(phases)-3*(moment2/len(phases))**2
            state["physical"] -= np.sum(kappa,axis=0)
    if not visited.all():
        raise ValueError("Independent source traversal omitted rows")
    return int(visited.sum())


def center_contractions(args,cfg,book,center,frames,bank,table,physics,stationary):
    start = perf_counter()
    theta = np.asarray(center["theta"])
    cov,ratio = dense_covariance(theta,args.source,book,cfg,bank,table,physics,stationary)
    training = read(args.reference/"training-receipt.json")
    states = unpack_frames(cov,frames,book,cfg)
    del cov
    source_count = source_cumulants(args,states,book,ratio)
    tiny = np.finfo(float).tiny
    results = {}
    for name,state in states.items():
        physical = state["physical"]
        axes = state["axes"]
        gram4 = (axes@axes.T)**4
        output = {"physical_axis_k4":(-physical).tolist(),"candidate":{},
                  "covariance_factor_rebuilt":True,"active_batches":state["active_batches"]}
        for seed,r in training["windows"][name]["runs"].items():
            for arm in cfg["method_arms"]:
                info = r["arms"][arm]
                path = args.reference/info["model_file"]
                if digest(path)!=info["model_sha256"]:
                    raise ValueError("Checkpoint bytes changed")
                w = checkpoint_weights(path,theta,frames[name+"__axis"].shape[0])
                q,cross = float(w@gram4@w),float(w@physical)
                diff = q-2.*cross
                output["candidate"][f"{arm}-{seed}"] = {
                    "candidate_norm_squared":q,"physical_inner_product":cross,
                    "raw_delta":diff,"delta_float64_subtraction_condition":(q+2.*cross)/max(abs(diff),tiny),
                    "sign":"negative" if diff<0. else "positive_or_zero",
                }
        results[name] = output
    return {"center":center,"source_count":source_count,"windows":results,"wall_seconds":perf_counter()-start}


def main(args):
    cfg=read(args.protocol)
    registry=read(args.registry)
    if registry["stream"]!="development_a" or registry["protocol_sha256"]!=digest(args.protocol):
        raise ValueError("Expected frozen development-A registry")
    manifest=read(args.source/"source-bank.json")
    if manifest["source_count"]!=cfg["foreground"]["source_ids_count"] or (
            manifest["source_ids_sha256"]!=cfg["foreground"]["source_ids_sha256"]):
        raise ValueError("Source identity changed")
    frame_path=args.reference/"frames.npz"
    if digest(frame_path)!=read(args.reference/"training-receipt.json")["frame_file_sha256"]:
        raise ValueError("Frozen frame identity changed")
    frames=load(frame_path)
    book=load(RESULTS/"p66-tdcii-lc57/kernel/kernel.npz")
    table=load(RESULTS/"v193-step0603/spectral-tables.npz")
    physics=runpy.run_path(str(SCRIPTS/"measure-tdcii-v193-step063-information.py"))
    stationary=runpy.run_path(str(SCRIPTS/"verify-tdcii-v193-step0603-reference.py"))["dense_band_periodic"]
    args.out.mkdir(parents=True,exist_ok=False)
    for ordinal in args.ordinal:
        center = registry["centers"][ordinal]
        if center["ordinal"]!=ordinal:
            raise ValueError("Frozen ordinal mismatch")
        witness=center_contractions(args,cfg,manifest,center,frames,book,table,physics,stationary)
        witness["method"]="shifted 8-phase central moments, direct Wick subtraction and all-source unit-axis contractions"
        witness["observation_rng_used"]=False
        witness["protocol_sha256"]=digest(args.protocol)
        witness["registry_sha256"]=digest(args.registry)
        with (args.out/f"independent-{ordinal:03d}.json").open("x") as handle:
            json.dump(witness,handle,allow_nan=False,indent=2)
            handle.write("\n")
        print(center["id"],center["layer"],f"{witness['wall_seconds']:.1f}s",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for path in ("protocol","registry","source","reference","out"):
        parser.add_argument("--"+path,type=Path,required=True)
    parser.add_argument("--ordinal",type=int,nargs="+",required=True)
    main(parser.parse_args())
