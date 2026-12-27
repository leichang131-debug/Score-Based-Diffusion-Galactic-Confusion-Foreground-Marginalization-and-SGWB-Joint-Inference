"""Deterministic predicted tails for frozen grouped densities on released centers."""

import argparse
from hashlib import file_digest,sha256
import json
from pathlib import Path

import numpy as np
from scipy.special import erfc,ndtri
from numpy.polynomial.legendre import leggauss

from tdcii_v193_step065_physical import group_head,load,rng


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as file:
        return file_digest(file,"sha256").hexdigest()


class ProjectionCharacteristic:
    """Characteristic function conditional on the frozen parameter and probe frame."""

    def __init__(self,probe,candidate=None):
        self.gram = probe@probe.T
        self.center = None if candidate is None else (probe@candidate.directions.transpose(0,2,1))*candidate.deltas[:,None,:]
        self.strength = 0. if candidate is None else candidate.strength
        self.weights = None if candidate is None else candidate.weights
        residual = self.gram if self.center is None else self.gram-self.center@self.center.transpose(0,2,1)
        self.residual_min = float(np.linalg.eigvalsh(residual).min())
        if self.residual_min<=0.:
            raise ValueError("Projected Gaussian residual has no positive variance bound")

    def __call__(self,t):
        gram = self.gram
        baseline_variance = np.einsum("ni,ij,nj->n",t,gram,t)
        result = (1.-self.strength)*np.exp(-.5*baseline_variance)
        if self.center is not None:
            for center,weight in zip(self.center,self.weights,strict=True):
                # Subtract the conditional sign means' variance before adding its
                # independent cos factors. The common Gaussian complement stays.
                frequency = t@center
                variance = baseline_variance-np.einsum("ni,ni->n",frequency,frequency)
                result += self.strength*weight*np.exp(-.5*variance)*np.cos(frequency).prod(axis=1)
        return result


def grid(order,variance):
    cutoff = 12./np.sqrt(variance)
    t,w = leggauss(order)
    return (t+1)*cutoff*.5,w*cutoff*.5,cutoff


def marginal(characteristic,thresholds,order):
    var = characteristic.residual_min
    t,w,cutoff = grid(order,var)
    kernel = thresholds[:,None]*np.sinc(thresholds[:,None]*t/np.pi)
    probability = 1.-2./np.pi*(kernel@(w*characteristic(t[:,None])))
    omitted = 2./np.pi*thresholds*np.sqrt(np.pi/(2.*var))*erfc(cutoff*np.sqrt(var/2.))
    return probability,omitted


def joint(characteristic,threshold,order,inside1,inside2):
    var = characteristic.residual_min
    t,w,cutoff = grid(order,var)
    kernel = w*threshold*np.sinc(threshold*t/np.pi)
    total = 0.
    for begin in range(0,order,16):
        block = t[begin:begin+16]
        pair = np.column_stack((np.repeat(block,order),np.tile(t,len(block))))
        positive = characteristic(pair)
        pair[:,1] *= -1.
        mean = .5*(positive+characteristic(pair)).reshape(len(block),order)
        total += kernel[begin:begin+16]@mean@kernel
    prob = 1.-inside1-inside2+(4./np.pi**2)*total
    omission = (8./np.pi**2)*threshold**2*np.pi/(2.*var)*erfc(cutoff*np.sqrt(var/2.))
    return float(prob),float(omission)


def predicted(probe,thresholds,order,candidate=None):
    individual,limits = zip(*(marginal(ProjectionCharacteristic(p[None,:],candidate),thresholds,order)
                              for p in probe),strict=True)
    individual,limits = np.stack(individual),np.stack(limits)
    fixed_joint, omitted = joint(ProjectionCharacteristic(probe[:2],candidate),thresholds[0],order,
                                 1.-individual[0,0],1.-individual[1,0])
    return individual,fixed_joint,float(limits.max()),omitted+limits[0,0]+limits[1,0]


def main(a):
    protocol = read(a.protocol)
    registry = read(a.registry)
    if registry["stream"]!="development_a" or registry["protocol_sha256"]!=digest(a.protocol):
        raise ValueError("Input registry is not the released independent development-A run")
    opts = protocol["physical_runner"]
    old = read(a.reference_protocol)
    reference = a.reference
    training = read(reference/"training-receipt.json")
    frame_path = reference/"frames.npz"
    if training["frame_file_sha256"]!=digest(frame_path):
        raise ValueError("Released grouped frame changed")
    frames = load(frame_path)
    layout = old["layout"]
    d = layout["full_real_dimension"]
    first,last = layout["full_fft_bin_inclusive"]
    probes = rng(opts["tail_projection_root"],opts["root_roles"]["diagnostic_projection"]).standard_normal(
        (opts["tail_projection_count"],d))
    quantiles = np.array(opts["tail_probs"])
    thresholds = ndtri((1.+quantiles)*.5)
    layers = ("low_acc_only","interior_control","high_shallow_ast_only")
    centers = [next(row for row in registry["centers"] if row["layer"]==label) for label in layers]
    reference_test = predicted(np.eye(2),thresholds,96)
    if np.max(np.abs(reference_test[0]-(1.-quantiles)))>3e-13 or abs(reference_test[1]-.01**2)>3e-13:
        raise RuntimeError("Independent Gaussian known answer failed in tail quadrature")
    result = {}
    for spec in old["windows"]:
        name = spec["id"]
        positions = np.arange(d).reshape(2,last-first+1,6)[:,np.asarray(spec["fft_bins"])-first].ravel()
        window_probe = probes[:,positions]
        window_probe /= np.linalg.norm(window_probe,axis=1,keepdims=True)
        gaussian = predicted(window_probe,thresholds,144)
        np.testing.assert_allclose(gaussian[0],1-np.broadcast_to(quantiles,gaussian[0].shape),atol=3e-13,rtol=0.)
        result[name] = {"D_marginal":gaussian[0].tolist(),"D_joint":gaussian[1],"centers":{},
                        "probe_sha256":sha256(np.ascontiguousarray(window_probe,dtype="<f8")).hexdigest()}
        for record in centers:
            cases = {}
            for seed,run in training["windows"][name]["runs"].items():
                for arm in ("E_group","B","B_noDSM"):
                    manifest = run["arms"][arm]
                    path = reference/manifest["model_file"]
                    if digest(path)!=manifest["model_sha256"]:
                        raise ValueError("Released checkpoint changed")
                    state = load(path)
                    state["axis"] = frames[name+"__axis"]
                    model,_,_ = group_head(state,np.asarray(record["theta"]))
                    coarse = predicted(window_probe,thresholds,96,model)
                    fine = predicted(window_probe,thresholds,144,model)
                    discrepancy = max(float(np.max(np.abs(coarse[0]-fine[0]))),abs(coarse[1]-fine[1]))
                    if discrepancy>1e-8 or np.any(fine[0]<0) or fine[1]<0:
                        raise ArithmeticError("Candidate tail prediction failed quadrature check")
                    cases[f"{arm}-{seed}"] = {
                        "marginal":fine[0].tolist(),"joint":fine[1],
                        "marginal_difference_to_D":(fine[0]-gaussian[0]).tolist(),
                        "joint_difference_to_D":fine[1]-gaussian[1],
                        "cross_order_absolute_difference":discrepancy,
                        "proved_marginal_omitted_frequency_bound":fine[2],
                        "proved_joint_omitted_frequency_bound":fine[3],
                    }
            result[name]["centers"][record["id"]] = {"layer":record["layer"],"models":cases}
    report = {"scope":"predictions only; no new physical observations","windows":result,
              "quantiles":quantiles.tolist(),"orders":[96,144],"conditional_center_ids":[x["id"] for x in centers],
              "registry_sha256":digest(a.registry),"protocol_sha256":digest(a.protocol),
              "legacy_sampling":registry["legacy_sampling"],"sealed":registry["sealed"]}
    with a.out.open("x") as file:
        json.dump(report,file,allow_nan=False,indent=2)
        file.write("\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol","registry","reference","reference-protocol","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    main(parser.parse_args())
