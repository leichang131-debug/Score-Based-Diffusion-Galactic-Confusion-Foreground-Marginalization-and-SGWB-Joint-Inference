#!/usr/bin/env python3
"""Audit exact D conditioning and conditional and nuisance-adjusted sound information."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import resource
import runpy
import sys
from time import perf_counter, sleep

import numpy as np
from scipy.linalg import cholesky, eigvalsh, qr, solve_triangular, svd
from scipy.special import expit
from scipy.optimize import lsq_linear

from sgwb_diffusion.likelihoods.tdcii_stationary_spectrum import stationary_component_psds
from sgwb_diffusion.physics.foreground import target_band_power

from tdcii_v193_step062_gaussian import DenseGaussian, balanced_covariance


PROTOCOL = Path("configs/research/route-b/v193-step063/protocol.json")
SPECTRA = Path("results/research/route-b/v193-step0603/spectral-tables.npz")
KERNEL = Path("results/research/route-b/p66-tdcii-lc57/kernel/kernel.npz")
DENSE_SOURCE = Path("scripts/research/route-b/verify-tdcii-v193-step0603-reference.py")
FOREGROUND_MOMENT_PREFIX = "foreground-"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def relative(left, right):
    return float(np.linalg.norm(left-right) / max(np.linalg.norm(right), np.finfo(float).tiny))


def load(path):
    with np.load(path,allow_pickle=False) as source:
        return {name:source[name] for name in source.files}


def symmetric(matrix):
    return .5*(matrix+matrix.T)


def positions(frequencies, bins):
    return np.arange(12*len(frequencies)).reshape(2,len(frequencies),6)[:,bins-frequencies[0]].ravel()


def submatrix(matrix, selector):
    if len(selector) == len(matrix):
        return matrix
    return matrix[np.ix_(selector,selector)]


def whiten_matrix(matrix, dense):
    scaled = matrix / dense.scale[:,None] / dense.scale[None,:]
    half = solve_triangular(dense.lower, scaled, lower=True, check_finite=False, overwrite_b=True)
    white = solve_triangular(dense.lower, half.T, lower=True, check_finite=False, overwrite_b=True).T
    return symmetric(white)


def conditioning(matrix):
    correlation, scale = balanced_covariance(matrix)
    # Common scalar scaling avoids exponential scales without changing the raw condition.
    norm = float(np.max(scale)**2)
    raw_spectrum = eigvalsh(matrix/norm, check_finite=False, overwrite_a=True)
    scaled_spectrum = eigvalsh(correlation, check_finite=False, overwrite_a=True)
    raw_extrema = raw_spectrum[[0,-1]]*norm
    scaled_extrema = scaled_spectrum[[0,-1]]
    check(np.all(raw_extrema>0) and np.all(scaled_extrema>0), "Dense D must be strictly positive definite")
    data = {
        "raw_lambda_min":float(raw_extrema[0]), "raw_lambda_max":float(raw_extrema[1]),
        "raw_condition":float(raw_extrema[1]/raw_extrema[0]),
        "equilibrated_lambda_min":float(scaled_extrema[0]), "equilibrated_lambda_max":float(scaled_extrema[1]),
        "equilibrated_condition":float(scaled_extrema[1]/scaled_extrema[0]),
    }
    return data, raw_extrema, scaled_extrema


def stable_x_minus_log1p(x):
    value = x-np.log1p(x)
    tiny = np.abs(x) < 1e-4
    z = x[tiny]
    value[tiny] = z*z*(.5+z*(-1/3+z*(.25+z*(-.2+z*(1/6-z/7)))))
    return value


def kl_contrast(reference, reference_factor, change):
    """Exact KL(G true || G alternative), with finite-window covariance in both."""
    alt = DenseGaussian.factor(reference-change)
    relative_change = whiten_matrix(change, alt)
    eig = eigvalsh(relative_change.copy(order="F"), check_finite=False, overwrite_a=True)
    check(np.all(np.isfinite(eig)) and eig[0] > -1, "Relative Gaussian spectrum has invalid support")
    kl = .5*float(np.sum(stable_x_minus_log1p(eig)))
    variance = .5*float(eig@eig)
    lower = cholesky(relative_change+np.eye(len(eig)), lower=True, check_finite=False, overwrite_a=True)
    independent_kl = .5*float(np.trace(relative_change)) - float(np.log(lower.diagonal()).sum())
    absolute_logdet_kl = .5*float(np.trace(relative_change)+alt.logdet-reference_factor.logdet)
    result = {"kl_nat":kl,"log_ratio_variance_nat2":variance,"log_ratio_sd_nat":float(np.sqrt(variance)),
              "kl_cholesky_relative_nat":independent_kl, "kl_raw_logdet_nat":absolute_logdet_kl,
              "relative_eigen_min":float(eig[0]),"relative_eigen_max":float(eig[-1])}
    return result, eig


def galaxy_ratios(kernel, theta, h0):
    bins = kernel["populated_band_indices"]
    edges = kernel["band_edges_hz"]
    order = int(kernel["quadrature_order"])
    reference = float(kernel["reference_frequency_hz"])
    ratio = target_band_power(edges,theta[2:6],h0,reference,order)[bins]/kernel["uncut_catalogue_power"]
    a1, alpha1, a2, alpha2 = theta[2:6]
    nodes, weights = np.polynomial.legendre.leggauss(order)
    log_edges = np.log(edges)
    half = np.diff(log_edges)/2
    lnf = log_edges[:-1,None]+half[:,None]*(1+nodes)
    lnx = lnf-np.log(reference)
    power_log_denominator = np.log(10)*a2+alpha2*lnx
    amplitude = np.exp(np.log(10)*a1+alpha1*lnx-np.logaddexp(0,power_log_denominator)-2*lnf)
    measure = amplitude*weights*half[:,None]*(3*h0**2/(4*np.pi**2))
    fraction = expit(power_log_denominator)
    first = np.stack((np.full_like(lnx,np.log(10.)), lnx, -np.log(10.)*fraction, -lnx*fraction))
    independent_ratio = measure.sum(axis=-1)[bins]/kernel["uncut_catalogue_power"]
    derivative = (first*measure).sum(axis=-1)[:,bins]/kernel["uncut_catalogue_power"]
    return ratio, derivative, relative(independent_ratio,ratio)


def stationary_derivatives(table, theta, h0):
    value = stationary_component_psds(table,theta,h0)
    f = table["frequency_hz"]
    ast_shape = np.zeros_like(f)
    ast_shape[1:] = np.log(f[1:]/.001)
    x2 = (f/10**theta[9])**2
    peak_shape = np.log(10)*(-3 + 21*x2/(4+3*x2))
    one = np.ones_like(theta)
    one[:2] = 1.
    output = {
        0:2*theta[0]*stationary_component_psds(table,one,h0)["ACC"] if theta[0] == 0 else 2*value["ACC"]/theta[0],
        1:2*theta[1]*stationary_component_psds(table,one,h0)["OMS"] if theta[1] == 0 else 2*value["OMS"]/theta[1],
        6:np.log(10)*value["AST"],
        7:value["AST"]*ast_shape[:,None,None],
        8:np.log(10)*value["SW"],
        9:value["SW"]*peak_shape[:,None,None],
    }
    return value, output


def verify_derivatives(table, theta, widths, derivative_steps, stationary, kernel, galaxy, h0):
    """Check analytic coefficients independently in the full precision-linear transfer."""
    rows = []
    for step in derivative_steps:
        errors = []
        for i, name in enumerate(("ACC","OMS","GB","GB","GB","GB","AST","AST","SW","SW")):
            shift = np.zeros_like(theta)
            shift[i] = step*widths[i]
            if i in stationary:
                def component(location):
                    return stationary_component_psds(table,location,h0)[name]
                expected = stationary[i]
            else:
                def component(location):
                    return galaxy_ratios(kernel,location,h0)[0]
                expected = galaxy[i-2]
            estimate = (component(theta+shift)-component(theta-shift))/(2*shift[i])
            errors.append(relative(estimate,expected))
        rows.append(errors)
    return np.asarray(rows)


def convert_covariance(psd, nraw, nfft, bins, cadence, operator):
    return operator(psd.conj()/(2*cadence),nraw,nfft,bins)


def linear_combination(weights, inputs):
    output = np.zeros(inputs[0].shape)
    buffer = np.empty_like(output)
    for weight, covariance in zip(weights,inputs,strict=True):
        np.multiply(covariance,weight,out=buffer)
        output += buffer
    return output


def save_array(path, value):
    temporary = path.with_suffix(".writing.npy")
    np.save(temporary,value)
    temporary.rename(path)


def pack_symmetric(matrix, destination):
    # Off-diagonal entries appear twice under a trace; diagonal entries appear once.
    dimension = len(matrix)
    offset = 0
    inverse_root_two = 1/np.sqrt(2)
    for row in range(dimension):
        destination[offset:offset+row] = matrix[row,:row]
        destination[offset+row] = matrix[row,row]*inverse_root_two
        offset += row+1


def qr_witness(store, batch):
    """TSQR across covariance entries preserves small nuisance singular directions."""
    rank = store.shape[1]
    stacked = None
    for first in range(0,len(store),batch):
        block = store[first:first+batch]
        if len(block) < rank:
            stacked = np.vstack((stacked,block))
            break
        r, = qr(block,mode="r",check_finite=False,overwrite_a=False)
        r = r[:rank]
        stacked = r if stacked is None else qr(
            np.vstack((stacked,r)),mode="r",check_finite=False,overwrite_a=True)[0][:rank]
    return qr(stacked,mode="r",check_finite=False,overwrite_a=True)[0][:rank]


def nuisance_gram(r, nuisance_indices, sound_indices, cutoffs, main):
    nuisance = r[:,nuisance_indices]
    sound = r[:,[*sound_indices,10,11]]
    u, singular, vh = svd(nuisance,full_matrices=False,check_finite=False)
    reference = sound.T@sound
    results, matrices, residuals = [], [], []
    for cutoff in cutoffs:
        retain = singular > cutoff*singular[0]
        supported = u[:,retain]
        residual = sound-supported@(supported.T@sound)
        efficient = residual.T@residual
        eig = eigvalsh(efficient[:2,:2])
        residual_error = float(np.linalg.norm(supported.T@residual)/max(np.linalg.norm(sound),np.finfo(float).tiny))
        name = {"cutoff_relative_to_maximum_nuisance_singular":cutoff,
                "retained_nuisance_rank":int(retain.sum()),
                "efficient_sw_fisher":efficient[:2,:2].tolist(),
                "efficient_sw_fisher_eigenvalues":eig.tolist(),
                "efficient_vs_fixed_trace_fraction":float(np.trace(efficient[:2,:2])/np.trace(reference[:2,:2])),
                "remove_sw_local_quadratic_kl":float(.5*efficient[2,2]),
                "shift_peak_local_quadratic_kl":float(.5*efficient[3,3]),
                "projection_relative_residual":residual_error}
        results.append(name)
        matrices.append(efficient)
        residuals.append(residual_error)
    selected = results[list(cutoffs).index(main)]
    return {"fixed_nuisance_sw_fisher":reference[:2,:2].tolist(),
            "remove_sw_fixed_local_quadratic_kl":float(.5*reference[2,2]),
            "shift_peak_fixed_local_quadratic_kl":float(.5*reference[3,3]),
            "main":selected,"threshold_sensitivity":results}, singular, vh, np.stack(matrices), np.asarray(residuals)


def constructive_bound(center, registry, r, features, endpoint, conditional):
    """Construct any feasible exact alternative, so its KL upper-bounds the profile."""
    theta = np.asarray(center["theta"])
    prior = np.asarray(registry["prior_bounds"])
    columns = np.array([0,1,2,6])
    bounds = prior[columns]
    widths = np.diff(bounds,axis=1).ravel()
    # These four physical changes are exact scalar changes to frozen component matrices.
    maps = np.column_stack((2*theta[:2]*widths[:2],np.square(theta[:2])))
    check(np.all(maps[:,0]>0),"Constructive nuisance fit requires positive baseline ACC and OMS")
    limits_first = (np.square(bounds[:2])-maps[:,1,None])/maps[:,0,None]
    limits_log = np.expm1(np.log(10)*(bounds[2:]-theta[columns[2:],None]))/(np.log(10)*widths[2:,None])
    limits = np.vstack((limits_first,limits_log))
    ls = lsq_linear(r[:,columns],r[:,endpoint],bounds=(limits[:,0],limits[:,1]),method="bvls",tol=1e-12)
    check(ls.success and np.isfinite(ls.x).all(),"Deterministic candidate fit failed")
    changed = theta.copy()
    changed[:2] = np.sqrt(maps[:,1] + maps[:,0]*ls.x[:2])
    changed[columns[2:]] += np.log1p(np.log(10)*widths[2:]*ls.x[2:])/np.log(10)
    check(np.all(changed >= prior[:,0]-1e-13) and np.all(changed <= prior[:,1]+1e-13),
          "Constructive finite candidate escaped its prior box")
    d = (np.sqrt(8*len(features)+1).item()-1)/2
    d = int(float(d))
    change = np.empty((d,d),dtype=np.float64,order="F")
    offset = 0
    for i in range(d):
        delta = features[offset:offset+i+1,columns] @ ls.x - features[offset:offset+i+1,endpoint]
        change[:i,i] = delta[:-1]
        change[i,i] = delta[-1]*np.sqrt(2)
        offset += i+1
    check(offset==len(features),"Projection matrix packing changed")
    eig = eigvalsh(change,lower=False,check_finite=False,overwrite_a=True)
    check(eig[0]>-1,"Finite feasible alternative must remain positive definite")
    contrast = -eig/(1+eig)
    kl = .5*float(np.sum(stable_x_minus_log1p(contrast)))
    return {"nuisance_indices":columns.tolist(),"nuisance_parameters":changed[columns].tolist(),
            "active_prior_bounds":ls.active_mask.tolist(),"score_coefficient":ls.x.tolist(),
            "candidate_kl_nat":kl,"fixed_kl_nat":conditional,"best_feasible_kl_upper_bound_nat":min(conditional,kl),
            "quadratic_objective_at_candidate":float(ls.cost),
            "scope":"Feasible alternatives from four amplitude changes in the frozen prior box. Exact Gaussian Kullback-Leibler evaluation with nuisance shifts; upper bound on the best finite profile divergence."},eig


def analyze_center(plan, center, d_path, components, scratch, frequencies):
    bank, registry = plan["ladders"], plan["sound"]
    cutoffs, main_cutoff = registry["fisher_relative_svd_cutoffs"], registry["fisher_main_cutoff"]
    nuisance_indices, sound_indices = registry["nuisance_indices"],registry["sound_indices"]
    center_id = center["id"]
    matrix = np.load(d_path,allow_pickle=False,mmap_mode="r")
    assert matrix.shape == (len(frequencies)*12,)*2
    # Shared linear components are combined with Galaxy in the same selected chart.
    response_fields = {"remove_sw":10,"shift_peak":11}
    arrays = {}
    windows = {}
    path = scratch/"packed-vectors.dat"
    for window in (win for tier in bank for win in tier["windows"]):
        win_id = window["id"]
        before = perf_counter()
        prefix = f"{center_id}__{win_id}__"
        bins = np.asarray(window["fft_bins"])
        selector = positions(frequencies,bins)
        d = len(selector)
        covariance = submatrix(matrix,selector)
        dense = DenseGaussian.factor(covariance)
        cond, raw, scaled = conditioning(covariance)
        arrays.update({prefix+"raw_eigen_extrema":raw,prefix+"scaled_eigen_extrema":scaled})
        sound_kl = {}
        features = np.memmap(path,dtype=np.float64,mode="w+",shape=(d*(d+1)//2,12))
        for j, field in enumerate(components):
            if isinstance(field,tuple):
                weights, raw_moments = field
                change = linear_combination(weights,[submatrix(value,selector) for value in raw_moments])
            else:
                change = submatrix(field,selector)
            white = whiten_matrix(change,dense)
            pack_symmetric(white,features[:,j])
            if j in response_fields.values():
                name = "remove_sw" if j == 10 else "shift_peak"
                values, eig = kl_contrast(covariance,dense,change)
                sound_kl[name] = values
                arrays[prefix+("kl_eig_remove" if j == 10 else "kl_eig_shift")] = eig
            del change, white
        factor = qr_witness(features,65536)
        finite_bounds = {}
        for name,j in response_fields.items():
            candidate, eigen = constructive_bound(center,registry,factor,features,j,sound_kl[name]["kl_nat"])
            finite_bounds[name] = candidate
            arrays[prefix+("feasible_relative_eig_remove" if j==10 else "feasible_relative_eig_shift")] = eigen
        del features
        path.unlink()
        gram = factor.T@factor
        nuisance, singular, right, efficient, residual = nuisance_gram(
            factor,nuisance_indices,sound_indices,cutoffs,main_cutoff)
        arrays.update({prefix+key:value for key,value in {
            "gram":gram,"qr_r":factor,"nuisance_singular":singular,"nuisance_right":right,
            "efficient_gram":efficient,"nuisance_projection_residual":residual,
            "kl_independent":np.array([sound_kl[key]["kl_cholesky_relative_nat"] for key in response_fields])
        }.items()})
        windows[win_id] = {"dimension":d,"fft_bins":bins.tolist(),"conditioning":cond,
                           "sound_KL":sound_kl,"nuisance":nuisance,
                           "feasible_endpoint_upper_bounds":finite_bounds,
                           "wall_seconds":perf_counter()-before}
        print(f"{center_id} {win_id}: condition {cond['equilibrated_condition']:.5g}, "
              f"SW removal KL {sound_kl['remove_sw']['kl_nat']:.5g} nat ({perf_counter()-before:.1f}s)",flush=True)
    return arrays, windows


def bank_path(path, node, center):
    check(node["theta"] == center["theta"], f"Covariance bank center differs: {center['id']}")
    candidate = path/node["file"]
    check(digest(candidate)==node["sha256"], f"Covariance bank matrix changed: {center['id']}")
    return candidate


def stationary_cache(config, table, root, centers):
    started = perf_counter()
    cfg = config["layout"]
    h0 = float(table["hubble_si"])
    frequency_bins = np.arange(cfg["full_fft_bin_inclusive"][0],cfg["full_fft_bin_inclusive"][1]+1)
    deposit = runpy.run_path(str(DENSE_SOURCE))["dense_band_periodic"]
    cadence = cfg["cadence_s"]
    settings = (cfg["raw_samples_per_day"],cfg["fft_samples"],frequency_bins,cadence,deposit)

    def output(tag,spectrum):
        path = root/f"{tag}.npy"
        save_array(path,convert_covariance(spectrum,*settings))
        print(f"cached exact covariance component {tag}",flush=True)
        return path

    default = np.asarray(centers[0]["theta"],dtype=float).copy()
    default[:2] = 1.
    default[8] = 0.
    default[9] = np.log10(config["sound"]["shifted_peak_hz"])
    shared = stationary_component_psds(table,default,h0)
    prototypes = [output(name,shared[key]) for name,key in
                  zip(("unit-acc","unit-oms","shifted-peak-unit"),("ACC","OMS","SW"),strict=True)]
    for i,center in enumerate(centers):
        theta = np.asarray(center["theta"])
        components, derivatives = stationary_derivatives(table,theta,h0)
        for key, value in (
            ("ast",components["AST"]),("ast-shape",derivatives[7]),
            ("sw",components["SW"]),("sw-peak",derivatives[9]),
        ):
            output(f"center-{i:02d}-{key}", value)
    return prototypes, frequency_bins, perf_counter()-started


def preflight(protocol, freeze):
    config = read(protocol)
    registered = read(freeze)
    check(registered["passed"] and registered["protocol_sha256"] == digest(protocol),
          "The prepublished 06.3 freeze changed")
    check(config["legacy_sampling"] == {"LC5.9_formal_paused":True,"P6.6.6_original_paused":True}
          and config["held_out_physical_confirmation_opened"] is False, "Out-of-scope protocol")
    for path, declared in config["pinned_repository_sha256"].items():
        check(digest(Path(path)) == declared, f"Pinned input changed: {path}")
    return config


def load_moments(directory, bank_receipt, config, populated_bands):
    # The preceding source stream publishes a compact receipt and seven full matrices.
    candidates = sorted(directory.glob("foreground-*.npy"))
    check(len(candidates)==len(populated_bands),"Incomplete set of full-band foreground moments")
    receipts = sorted(directory.glob("*.json"))
    parent_hash = bank_receipt["foreground_moments_receipt_sha256"]
    matched = [path for path in receipts if digest(path)==parent_hash]
    check(len(matched)==1,"Missing or changed foreground receipt")
    receipt = matched[0]
    schema = read(receipt)
    hashes = set()
    def register(payload):
        if isinstance(payload,dict):
            for value in payload.values():
                register(value)
        elif isinstance(payload,list):
            for value in payload:
                register(value)
        elif isinstance(payload,str) and len(payload)==64:
            hashes.add(payload)
    register(schema)
    actual = [digest(p) for p in candidates]
    check(all(value in hashes for value in actual),"A foreground moment file changed")
    source_count = config["foreground"]["source_ids_count"]
    check(source_count==bank_receipt["source_count"],"Covariance bank source count differs")
    return [np.load(p,allow_pickle=False,mmap_mode="r") for p in candidates],receipt


def slim(array, scalar):
    return (np.array([scalar]),[array])


def covariance_components(center, bank_index, kernels, input_prototypes, base_dir, prior_width):
    theta = np.asarray(center["theta"])
    weights, derivatives, foreground, h0 = kernels
    acc, oms, shifted_peak = input_prototypes
    suffixes = ("ast","ast-shape","sw","sw-peak")
    ast, ast_shape, sw, sw_peak = (np.load(base_dir/f"center-{bank_index:02d}-{name}.npy",
        mmap_mode="r",allow_pickle=False) for name in suffixes)
    components = [
        slim(acc,2*theta[0]*prior_width[0]),slim(oms,2*theta[1]*prior_width[1]),
        *((row*width,foreground) for row,width in zip(derivatives,prior_width[2:6],strict=True)),
        slim(ast,np.log(10)*prior_width[6]),slim(ast_shape,prior_width[7]),
        slim(sw,np.log(10)*prior_width[8]),slim(sw_peak,prior_width[9]),sw,
        (np.array([1.,-10**theta[8]]),[sw,shifted_peak]),
    ]
    reconstructed_weights = np.r_[np.square(theta[:2]),weights,1.,1.]
    reconstructed = linear_combination(reconstructed_weights,[acc,oms,*foreground,ast,sw])
    return components, reconstructed


def run(protocol, freeze, matrix_directory, foreground_directory, output, cache):
    start = perf_counter()
    config = preflight(protocol,freeze)
    centers = config["centers"]
    spectra, kernel = load(SPECTRA),load(KERNEL)
    h0 = float(spectra["hubble_si"])
    prior_bounds = np.asarray(config["sound"]["prior_bounds"],dtype=float)
    prior_width = np.diff(prior_bounds,axis=1)[:,0]
    output.mkdir(parents=True,exist_ok=False)
    cache.mkdir(parents=True,exist_ok=False)
    shared, frequencies, preparation = stationary_cache(config,spectra,cache,centers)
    bankfile = matrix_directory/"covariance-bank.json"
    deadline = perf_counter()+900
    while not bankfile.is_file():
        check(perf_counter()<deadline,"Timed out waiting for the 06.3 covariance bank")
        sleep(3)
    elapsed_after_prep = perf_counter()
    raw_archive = read(bankfile)
    check(raw_archive["protocol_sha256"] == digest(protocol)
          and raw_archive["input_freeze_sha256"] == digest(freeze), "Wrong 06.3 dense D bank")
    check(len(raw_archive["nodes"]) == len(centers), "Wrong dense D center count")
    moment_matrices, moment_receipt = load_moments(foreground_directory,raw_archive,config,
          kernel["populated_band_indices"])
    shared_arrays = tuple(np.load(path,allow_pickle=False,mmap_mode="r") for path in shared)
    arrays, reports = {}, {}
    for index, center in enumerate(centers):
        begin = perf_counter()
        theta = np.asarray(center["theta"])
        check(np.all(theta>=prior_bounds[:,0]) and np.all(theta<=prior_bounds[:,1]),"Center escapes the frozen prior")
        d_path = bank_path(matrix_directory,raw_archive["nodes"][index],center)
        ratio, galaxy, ratio_replay = galaxy_ratios(kernel,theta,h0)
        _, stationary = stationary_derivatives(spectra,theta,h0)
        fd = verify_derivatives(spectra,theta,prior_width,config["sound"]["derivative_prior_steps"],
                                stationary,kernel,galaxy,h0)
        inputs = ratio,galaxy,moment_matrices,h0
        components, reconstructed = covariance_components(center,index,inputs,shared_arrays,cache,prior_width)
        bank_matrix = np.load(d_path,allow_pickle=False,mmap_mode="r")
        decomposition = relative(reconstructed,bank_matrix)
        del reconstructed,bank_matrix
        check(decomposition <= config["acceptance"]["covariance_relative_max"],
              f"Source plus stationary covariance closure failed: {center['id']}: {decomposition}")
        prefix = center["id"]+"__"
        arrays[prefix+"derivative_fd_relative"] = fd
        arrays[prefix+"galaxy_power_ratio"] = ratio
        arrays[prefix+"galaxy_power_derivatives"] = galaxy
        one, by_win = analyze_center(config,center,d_path,components,cache,frequencies)
        arrays.update(one)
        reports[center["id"]] = {
            "theta":theta.tolist(),
            "center_role":center["role"],
            "covariance_bank_entry_sha256": raw_archive["nodes"][index]["sha256"],
            "component_assembly_relative_error":decomposition,
            "foreground_band_quadrature_replay_relative":ratio_replay,
            "coefficient_derivative_fd_relative_by_step":fd.tolist(),
            "windows":by_win,"wall_seconds":perf_counter()-begin,
        }
        print(f"{center['id']} complete after {perf_counter()-begin:.1f}s",flush=True)
    witness = output/"sound-information.npz"
    np.savez_compressed(witness,**arrays)
    info = {
        "stage":"v1.9.3 06.3 exact D sound diagnostics",
        "protocol_sha256":digest(protocol),"input_freeze_sha256":digest(freeze),
        "covariance_bank_sha256":digest(bankfile),"foreground_moments_receipt_sha256":digest(moment_receipt),
        "runner_sha256":digest(Path(__file__)),"sound_information_npz_sha256":digest(witness),
        "stationary_tables_sha256":digest(SPECTRA),"foreground_kernel_sha256":digest(KERNEL),
        "fixed_peak_shift_hz":config["sound"]["shifted_peak_hz"],
        "fisher_prior_widths":prior_width.tolist(),
        "gaussian_score_covariance":"0.5 tr(W C_i W^T W C_j W^T); i are prior-width rescaled on the ten-parameter chart",
        "conditional_kl_scope":"exact Gaussian finite alternative with all non-SW parameters fixed",
        "nuisance_scope":"local tangent projection with 8 nuisance columns and fixed singular-value cuts; projected endpoint covariance norm is quadratic, not finite profile",
        "stationary_component_prep_seconds":preparation,"center_diagnostics_seconds":perf_counter()-elapsed_after_prep,
        "wall_seconds":perf_counter()-start,
        "peak_rss_bytes":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024),
        "threads":{name:os.environ.get(name) for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS")},
        "legacy_sampling":config["legacy_sampling"],"held_out_physical_confirmation_opened":False,
        "centers":reports,
    }
    with (output/"sound-information.json").open("x") as stream:
        json.dump(info,stream,indent=2,allow_nan=False)
        stream.write("\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=PROTOCOL)
    parser.add_argument("--freeze",type=Path,default=Path("results/research/route-b/v193-step063/input-freeze.json"))
    parser.add_argument("--matrices",type=Path,required=True)
    parser.add_argument("--foreground",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--cache",type=Path,required=True)
    args=parser.parse_args()
    run(args.protocol,args.freeze,args.matrices,args.foreground,args.out,args.cache)


if __name__=="__main__":
    main()
