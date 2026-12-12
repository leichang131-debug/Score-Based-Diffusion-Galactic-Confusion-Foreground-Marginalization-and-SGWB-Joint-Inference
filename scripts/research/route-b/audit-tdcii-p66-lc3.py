#!/usr/bin/env python3
"""Generate projected independent TDC II pairs and evaluate LC3 score stencils."""
import argparse
import json
from pathlib import Path
import runpy
import sys
from time import perf_counter

import numpy as np
from scipy.linalg import block_diag, solve_triangular

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]
LC2 = runpy.run_path(str(HERE.with_name("audit-tdcii-p66-lc2.py")))
ARCHIVE = LC2["ARCHIVE"]
RESULTS = ROOT / "results/research/route-b"
CONFIGS = ROOT / "configs/research/route-b"
CONFIG = CONFIGS / "tdcii-p66-lc3.json"
read, write, digest = (LC2[k] for k in ("read", "write", "digest"))


def protocol():
    cfg = read(CONFIG)
    root = RESULTS / "p66-tdcii-lc2"
    for name, key in (("oracle.npz", "lc2_oracle_sha256"), ("verification.json", "lc2_receipt_sha256")):
        if digest(root / name) != cfg[key]:
            raise ValueError(f"Changed LC2 evidence: {name}")
    grid = RESULTS / "p66-tdcii-truth-grid/registry.json"
    if digest(grid) != cfg["grid_registry_sha256"] or cfg["locked_test_access"] or not cfg["sampling_paused"]:
        raise ValueError("LC3 scope changed")
    registry = read(grid)
    truth, bounds = (np.asarray(registry[k]) for k in ("truth", "bounds"))
    overrides = read(CONFIGS / "tdcii-p66-lc2.json")["directions"]
    vectors = {}
    for name in cfg["direction_names"]:
        end = truth.copy()
        for axis, value in overrides[name].items():
            end[int(axis)] = value
        vectors[name] = end - truth
    centers = np.asarray([truth if axis is None else truth + fraction*vectors[axis]
                          for _, axis, fraction in cfg["centers"]])
    h = cfg["h"]
    stencils = centers[:,None,None,None,:] + np.asarray(list(vectors.values()))[None,:,None,None,:] * (
        h*np.asarray(cfg["finite_difference_levels"])[:,None]*np.array([-1,1])[None,:])[None,None,:,:,None]
    if np.any(stencils <= bounds[:,0]) or np.any(stencils >= bounds[:,1]):
        raise ValueError("LC3 requires interior central stencils")
    return cfg, registry, centers, stencils


def rng(namespace, condition, stream, index):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([namespace, condition, stream, index])))


def source_quadratures(ctx, positions, edges, powers):
    """Return the two finite-window branches for the sources that hit the selected bins."""
    from Triangle.TDIFly import TDIFlyGB
    from sgwb_diffusion.physics.foreground import frequency_band_indices
    from sgwb_diffusion.physics.tdcii_convergence import complex_envelope, windowed_branches
    from sgwb_diffusion.physics.tdcii_detector import xyz2_p_strings
    from sgwb_diffusion.physics.tdcii_gb import tdifly_parameters
    _, _, layout, _, driver, orbit, _, catalogue, _, engine, pilot, _, _ = ctx
    bins = layout["rfft_bin_indices"][positions]
    n, dt = layout["fft_samples"], layout["cadence_s"]
    count = layout["raw_samples_per_segment"]
    crop = (count - n)//2
    harmonic = np.arange(-engine["half_period_harmonics"], engine["half_period_harmonics"] + 1)
    hits = np.abs(np.rint(catalogue[:,1]*n*dt).astype(int)[:,None] - bins) <= engine["radius_bins"]
    active = hits.any(axis=1)
    rows = catalogue[active]
    mask = hits[active]
    labels = frequency_band_indices(rows[:,1], edges)
    if np.any(labels < 0) or np.any(labels >= len(powers)):
        raise ValueError("Source outside the frozen calibration bands")
    shape = (len(rows), 2, len(bins), 3)
    a, b = np.empty(shape, complex), np.empty(shape, complex)
    for day in range(2):
        offset = day * count + crop
        detector = TDIFlyGB(orbit, xyz2_p_strings(), driver.time_tcb_s[offset:offset+n],
                            Nsparse=engine["envelope_samples"], drop_points=pilot["waveform_drop_points"])
        for start in range(0, len(rows), engine["batch_size"]):
            take = slice(start, start+engine["batch_size"])
            carriers = rows[take,1]
            waveform = detector(tdifly_parameters(rows[take]), domain="frequency")
            envelope = complex_envelope(waveform, detector, carriers, harmonic)
            left, right = windowed_branches(envelope, carriers, bins[None], harmonic, n, dt)
            a[take,day] = np.where(mask[take,:,None], left, 0.)
            b[take,day] = np.where(mask[take,:,None], right, 0.)
    return a.reshape(len(rows), -1), b.reshape(len(rows), -1), labels


def build(out, cfg, registry, centers, stencil):
    from sgwb_diffusion.physics.foreground import target_band_power
    from sgwb_diffusion.physics.tdcii_finite_window import complex_to_real, stationary_real_covariance
    from sgwb_diffusion.likelihoods.gaussian import spectrum_components

    start = perf_counter()
    sys.path.insert(0, str(ROOT/"scripts/research/route-a"))
    pn = runpy.run_path(str(HERE.with_name("run-tdcii-p6-pn.py")))
    context = pn["load_context"](point_index=1)
    _, _, _, frequency, driver, _, true, catalogue, _, _, _, _, hubble = context
    np.testing.assert_array_equal(true, registry["truth"])
    cache_path = RESULTS.parent / "route-a/p3-tdcii-correlated/finite-window-cache.npz"
    lc2 = read(RESULTS / "p66-tdcii-lc2/oracle.json")
    if digest(cache_path) != lc2["cache_sha256"] or len(catalogue) != lc2["source_count"]:
        raise ValueError("LC2 generator identity mismatch")
    with np.load(cache_path, allow_pickle=False) as f:
        cache = dict(f)
    positions = np.asarray(cfg["positions"])
    np.testing.assert_array_equal(positions, cache["probe_positions"])
    np.testing.assert_array_equal(frequency[positions], cache["frequency_hz"])
    edges, bands, powers = (cache[k] for k in ("band_edges_hz","populated_band_indices","uncut_catalogue_power"))
    all_powers = np.zeros(len(edges)-1)
    all_powers[bands] = powers
    a, b, labels = source_quadratures(context, positions, edges, all_powers)
    if np.any(all_powers[labels] <= 0):
        raise ValueError("Unpopulated source band")
    band_moments = []
    for band in bands:
        ap, bp = a[labels==band], b[labels==band]
        cross = ap.T@bp
        band_moments.append(complex_to_real(ap.conj().T@ap+bp.conj().T@bp, cross+cross.T))
    band_moments = np.asarray(band_moments)
    cached = complex_to_real(cache["galactic_left"], cache["galactic_pseudo"])
    error = LC2["relative"](band_moments, cached)
    max_rel = cfg["component_moment_relative_max"]
    if error > max_rel:
        raise ValueError("The retained source branches disagree with LC2")

    transfer, f = cache["transfer"], cache["stationary_frequency_hz"]
    dt, length = driver.cadence_s, len(driver.time_tcb_s)
    scale = (3*hubble**2 / (4*np.pi**2 * f**3))[:,None,None]
    response = scale*cache["summed_response"]
    ref_freq = cache["reference_frequency_hz"].item()

    def moments(theta):
        band_power = target_band_power(edges, theta[2:6], hubble, ref_freq)
        dwd = np.einsum("b,bij->ij", band_power[bands]/powers, band_moments)
        _, ast, sw = spectrum_components(f, theta)
        return np.stack((
            dwd, theta[0]**2*cache["acc_real_for_code_unit"], theta[1]**2*cache["oms_real_for_code_unit"],
            stationary_real_covariance(transfer, response*ast[:,None,None], length, dt),
            stationary_real_covariance(transfer, response*sw[:,None,None], length, dt),
        ))

    center_cov = np.stack([moments(theta) for theta in centers])
    with np.load(RESULTS / "p66-tdcii-lc2/oracle.npz", allow_pickle=False) as f2:
        base = dict(zip(f2["names"], f2["components"], strict=True))
    overlap = ["truth", *(f"{axis}/{fraction:g}" for _,axis,fraction in cfg["centers"][1:])]
    overlap_errors = {key: LC2["relative"](actual, base[key])
                      for key, actual in zip(overlap, center_cov, strict=True)}
    if max(overlap_errors.values()) > max_rel:
        raise ValueError("Center moments do not reproduce LC2")
    center_weights = [np.sqrt(target_band_power(edges,t[2:6],hubble,ref_freq)[labels]/all_powers[labels])
                      for t in centers]
    stencil_cov = np.stack([moments(theta).sum(axis=0) for theta in stencil.reshape(-1,10)])
    stencil_cov = stencil_cov.reshape(*stencil.shape[:-1], 60, 60)
    np.savez_compressed(out/"simulator.npz", a=a, b=b, center_weights=center_weights, center_cov=center_cov,
                        centers=centers, stencil=stencil, stencil_cov=stencil_cov)
    record = {"config_sha256":digest(CONFIG), "runner_sha256":digest(HERE),
              "archive_sha256":digest(out/"simulator.npz"), "p3_cache_sha256":digest(cache_path),
              "total_catalogue_count":len(catalogue), "sources_touching_selected_bins":len(a),
              "band_covariance_relative_max":error, "lc2_overlap_errors":overlap_errors,
              "wall_seconds":perf_counter()-start, "python":sys.version.split()[0], "numpy":np.__version__}
    write(out/"simulator.json", record)


def raw_projection_moments(target, base, theta, positions, settings):
    from sgwb_diffusion.likelihoods.tdcii_null_basis import XYZ_BASIS
    vectors, center, variance, _ = base.eigen_coordinates(0.)
    W = np.broadcast_to(target.white.matrix, (*target.state.shape, 6))[:,positions]
    root = np.sqrt(variance[:,positions])
    V = vectors[:,positions]
    # Condition raw FFT units with a fixed linear map of the XYZ channels.
    # Interleaved local order is Re XYZ followed by Im XYZ.
    left = block_diag(XYZ_BASIS, -XYZ_BASIS)
    to_local = np.linalg.solve(W, V*root[...,None,:])
    offset = target.white.center
    offset = np.broadcast_to(offset, target.state.shape)[:,positions]
    shift = (np.linalg.solve(W, (V@center[:,positions,:,None]))[...,0]+offset)
    mean_to_u = (left@shift[...,None])[...,0].ravel()
    transform = block_diag(*(left@to_local).reshape(-1,6,6))
    if settings is None:
        return mean_to_u, transform@transform.T, 0
    pred = LC2["affine_marginal"](target, base, theta, positions, settings)
    return mean_to_u+transform@pred["mean"], transform@pred["cov"]@transform.T, pred["nfe"]


def models(out, cfg, registry, stencil):
    import jax
    from sgwb_diffusion.likelihoods.probability_flow import FlowSettings
    jax.config.update("jax_enable_x64", True)
    prep = runpy.run_path(str(HERE.with_name("prepare-tdcii-p66.py")))
    positions = np.asarray(cfg["positions"])
    strict = FlowSettings(**registry["solver"]["strict_comparison"])
    medium = FlowSettings(**registry["solver"]["strict"])
    starts = perf_counter()
    targets, records = [], []
    for index in (0,1):
        key = "G-B-linear"+("-seed2" if index else "")
        entry = registry["bindings"][key]
        contract = entry["contract"]
        actual, _, _, _, target = prep["bind"](ARCHIVE/"observation",registry["protocol"]["observation_id"],
                                                "G","B-linear",contract["generation_sha256"],index)
        if actual != contract or digest(ROOT/entry["receipt_path"]) != entry["receipt_sha256"]:
            raise ValueError("Runtime differs from frozen B target")
        targets.append(target)
        records.append({"weights":actual["weights"],"whitening_sha256":actual["whitening_sha256"],
                        "target_receipt_sha256":entry["receipt_sha256"]})
    outputs, counts = [], []
    for idx, theta in enumerate(stencil.reshape(-1,10)):
        base = targets[0].ref.prepare(theta, targets[0].schedule, whitening=targets[0].white).gaussian
        entries = [raw_projection_moments(targets[0], base, theta, positions, None)]
        for mode in (strict, medium):
            for target in targets:
                entries.append(raw_projection_moments(target, base, theta, positions, mode))
        outputs.append(entries)
        counts.append([entry[2] for entry in entries])
        print(f"{idx+1}/{stencil.size//10} stencil, {perf_counter()-starts:.1f}s", flush=True)
    for i in range(len(outputs)):
        for j in range(len(outputs[i])):
            mean, cov, _ = outputs[i][j]
            if not np.isfinite([*mean, *np.diag(cov)]).all():
                raise ValueError("Non-finite projected model")
    mean = np.asarray([[entry[0] for entry in row] for row in outputs])
    cov = np.asarray([[entry[1] for entry in row] for row in outputs])
    prefix = stencil.shape[:-1]
    np.savez_compressed(out/"models.npz", stencil=stencil, mean=mean.reshape(*prefix,5,60),
                        cov=cov.reshape(*prefix,5,60,60), nfe=np.asarray(counts).reshape(*prefix,5))
    write(out/"models.json", {"config_sha256":digest(CONFIG), "runner_sha256":digest(HERE),
          "archive_sha256":digest(out/"models.npz"),"targets":records,
          "columns":["A_matched","B0_strict","B1_strict","B0_medium","B1_medium"],
          "wall_seconds":perf_counter()-starts,"jax":jax.__version__,"backend":jax.default_backend(),
          "numpy":np.__version__})


def generate(out, cfg, n_per_center, stage):
    from sgwb_diffusion.likelihoods.tdcii_null_basis import XYZ_BASIS

    def raw_transform():
        order = np.arange(60).reshape(2,2,5,3).transpose(1,2,0,3).ravel()
        local = block_diag(XYZ_BASIS,-XYZ_BASIS)
        return block_diag(*([local]*10))[:,np.argsort(order)]

    t = raw_transform()
    with np.load(out/"simulator.npz", allow_pickle=False) as f:
        a,b,weights,covs = [f[k] for k in ("a","b","center_weights","center_cov")]
    models_file = out/"models.npz"
    with np.load(models_file, allow_pickle=False) as f:
        mean, modcov = f["mean"],f["cov"]
    with np.load(out/"simulator.npz", allow_pickle=False) as f:
        oracle_cov = t@f["stencil_cov"]@t.T
    means = np.concatenate((np.zeros_like(mean[...,:1,:]), mean),axis=-2)
    all_covs = np.concatenate((oracle_cov[...,None,:,:],modcov),axis=-3)

    def factor(covariance):
        c = (covariance+covariance.swapaxes(-1,-2))/2
        scale = np.sqrt(np.diagonal(c,axis1=-2,axis2=-1))
        return np.linalg.cholesky(c/scale[...,None,:]/scale[...,:,None]), scale

    start = perf_counter()
    positions = len(cfg["positions"])
    saved_states, saved_density, saved_comp_var = [], [], []
    scope = cfg[f"{stage}_namespace"]
    streams = cfg["component_stream_ids"]
    for ci, (n, weight, components) in enumerate(zip(n_per_center,weights,covs,strict=True)):
        left, right = a*weight[:,None], b*weight[:,None]
        common = np.zeros((n,60))
        variance = []
        for name, c in zip(("ACC","OMS","AST","SW"),components[1:],strict=True):
            L, s = factor(t@c@t.T)
            normals = np.asarray([rng(scope,ci,streams[name],i).standard_normal(60) for i in range(n)])
            draw = (normals@L.T)*s
            variance.append(np.mean(draw**2,axis=0))
            common += draw
        foreground = np.empty((2,n,60))
        for low in range(0,n,cfg["batch_size"]):
            ids = range(low,min(low+cfg["batch_size"],n))
            k = len(ids)
            phase = np.asarray([rng(scope,ci,streams["DWD_phase"],i).uniform(0,2*np.pi,len(a)) for i in ids])
            normals = np.asarray([rng(scope,ci,streams["DWD_gaussian"],i).standard_normal((len(a),2)) for i in ids])
            for law, coeff in enumerate(((normals[...,0]+1j*normals[...,1])/np.sqrt(2),np.exp(1j*phase))):
                data = coeff@left + coeff.conj()@right
                foreground[law,low:low+k] = np.c_[data.real,data.imag]@t.T
        sample = common[None,:,:]+foreground
        L, scale = factor(all_covs[ci])
        diag = np.diagonal(L,axis1=-2,axis2=-1)
        logdet = (2*(np.log(scale)+np.log(diag))).sum(axis=-1)
        loglike = np.empty((*means.shape[1:-1],2,n))
        for address in np.ndindex(means.shape[1:-1]):
            x = (sample - means[(ci,*address)])/scale[(ci,*address)]
            standardized = solve_triangular(L[(ci,*address)],x.reshape(2*n,60).T,lower=True)
            loglike[address] = -.5*(60*np.log(2*np.pi)+logdet[(ci,*address)]
                                   +np.sum(standardized**2,axis=0).reshape(2,n))
        saved_states.append(sample)
        saved_density.append(loglike)
        saved_comp_var.append(variance)
        print(f"{stage} condition {ci}: {n} independent paired observations",flush=True)
    names = {f"states_{i}":a for i,a in enumerate(saved_states)}
    names.update({f"loglike_{i}":a for i,a in enumerate(saved_density)})
    np.savez_compressed(out/f"{stage}.npz", **names, component_sample_variance=np.asarray(saved_comp_var))
    write(out/f"{stage}-cohort.json",{"config_sha256":digest(CONFIG),"runner_sha256":digest(HERE),
           "namespace":scope,"counts":n_per_center,"component_stream_ids":streams,
           "index_range":"0 <= realization_index < registered count at condition_index",
           "n_probes_per_day":positions,"simulator_sha256":digest(out/"simulator.npz"),
           "models_sha256":digest(models_file),"archive_sha256":digest(out/f"{stage}.npz"),
           "wall_seconds":perf_counter()-start})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("build","models","pilot","confirmation"))
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    cfg, registry, centers, stencils=protocol()
    if args.stage=="build":
        build(args.out,cfg,registry,centers,stencils)
    elif args.stage=="models":
        models(args.out,cfg,registry,stencils)
    else:
        if args.stage=="pilot":
            counts=[cfg["pilot_n"]]*len(centers)
        else:
            plan=read(args.out/"confirmation-plan.json")
            if plan["config_sha256"]!=digest(CONFIG) or plan["pilot_sha256"]!=digest(args.out/"pilot.npz"):
                raise ValueError("Confirmation plan must bind the observed pilot")
            counts=plan["counts"]
        generate(args.out,cfg,counts,args.stage)


if __name__=="__main__":
    main()
