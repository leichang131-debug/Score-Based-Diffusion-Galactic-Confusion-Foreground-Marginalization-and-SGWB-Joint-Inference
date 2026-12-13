#!/usr/bin/env python3
"""LC5.1–3 diagnostics on the frozen TDC II G/P generator."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import runpy
import sys
from time import perf_counter

import numpy as np
import scipy
from scipy.linalg import cholesky, solve_triangular, cho_solve

ROOT = Path.cwd()
SCRIPTS = ROOT / "scripts/research/route-b"
CONFIG = ROOT / "configs/research/route-b/tdcii-p66-lc5.json"
REPORT = ROOT / "results/research/route-b/p66-tdcii-lc5"
LC3 = runpy.run_path(str(SCRIPTS / "audit-tdcii-p66-lc3.py"))
read, write, digest = [LC3[key] for key in ("read", "write", "digest")]
from sgwb_diffusion.likelihoods.tdcii_null_basis import XYZ_BASIS

COMPONENTS = ("ACC", "OMS", "AST", "SW")
START = perf_counter()


def fail_unless(condition, reason):
    if not condition:
        raise ValueError(reason)


def usage():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(wall_seconds=perf_counter()-START,
                peak_rss_bytes=rss * (1 if sys.platform == "darwin" else 1024),
                machine=platform.machine(), system=platform.platform(),
                python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                threads=os.environ.get("OPENBLAS_NUM_THREADS"))


def receipt(out, stage, cfg, **details):
    resources = usage()
    fail_unless(resources["peak_rss_bytes"] <= cfg["budget"]["peak_rss_gib"]*1024**3, "RSS budget")
    fail_unless(resources["wall_seconds"] <= cfg["budget"]["stage_seconds"], "wall budget")
    write(out/f"{stage}.json", dict(config_sha256=digest(CONFIG), code_sha256=digest(Path(__file__)),
                                     registration_sha256=digest(REPORT/"protocol.md"),
                                     resources=resources, **details))


def setup():
    cfg = read(CONFIG)
    lc3, registry, old, _ = LC3["protocol"]()
    directions = (old[1:] - old[0]) / 0.75
    fractions = [cfg["new_center"]["fractions"][n] for n in lc3["direction_names"]]
    center = old[0] + np.asarray(fractions) @ directions
    h = np.asarray(cfg["stencil_h"])
    theta = np.vstack((center, (center + directions[:, None, None] *
                     (h[:, None] * [-1, 1])[None, :, :, None]).reshape(-1, 10)))
    bounds = np.asarray(registry["bounds"])
    fail_unless(np.all((bounds[:, 0] < theta) & (theta < bounds[:, 1])), "interior stencil")
    fail_unless(all(not np.array_equal(center, x) for x in old), "fresh center")
    forbidden = [lc3["pilot_namespace"], lc3["confirmation_namespace"]]
    forbidden += list(read(CONFIG.with_name("tdcii-p5-cohort.json"))["seed_namespaces"].values())
    plan = read(CONFIG.with_name("tdcii-p6-matrix.json"))
    forbidden += [v["namespace"] for v in plan["cohorts"].values() if "namespace" in v]
    namespaces = [cfg[key]["namespace"] for key in ("diagnostic", "reserved")]
    fail_unless(len(set(namespaces)) == 2 and not set(namespaces) & set(forbidden), "RNG overlap")
    fail_unless(cfg["p6_long_chains_paused"] and not cfg["locked_test_access"], "scope")
    return cfg, registry, theta, sorted(set(forbidden))


def sym(array):
    return (array + array.swapaxes(-1, -2)) * 0.5


def pack(fft):
    """Local ordering is Re(U XYZ), -Im(U XYZ), per day and frequency."""
    values = fft @ XYZ_BASIS.T
    return np.concatenate((values.real, -values.imag), axis=-1)


def source_model(ctx, theta, cache, cfg):
    """Build band moments and paired foregrounds with sparse support at each carrier."""
    from Triangle.TDIFly import TDIFlyGB
    from sgwb_diffusion.physics.foreground import frequency_band_indices, target_band_power
    from sgwb_diffusion.physics.tdcii_convergence import complex_envelope, windowed_branches
    from sgwb_diffusion.physics.tdcii_detector import xyz2_p_strings
    from sgwb_diffusion.physics.tdcii_gb import tdifly_parameters

    _, _, layout, freq, driver, orbit, _, rows, _, engine, pilot, _, hubble = ctx
    bins = layout["rfft_bin_indices"]
    nfft, dt, count = layout["fft_samples"], layout["cadence_s"], layout["raw_samples_per_segment"]
    crop = (count-nfft)//2
    n = cfg["diagnostic"]["count"]
    tags = cfg["components"]
    rng = LC3["rng"]
    key = cfg["diagnostic"]["namespace"]
    phases = [rng(key, 0, tags["DWD_phase"], i) for i in range(n)]
    normals = [rng(key, 0, tags["DWD_gaussian"], i) for i in range(n)]
    edges, bands, powers = (cache[name] for name in
                            ("band_edges_hz", "populated_band_indices", "uncut_catalogue_power"))
    source_band = frequency_band_indices(rows[:, 1], edges)
    of_band = {int(band): i for i, band in enumerate(bands)}
    ratios = target_band_power(edges, theta[:, 2:6], hubble,
                               cache["reference_frequency_hz"].item())[:, bands] / powers
    nearest = np.rint(rows[:, 1]*nfft*dt).astype(int)
    groups = np.unique(np.column_stack((nearest, source_band)), axis=0)
    d = len(freq)*12
    moments = np.zeros((len(bands), d, d))
    states = np.zeros((2, n, d))
    generators = [TDIFlyGB(orbit, xyz2_p_strings(),
                            driver.time_tcb_s[j*count+crop:j*count+crop+nfft],
                            Nsparse=engine["envelope_samples"], drop_points=pilot["waveform_drop_points"])
                  for j in range(2)]
    harmonic = np.arange(-engine["half_period_harmonics"], engine["half_period_harmonics"]+1)

    # Independent action probe and overlap with the archived five-bin DWD moments.
    direction = np.random.default_rng(261266053).normal(size=d)
    actions = np.zeros((len(bands), d))
    branch_errors = []
    for carrier, band in groups:
        local = bins[np.abs(bins-carrier) <= engine["radius_bins"]]
        if not len(local):
            continue
        selection = np.flatnonzero((nearest == carrier) & (source_band == band))
        pos = local - bins[0]
        indices = np.arange(d).reshape(2, len(bins), 6)[:, pos].ravel()
        block = moments[of_band[band]]
        probe = direction[indices]
        for first in range(0, len(selection), engine["batch_size"]):
            subset = rows[selection[first:first+engine["batch_size"]]]
            signals = [complex_envelope(gen(tdifly_parameters(subset), domain="frequency"), gen,
                                        subset[:, 1], harmonic) for gen in generators]
            ab = [windowed_branches(env, subset[:, 1], local[None], harmonic, nfft, dt) for env in signals]
            a, b = (np.stack(parts, axis=1) for parts in zip(*ab, strict=True))
            c, s = (pack(v).reshape(len(subset), -1) for v in (a+b, 1j*(a-b)))
            block[np.ix_(indices, indices)] += (c.T @ c + s.T @ s)*0.5
            actions[of_band[band], indices] += (c.T @ (c @ probe) + s.T @ (s @ probe))*0.5
            phase = np.array([r.uniform(0, 2*np.pi, len(subset)) for r in phases])
            z = np.array([r.standard_normal((len(subset), 2)) for r in normals])/np.sqrt(2)
            weight = np.sqrt(ratios[0, of_band[band]])
            states[0][:, indices] += weight*(z[..., 0] @ c + z[..., 1] @ s)
            states[1][:, indices] += weight*(np.cos(phase) @ c + np.sin(phase) @ s)
            if not branch_errors:
                coeff = np.exp(1j*phase[0])
                direct = pack(coeff[:,None,None,None]*a+coeff.conj()[:,None,None,None]*b)
                alt = (np.cos(phase[0])[:,None]*c + np.sin(phase[0])[:,None]*s).reshape(direct.shape)
                branch_errors.append(float(np.max(np.abs(direct-alt))/np.max(np.abs(direct))))
    checks = dict(source_quadrature_identity=max(branch_errors),
                  source_action_error=relative_peak(moments @ direction, actions))
    return moments, ratios, states, checks


def relative_peak(actual, expected):
    return float(np.max(np.abs(actual-expected))/np.max(np.abs(expected)))


def project_stationary(transfer, psd, length, dt):
    """Evaluate each real channel-pair Gram using complex cross spectra."""
    n = len(transfer)
    cov = np.empty((n, 3, n, 3))
    for i in range(3):
        for j in range(i, 3):
            v = np.ascontiguousarray(transfer * psd[:, i, j].conj())
            block = (transfer.conj() @ v.T).real/(length*dt)
            cov[:, i, :, j] = block
            cov[:, j, :, i] = block.T
    return cov.reshape(n*3, n*3)


def psd_action(transfer, psd, vector, length, dt):
    """Apply the spectral operator without first constructing its Gram matrix."""
    freqs = transfer.T @ vector.reshape(-1, 3)
    weighted = np.einsum("fij,fj->fi", psd.conj(), freqs)
    return ((transfer.conj() @ weighted).real/(length*dt)).ravel()


def physical(out, cfg, theta):
    from sgwb_diffusion.data.tdcii_preprocessing import tdcii_spectra
    from sgwb_diffusion.likelihoods.gaussian import spectrum_components
    from sgwb_diffusion.physics.tdcii_detector import midpoint_sensitivity, snapshot_xyz_tables
    from sgwb_diffusion.physics.tdcii_finite_window import complex_to_real, real_fft_projection
    from sgwb_diffusion.physics.tdcii_pair import draw_stationary_xyz
    from sgwb_diffusion.physics.tdcii_sgwb import sgwb_xyz_psd

    pn = runpy.run_path(str(SCRIPTS/"run-tdcii-p6-pn.py"))
    ctx = pn["load_context"](point_index=1)
    _, _, layout, frequency, driver, orbit, _, rows, _, _, _, pair, hubble = ctx
    fail_unless(len(rows)==218547 and len(frequency)==395, "frozen simulator dimension")
    cache_path = LC3["RESULTS"].parent/"route-a/p3-tdcii-correlated/finite-window-cache.npz"
    cache_record = read(cache_path.with_name("cache-build.json"))
    fail_unless(digest(cache_path)==cache_record["cache"]["sha256"], "finite-window cache")
    with np.load(cache_path, allow_pickle=False) as archive:
        cache = dict(archive)
    moments, ratios, states, checks = source_model(ctx, theta, cache, cfg)
    print(f"Catalogue moments and foreground draws built in {perf_counter()-START:.1f}s", flush=True)
    n, dt = len(driver.time_tcb_s), driver.cadence_s
    nb = len(frequency)
    # Segregated projected Re and Im rows, and permutation to local block order.
    order = np.arange(nb*12).reshape(2, 2, nb, 3).transpose(1, 2, 0, 3).ravel()
    sign = np.tile([1,1,1,-1,-1,-1],nb*2)
    tf = np.fft.rfft(real_fft_projection(layout, np.arange(nb)), axis=-1)[:, 1:-1].copy()
    np.testing.assert_array_equal(np.fft.rfftfreq(n, dt)[1:-1], cache["stationary_frequency_hz"])
    f = cache["stationary_frequency_hz"]
    psi = np.arange(nb*12).reshape(2,nb,6)[:,cfg["probes"]].ravel()
    u = np.kron(np.eye(20), XYZ_BASIS)
    probe_order = np.arange(60).reshape(2,2,5,3).transpose(1,2,0,3).ravel()
    map_probe = u[probe_order]*np.tile([1,1,1,-1,-1,-1],10)[:,None]
    dwd_original = complex_to_real(cache["galactic_left"], cache["galactic_pseudo"])
    checks["five_bin_dwd"] = relative_peak(moments[:,psi[:,None],psi],
                                            map_probe @ dwd_original @ map_probe.T)
    projection_rows = psi.reshape(-1,3)[:,0]//3
    raw_fft_rows = order[::3]//3
    overlap = tf[raw_fft_rows[projection_rows]] * sign[::3][projection_rows,None]
    expected_transfer = cache["transfer"][probe_order[::3]//3] * np.tile([1,-1],10)[:,None]
    checks["five_bin_transfer"] = relative_peak(overlap, expected_transfer)

    nodes, weights = np.polynomial.legendre.leggauss(pair["sky_quadrature"]["latitude_nodes"])
    nlon = pair["sky_quadrature"]["longitude_nodes"]
    sky = [(2*np.pi*i/nlon,np.arcsin(x),w/(2*nlon)) for i in range(nlon) for x,w in zip(nodes,weights)]
    tables = snapshot_xyz_tables(midpoint_sensitivity(orbit, driver.time_tcb_s[0], n*dt), f, sky)
    base = [tables["acc_transfer"]*1e-30, tables["oms_transfer"]*1e-24]
    _, ast, sw = spectrum_components(f, theta[0])
    raw_psd = [theta[0,0]**2*base[0], theta[0,1]**2*base[1],
               sgwb_xyz_psd(f,ast,tables["response"],hubble), sgwb_xyz_psd(f,sw,tables["response"],hubble)]
    for name, psd in zip(COMPONENTS,raw_psd,strict=True):
        for i in range(len(states[0])):
            rng = LC3["rng"](cfg["diagnostic"]["namespace"],0,cfg["components"][name],i)
            xyz = draw_stationary_xyz(rng,psd,n,dt).reshape(2,-1,3)
            states[:,i] += pack(tdcii_spectra(xyz, layout).fft_xyz).ravel()

    def local(c):
        return c[order[:,None],order]*sign[:,None]*sign

    def project(psd):
        stable = XYZ_BASIS @ psd @ XYZ_BASIS.T
        return local(project_stationary(tf, stable, n, dt))

    stationary = {}
    for i, psd in enumerate(base):
        name = COMPONENTS[i]
        stationary[name] = project(psd)
        archived = cache[f"{name.lower()}_real_for_code_unit"]
        checks[f"five_bin_{name}"] = relative_peak(stationary[name][np.ix_(psi,psi)],
                                                    map_probe @ archived @ map_probe.T)
    action_probe = np.random.default_rng(261266054).normal(size=nb*12)
    action = np.zeros((len(theta),nb*12))
    np.save(out/"action-probe.npy",action_probe)
    dwd = np.empty_like(stationary["ACC"])
    for i, t in enumerate(theta):
        _, ast, sw = spectrum_components(f,t)
        total = t[0]**2*stationary["ACC"]+t[1]**2*stationary["OMS"]
        np.einsum("b,bij->ij", ratios[i], moments, out=dwd)
        total += dwd
        base_psd = t[0]**2*base[0]+t[1]**2*base[1]
        for name, omega in zip(("AST","SW"),(ast,sw),strict=True):
            psd = sgwb_xyz_psd(f,omega,tables["response"],hubble)
            base_psd += psd
            # Reuse unchanged spectral components across finite difference rows.
            axes = (6,7) if name=="AST" else (8,9)
            key = (name,*t[list(axes)])
            path = out/("-".join(map(str,key))+".npy")
            if not path.exists():
                np.save(path,project(psd))
            total += np.load(path,mmap_mode="r")
        raw = np.empty_like(action_probe)
        raw[order] = sign*action_probe
        direct = psd_action(tf,XYZ_BASIS @ base_psd @ XYZ_BASIS.T,raw,n,dt)
        action[i] = direct[order]*sign + np.einsum("b,bi->i", ratios[i], moments @ action_probe)
        checks[f"full_action_{i}"] = relative_peak(total@action_probe,action[i])
        np.save(out/f"cov-{i}.npy",sym(total))
        print(f"dense covariance {i+1}/{len(theta)}, {perf_counter()-START:.1f}s", flush=True)
    hashes = [hashlib.sha256(row.tobytes()).hexdigest() for row in states.reshape(-1,nb*12)]
    fail_unless(len(set(hashes)) == states.shape[0]*states.shape[1], "duplicate physical draws")
    fail_unless(max(checks.values()) <= cfg["thresholds"]["moment_peak_relative"], checks)
    np.savez_compressed(out/"diagnostic.npz",states=states,theta=theta,frequencies=frequency,actions=action)
    receipt(out,"generator",cfg,source_count=len(rows),cache_sha256=digest(cache_path),
            catalogue_sha256=cache_record["catalogue_sha256"], source_rows_sha256=cache_record["source_rows_sha256"],
            states_sha256=digest(out/"diagnostic.npz"), dense_sha256=[digest(out/f"cov-{i}.npy") for i in range(len(theta))],
            realization_value_hashes=hashes,checks=checks)


def model_moments(out, cfg, registry, theta):
    import jax
    from sgwb_diffusion.likelihoods.probability_flow import FlowSettings

    jax.config.update("jax_enable_x64", True)
    prep = runpy.run_path(str(SCRIPTS/"prepare-tdcii-p66.py"))
    positions = np.asarray(cfg["probes"])
    targets, bindings = [], []
    for index in range(2):
        key = "G-B-linear"+("-seed2" if index else "")
        binding = registry["bindings"][key]
        frozen = binding["contract"]
        actual, _, _, _, target = prep["bind"](LC3["ARCHIVE"]/"observation",
            registry["protocol"]["observation_id"], "G", "B-linear", frozen["generation_sha256"], index)
        fail_unless(actual==frozen and digest(ROOT/binding["receipt_path"])==binding["receipt_sha256"],
                    "frozen B-linear target identity")
        targets.append(target)
        bindings.append(actual["weights"])
    columns = ["A_matched", "B0_tighter", "B1_tighter", "B0_strict", "B1_strict"]
    means, covs, covariance_blocks, nfe = [], [], [], []
    for i, t in enumerate(theta):
        prepared = targets[0].ref.prepare(t,targets[0].schedule,whitening=targets[0].white)
        base = prepared.gaussian
        records = [LC3["raw_projection_moments"](targets[0],base,t,positions,None)]
        for mode in ("strict_comparison","strict"):
            settings = FlowSettings(**registry["solver"][mode])
            records.extend(LC3["raw_projection_moments"](target,base,t,positions,settings) for target in targets)
        # Historical LC3 projected the model through U and flipped the
        # imaginary triple a second time after inverse FixedWhitening.
        # Undo that flip to match the formally packed raw FFT observations.
        packed_sign = np.tile([1,1,1,-1,-1,-1],2*len(positions))
        means.append([x[0]*packed_sign for x in records])
        covs.append([sym(x[1])*packed_sign[:,None]*packed_sign for x in records])
        nfe.append([x[2] for x in records])
        covariance_blocks.append(targets[0].ref.conditioned_covariance(t))
        print(f"frozen model moments {i+1}/{len(theta)}, {perf_counter()-START:.1f}s", flush=True)
    np.savez_compressed(out/"new-models.npz", theta=theta, mean=means, cov=covs, nfe=nfe,
                        a_blocks=covariance_blocks)
    receipt(out,"model-moments",cfg,backend=jax.default_backend(),jax=jax.__version__,
            columns=columns,weights=bindings,archive_sha256=digest(out/"new-models.npz"))


def factor(cov):
    """Diagonal scale then factor a covariance; leave invalid matrices invalid."""
    scale = np.sqrt(cov.diagonal())
    with np.errstate(divide="raise",invalid="raise"):
        corr = sym(cov/scale[:,None]/scale)
    return cholesky(corr,lower=True,check_finite=True), scale, corr


def density_parts(y, mean, covariance):
    L,scale,_ = factor(covariance)
    z = solve_triangular(L,(y-mean).reshape(-1,len(mean)).T/scale[:,None],lower=True)
    q = -.5*np.sum(z*z,axis=0).reshape(y.shape[:-1])
    return q, -np.sum(np.log(np.diag(L))+np.log(scale))


def finite_parts(y, means, covs, h):
    lo, ld0 = density_parts(y,means[0],covs[0])
    hi, ld1 = density_parts(y,means[1],covs[1])
    return (hi-lo)/(2*h), (ld1-ld0)/(2*h)


def attribution_rows(label, names, y, means, cov, oracle_center, model_center, steps,
                     lc3_receipt=None):
    """Evaluate one factor at a time in fixed Gaussian-centered coordinates."""
    transformer, scale, _ = factor(oracle_center)
    w = solve_triangular(transformer,np.diag(1/scale),lower=True)
    white_y = y @ w.T
    white_cov = sym(w @ cov @ w.T)
    white_mean = means @ w.T
    dim = len(scale)
    zero = np.zeros((2,dim))
    eye = np.eye(dim)
    rows, old_mean_errors, ode_checks, step_checks = [], [], [], []
    for j, name in enumerate(names):
        for k in range(1,3):
            split = []
            for level, h in enumerate(steps):
                qm = white_mean[j,level,:,k]
                qc = white_cov[j,level,:,k]
                gc = white_cov[j,level,:,0]
                dm = (qm[1]-qm[0])*0.5
                dc = (qc[1]-qc[0])*0.5
                dgc = (gc[1]-gc[0])*0.5
                if model_center is None:
                    m0,c0 = qm.mean(axis=0),qc.mean(axis=0)
                else:
                    m0,c0 = model_center[0][k] @ w.T, sym(w @ model_center[1][k] @ w.T)
                alternatives = {
                    "learned":(qm,qc),
                    "zero_mean":(zero,qc),
                    "exact_midpoint_keep_derivatives":(np.stack((-dm,dm)),np.stack((eye-dc,eye+dc))),
                    "keep_midpoint_exact_derivatives":(np.stack((m0,m0)),np.stack((c0-dgc,c0+dgc))),
                    "exact_covariance_keep_mean":(qm,gc),
                    "exact_G_or_P_moments":(zero,gc),
                }
                all_parts = {}
                for variant,(mu,c) in alternatives.items():
                    try:
                        q, ld = finite_parts(white_y,mu,c,h)
                    except (np.linalg.LinAlgError, FloatingPointError, ValueError):
                        rows.append(dict(center=label,direction=name,seed_index=k-1,level=level,
                                         method=variant,status="invalid_covariance"))
                        continue
                    all_parts[variant] = q+ld
                    precision = np.linalg.solve(c,np.broadcast_to(eye,c.shape))
                    # E[y]=0, Cov[y]=I in this fixed coordinate at the center.
                    q_expected = -(np.trace(precision,axis1=-2,axis2=-1) +
                                   np.einsum("bi,bij,bj->b",mu,precision,mu))*0.5
                    expected = float(np.diff(q_expected)[0]/(2*h)+ld)
                    rows.append(dict(center=label,direction=name,seed_index=k-1,level=level,
                                     method=variant,status="evaluated",determinant=float(ld),
                                     quadratic_means=q.mean(axis=1).tolist(),
                                     score_means=(q+ld).mean(axis=1).tolist(),
                                     moment_expected_quadratic=float(np.diff(q_expected)[0]/(2*h)),
                                     moment_expected_total=expected))
                learned = all_parts["learned"]
                split.append(learned)
                if white_cov.shape[-3] >= 5:
                    medium = finite_parts(white_y,white_mean[j,level,:,k+2],white_cov[j,level,:,k+2],h)
                    ode_checks.append(float(np.max(np.abs(learned-(medium[0]+medium[1])))))
                if level==1 and lc3_receipt:
                    method = f"B_linear_{[2605683,2605681][k-1]}"
                    for i, law in enumerate(("G","P")):
                        record, = [r for r in lc3_receipt if r["condition"]==label and r["direction"]==name
                                   and r["law"]==law and r["method"]==method]
                        old_mean_errors.append(abs(learned.mean(axis=1)[i]-record["mean"]))
            step_checks.append(float(np.max(np.abs(split[1]-split[0]))))
    return rows,dict(replay_score_mean_max=max(old_mean_errors,default=0.),
                     ode_max=max(ode_checks,default=0.),step_max=max(step_checks))


def attribution(out, cfg, phys, model_path):
    v = runpy.run_path(str(SCRIPTS/"verify-tdcii-p66-lc3.py"))
    archive = LC3["RESULTS"]/"p66-tdcii-lc3"
    lc = read(v["CONFIG"])
    centers, means, covs = v["contract"](archive,lc)
    prior_receipt = read(archive/"verification.json")
    history, corrected, checks = [], [], []
    signs = np.tile([1,1,1,-1,-1,-1],2*len(cfg["probes"]))
    with np.load(archive/"confirmation.npz", allow_pickle=False) as data:
        for i, (name,_,_) in enumerate(lc["centers"]):
            # Indices 0,2,3,4,5 correspond to G, B0/1 tighter, B0/1 strict.
            take = [0,2,3,4,5]
            rows, check = attribution_rows(name, lc["direction_names"],data[f"states_{i}"],
                means[i][...,take,:],covs[i][...,take,:,:],centers[i],None,cfg["stencil_h"],
                prior_receipt["rows"])
            history.extend(rows)
            checks.append(check)
            correct_m = means[i][...,take,:].copy()
            correct_c = covs[i][...,take,:,:].copy()
            correct_m[...,1:,:] *= signs
            correct_c[...,1:,:,:] *= signs[:,None]*signs
            rows, _ = attribution_rows(name,lc["direction_names"],data[f"states_{i}"],
                correct_m,correct_c,centers[i],None,cfg["stencil_h"])
            corrected.extend(rows)
    fail_unless(max(x["replay_score_mean_max"] for x in checks)<=1.e-7, checks)
    nb = 395
    positions = np.arange(nb*12).reshape(2,nb,6)[:,cfg["probes"]].ravel()
    with np.load(phys/"diagnostic.npz",allow_pickle=False) as data:
        y, theta = data["states"][...,positions],data["theta"]
    with np.load(model_path/"new-models.npz",allow_pickle=False) as f:
        np.testing.assert_array_equal(theta,f["theta"])
        m,c = f["mean"],f["cov"]
    exact = np.stack([np.load(phys/f"cov-{i}.npy",mmap_mode="r")[np.ix_(positions,positions)]
                      for i in range(len(theta))])
    m = np.concatenate((np.zeros_like(m[:,:1]),m[:,1:]),axis=1)
    c = np.concatenate((exact[:,None],c[:,1:]),axis=1)
    fresh,check = attribution_rows("new_joint_interior",lc["direction_names"],y,
        m[1:].reshape(3,2,2,5,-1),c[1:].reshape(3,2,2,5,len(positions),len(positions)),exact[0],
        (m[0],c[0]),cfg["stencil_h"])
    numeric = check["ode_max"]<=cfg["thresholds"]["ode_nat_per_u"] and check["step_max"]<=cfg["thresholds"]["step_nat_per_u"]
    receipt(out,"attribution",cfg,completed=True,passed_numeric=numeric,historical=history,
            historical_checks=checks,historical_packed_corrected=corrected,fresh=fresh,fresh_checks=check,
            inputs={x.name:digest(x) for x in (archive/"models.npz",archive/"simulator-moments.npz",
                   archive/"confirmation.npz",archive/"verification.json", model_path/"new-models.npz",phys/"diagnostic.npz")})


def approx_density(mode, y, c, blocks, bins, radius=None):
    """Evaluate the registered omissions in bin-major coordinates when banded."""
    if mode=="A_matched" or mode=="block_width_one_exact_moments":
        idx = np.arange(len(c)).reshape(-1,6)
        small = blocks if mode=="A_matched" else c[idx[:,:,None],idx[:,None,:]]
        q,det = 0.,0.
        for index, value in zip(idx,small,strict=True):
            term, constant = density_parts(y[...,index],np.zeros(6),value)
            q += term
            det += constant
    elif mode=="same_day_dense":
        q,det = 0.,0.
        for ids in np.arange(len(c)).reshape(2,-1):
            p,d = density_parts(y[...,ids],np.zeros(len(ids)),c[np.ix_(ids,ids)])
            q += p
            det += d
    elif mode=="proper_dense":
        paired = np.arange(len(c)).reshape(-1,2,3)[:,::-1].ravel()
        sign = np.tile(np.repeat([-1,1],3),len(c)//6)
        proper = (c+sign[:,None]*c[paired[:,None],paired]*sign)*0.5
        q,det = density_parts(y,np.zeros(len(c)),proper)
    elif mode=="frequency_banded_with_cross_day":
        from scipy.linalg import cholesky_banded, cho_solve_banded

        order = np.arange(len(c)).reshape(2,bins,6).transpose(1,0,2).ravel()
        marginal_scale = np.sqrt(c.diagonal()[order])
        d = len(c)
        band = np.zeros((min(d,12*radius+12),d))
        for delta in range(len(band)):
            col = np.arange(d-delta)
            take = col[(col+delta)//12-col//12 <= radius]
            band[delta,take] = c[order[take+delta],order[take]] / (
                marginal_scale[take+delta]*marginal_scale[take])
        root = cholesky_banded(band,lower=True,check_finite=True)
        stable_y = y[...,order].reshape(-1,d).T/marginal_scale[:,None]
        answer = cho_solve_banded((root,True),stable_y,check_finite=True)
        q = (-0.5*np.sum(stable_y*answer,axis=0)).reshape(y.shape[:-1])
        det = -np.sum(np.log(marginal_scale)+np.log(root[0]))
    else:
        raise ValueError(mode)
    return q+det-0.5*len(c)*np.log(2*np.pi)


def dense_density(y, matrix):
    from scipy.linalg import lu_factor, lu_solve

    root,scale,corr = factor(matrix)
    vec = y.reshape(-1,len(scale)).T/scale[:,None]
    r = solve_triangular(root,vec,lower=True)
    norm = -0.5*len(scale)*np.log(2*np.pi)-np.log(scale).sum()
    value = norm-np.log(root.diagonal()).sum()-0.5*np.sum(r**2,axis=0)
    lu,pivot = lu_factor(corr,check_finite=True)
    lu_diag = lu.diagonal()
    positive_det = ((np.count_nonzero(pivot!=np.arange(len(pivot))) +
                     np.count_nonzero(lu_diag<0)) % 2 == 0)
    fail_unless(positive_det, "dense reference determinant")
    sol = lu_solve((lu,pivot),vec,check_finite=True)
    compare = norm-0.5*np.log(np.abs(lu_diag)).sum()-0.5*np.sum(sol*vec,axis=0)
    return value.reshape(y.shape[:-1]), float(np.max(np.abs(value-compare))), dict(
        standardized_solve_residual=float(np.max(np.abs(corr @ sol-vec))),
        min_scaled_cholesky_diagonal=float(root.diagonal().min()))


def comparisons(values, reference, baseline, cfg):
    residual = values-reference
    e0 = baseline-reference
    a,b = np.triu_indices(len(reference),1)
    cuts = residual[a]-residual[b]
    a0 = e0[a]-e0[b]
    pair_rmse = np.sqrt(np.mean(cuts**2,axis=(0,2)))
    baseline_rmse = np.sqrt(np.mean(a0**2,axis=(0,2)))
    s = residual[1:].reshape(3,2,2,*residual.shape[1:])
    h = np.asarray(cfg["stencil_h"])
    scores = (s[:,:,1]-s[:,:,0])/(2*h)[None,:,None,None]
    raw = values[1:].reshape(3,2,2,*values.shape[1:])
    raw = (raw[:,:,1]-raw[:,:,0])/(2*h)[None,:,None,None]
    limit = min(cfg["thresholds"]["gaussian_pair_rmse_absolute_nat"],
                cfg["thresholds"]["gaussian_pair_rmse_fraction_of_a_matched"]*baseline_rmse[0])
    batch_rmse = np.sqrt(np.mean(cuts**2,axis=0))
    return dict(pair_rmse=pair_rmse.tolist(), A_matched_pair_rmse=baseline_rmse.tolist(),
                gaussian_control_limit=float(limit), gaussian_pair_screen=bool(pair_rmse[0]<=limit),
                pair_max=np.max(np.abs(cuts),axis=(0,2)).tolist(),
                worst_realization_rmse=batch_rmse.max(axis=1).tolist(),
                score_error_rmse=np.sqrt(np.mean(scores[:,1]**2,axis=-1)).tolist(),
                score_error_max=np.max(np.abs(scores[:,1]),axis=-1).tolist(),
                score_error_mean=np.mean(scores[:,1],axis=-1).tolist(),
                score_step_max=float(np.max(np.abs(raw[:,0]-raw[:,1]))))


def scales(out, cfg, phys, model_path):
    with np.load(phys/"diagnostic.npz",allow_pickle=False) as f:
        states, theta, freq = (f[k] for k in ("states","theta","frequencies"))
    with np.load(model_path/"new-models.npz",allow_pickle=False) as f:
        np.testing.assert_array_equal(theta,f["theta"])
        a_blocks = f["a_blocks"]
        idx = np.asarray(cfg["probes"])
        a_probe = f["cov"][:,0]
    checks = read(phys/"generator.json")
    files = [phys/f"cov-{idx}.npy" for idx in range(len(theta))]
    fail_unless([digest(p) for p in files]==checks["dense_sha256"], "dense cache changed")
    cov = [np.load(p,mmap_mode="r") for p in files]
    modes = [(k,None) for k in cfg["comparison_modes"]
             if k not in ("dense","frequency_banded_with_cross_day")]
    reports, payload = [], {}
    for width, starts in cfg["band_slices"].items():
        width = int(width)
        for low in starts:
            now = perf_counter()
            sl = slice(low,low+width)
            selection = np.arange(len(freq)*12).reshape(2,len(freq),6)[:,sl].ravel()
            y = states[...,selection]
            mats = [c[np.ix_(selection,selection)] if width<len(freq) else c for c in cov]
            values, errors, conditioning = [],[],[]
            for c in mats:
                val,err,condition = dense_density(y,c)
                values.append(val)
                errors.append(err)
                conditioning.append(condition)
            reference = np.stack(values)
            jacobian = 4*width*np.log(6)
            # Add the fixed U transform Jacobian to the stored densities.
            prefix = f"w{width}_s{low}"
            payload[prefix+"_dense"] = reference+jacobian
            benchmarks = {
                "dense":dict(independent_solver="general LU vs scaled Cholesky",
                             absolute_logpdf_error_nat=max(errors),
                             pair_error_bound_nat=2*max(errors), positive_definite=True,
                             min_scaled_cholesky_diagonal=min(x["min_scaled_cholesky_diagonal"] for x in conditioning),
                             solve_residual_max=max(x["standardized_solve_residual"] for x in conditioning),
                             wall_seconds=perf_counter()-now)}
            thresholds = cfg["thresholds"]
            numeric = max(errors)<=thresholds["normalized_logpdf_abs_nat"]
            numeric &= benchmarks["dense"]["solve_residual_max"]<=thresholds["normalized_operator_abs"]
            bench_modes = modes + [("frequency_banded_with_cross_day",r)
                                   for r in cfg["retained_neighbor_radii"] if r<width-1]
            a_selection = a_blocks[:,:,sl].reshape(len(theta),-1,6,6)
            a_value = np.stack([approx_density("A_matched",y,c,b,width)
                                for b,c in zip(a_selection,mats,strict=True)])
            if width==395:
                probe_matrix = np.arange(4740).reshape(2,395,6)[:,idx].ravel()
                a_expected = np.stack([density_parts(states[...,probe_matrix],np.zeros(60),x)[0] +
                                       density_parts(states[...,probe_matrix],np.zeros(60),x)[1]
                                       for x in a_probe])
                compact = np.stack([approx_density("A_matched",states[...,probe_matrix],x,
                                    b[:,idx].reshape(-1,6,6),5)+30*np.log(2*np.pi)
                                    for x,b in zip(a_probe,a_blocks,strict=True)])
                fail_unless(np.max(np.abs(a_expected-compact))<=thresholds["normalized_logpdf_abs_nat"],
                            "archived adapter projection consistency")
            dense_diagnostic = comparisons(reference,reference,a_value,cfg)
            dense_step = dense_diagnostic["score_step_max"]
            benchmarks["dense"]["score_step_max"] = dense_step
            benchmarks["dense"]["numerical_checks_pass"] = bool(numeric and dense_step<=thresholds["step_nat_per_u"])
            for mode,radius in bench_modes:
                mark = perf_counter()
                label = mode if radius is None else f"{mode}_{radius}"
                values, failures = [], []
                for i,(c,b) in enumerate(zip(mats,a_selection,strict=True)):
                    try:
                        x = a_value[i] if mode=="A_matched" else approx_density(mode,y,c,b,width,radius)
                        fail_unless(np.isfinite(x).all(), "nonfinite density")
                        values.append(x)
                    except (np.linalg.LinAlgError,FloatingPointError,ValueError) as problem:
                        failures.append(dict(point=i,error=str(problem)))
                summary = dict(positive_definite=not failures,failed=failures,wall_seconds=perf_counter()-mark)
                if not failures:
                    values = np.stack(values)
                    summary.update(comparisons(values,reference,a_value,cfg))
                    payload[prefix+"_"+label] = values+jacobian
                benchmarks[label] = summary
            del mats
            reports.append(dict(width=width,start=low,stop=low+width,coordinates=12*width,
                edge_hz=[freq[low],freq[low+width-1]],wall_seconds=perf_counter()-now,
                peak_rss_bytes=usage()["peak_rss_bytes"],checks=benchmarks))
            print(f"completed {width} bins from {low}: {perf_counter()-now:.2f}s",flush=True)
    np.savez_compressed(out/"scale-loglike.npz",**payload)
    scores = [r["checks"]["dense"]["numerical_checks_pass"] for r in reports]
    receipt(out,"scale",cfg,completed=True,dense_passed=all(scores),bands=reports,
            likelihood_archive_sha256=digest(out/"scale-loglike.npz"),
            input_receipt_sha256s=[digest(phys/"generator.json"),digest(model_path/"model-moments.json")])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("register","physical","models","attribution","scale"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--physical",type=Path)
    parser.add_argument("--models",type=Path)
    args = parser.parse_args()
    cfg, registry, theta, existing_namespaces = setup()
    args.out.mkdir(parents=True,exist_ok=False)
    if args.stage=="register":
        receipt(args.out,"registration",cfg,completed=True,center_and_stencils=theta.tolist(),
                historical_namespaces=existing_namespaces,diagnostic=cfg["diagnostic"],reserved=cfg["reserved"],
                sampling_paused=True,locked_test_opened=False)
    elif args.stage=="physical":
        physical(args.out,cfg,theta)
    elif args.stage=="models":
        model_moments(args.out,cfg,registry,theta)
    elif args.stage=="attribution":
        attribution(args.out,cfg,args.physical,args.models)
    else:
        scales(args.out,cfg,args.physical,args.models)


if __name__=="__main__":
    main()
