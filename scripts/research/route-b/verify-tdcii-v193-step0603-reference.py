#!/usr/bin/env python3
"""Independent dense and archived-reference checks for v1.9.3 step 06.0.3."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import cholesky, eigvalsh

from sgwb_diffusion.likelihoods.tdcii_stationary_spectrum import stationary_component_psds

from sgwb_diffusion.likelihoods.tdcii_stationary_operator import (
    EmbeddedStationaryCovariance,
    ObservationOperator,
    PeriodicStationaryCovariance,
    one_sided_multiplier,
)

PREVIOUS = Path("configs/research/route-b/v193-step0602/protocol.json")
P3_CACHE = Path("results/research/route-a/p3-tdcii-correlated/finite-window-cache.npz")
DEFAULT_PROTOCOL = Path("configs/research/route-b/v193-step0603/protocol.json")
LC57_CACHE = Path("results/research/route-b/p66-tdcii-lc57/kernel/kernel.npz")
GB_ACTIONS = Path("results/research/route-b/v193-step0602/population-retarded/streamed-actions.npz")
GB_PREVIOUS = GB_ACTIONS.parents[1]/"population-forward"/GB_ACTIONS.name
COMPONENTS = ("ACC", "OMS", "AST", "SW")
BASIS = np.array([[1., -1., 0.], [1., 1., -2.], [1., 1., 1.]])
DT = 5.0
TOL = 1e-10


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(ok, label):
    if not ok:
        raise ValueError(label)


def norm(value):
    return float(np.linalg.norm(np.ravel(value)))


def relative(got, wanted, *, floor=0.):
    denominator = max(norm(wanted), floor)
    if denominator == 0:
        return float(np.any(got != wanted))
    return norm(got-wanted)/denominator


def scalar_rows(nfft, bins):
    """Hann cosine/sine and mean-removal rows, computed in real arithmetic."""
    t = np.arange(nfft, dtype=float)
    phase = 2*np.pi*np.asarray(bins)[:, None]*t/nfft
    w = .5 - .5*np.cos((2*np.pi/(nfft-1))*t)
    h = np.stack((np.cos(phase), np.sin(phase)), axis=1)*w
    h[:, :, :] -= h.mean(axis=-1, keepdims=True)
    # These rows are mathematically zero in the imaginary FFT endpoint slots.
    endpoints = (np.asarray(bins) == 0) | ((nfft % 2 == 0) & (np.asarray(bins) == nfft//2))
    h[endpoints, 1] = 0.
    return h.reshape(-1, nfft)


def projection_rows(nraw, nfft, bins, days, basis=BASIS):
    crop = (nraw-nfft)//2
    h = scalar_rows(nfft, bins)
    a = np.zeros((days*len(h), days*nraw))
    for day in range(days):
        start = day*nraw+crop
        a[day*len(h):(day+1)*len(h), start:start+nfft] = h
    return np.kron(a, basis)


def dense_time_periodic(multipliers, length):
    """Expand the positive-frequency matrix to both signs and apply a Fourier sum."""
    positive = multipliers
    tail = positive[-2:0:-1] if length % 2 == 0 else positive[:0:-1]
    full = np.concatenate((positive, tail.conj()))
    k = np.fft.ifft(full, axis=0)
    check(norm(k.imag) <= 1e-14*norm(k.real), "Time covariance must be real")
    offsets = (np.arange(length)[:, None]-np.arange(length)) % length
    return k.real[offsets].transpose(0, 2, 1, 3).reshape(length*3, length*3)


def dense_time_bounded(lags):
    """Toeplitz reference formed by literal entry lookup on signed lags."""
    offset = np.arange(len(lags))[:, None]-np.arange(len(lags))
    lower = lags[np.abs(offset)]
    entries = np.where(offset[..., None, None] >= 0, lower, lower.swapaxes(-1,-2))
    return entries.transpose(0, 2, 1, 3).reshape(len(lags)*3, len(lags)*3)


def dense_band_periodic(blocks, nraw, nfft, bins, *, basis=BASIS):
    """Full dense 2-day output covariance via independent transformed Hann rows.

    The two day supports differ by exactly half of the periodic global grid.
    Their frequency-domain transfer differs by the sign (-1)^k, so only one
    day of rows is stored. Work is chunked along the global FFT axis.
    """
    time_length = 2*nraw
    weights = np.full(time_length//2+1, 2./time_length)
    weights[[0,-1]] *= .5
    dims = 2*len(bins)
    dense = np.zeros((2*dims*3, 2*dims*3))
    crop = (nraw-nfft)//2
    h = scalar_rows(nfft, bins)
    a0 = np.zeros((dims,time_length))
    a0[:, crop:crop+nfft] = h
    transfer = np.fft.rfft(a0)
    del a0
    # Analytically transform the three-channel spectral matrices to U XYZ.
    transformed = basis @ blocks @ basis.T
    even, odd = np.zeros((dims,3,dims,3)), np.zeros((dims,3,dims,3))
    for start in range(0, len(weights), 1024):
        end = min(start+1024, len(weights))
        for parity, time_moment in enumerate((even, odd)):
            indexes = np.arange(start+((parity-start) % 2), end, 2)
            t = np.ascontiguousarray(transfer[:,indexes])
            partner = np.asfortranarray(t.T)
            left = t.conj()
            for i in range(3):
                for j in range(i,3):
                    # B[a,b]=sum conj(H_a) S_ij H_b for real row coordinates.
                    weighted = left*(weights[indexes]*transformed[indexes,i,j])
                    time_moment[:,i,:,j] += (weighted @ partner).real
    for i in range(3):
        for j in range(i):
            even[:,i,:,j] = even[:,j,:,i].T
            odd[:,i,:,j] = odd[:,j,:,i].T
    d = dims*3
    dense[:d,:d] = even.reshape(d,d) + odd.reshape(d,d)
    dense[d:,d:] = dense[:d,:d]
    dense[:d,d:] = even.reshape(d,d) - odd.reshape(d,d)
    dense[d:,:d] = dense[:d,d:].T
    return dense


def sym_error(matrix):
    return relative(matrix, matrix.T)


def pair_error(a, b, ca, cb):
    denominator = norm(a)*norm(cb) + norm(b)*norm(ca)
    return abs(float(a@cb-b@ca))/denominator if denominator else 0.


def positive_definite(covariance):
    check(np.isfinite(covariance).all() and np.all(np.diag(covariance) > 0.),
          "SPD reference has nonfinite entries or zero coordinate variance")
    scale = np.sqrt(np.diag(covariance))
    normalized = covariance/scale[:,None]/scale[None,:]
    normalized = (normalized+normalized.T)*.5
    lower = cholesky(normalized, lower=True)
    eig = eigvalsh(normalized)
    check(eig[0] > 0, "Retained-subspace complement has unexpected nonpositive eigenvalue")
    return {"min_cholesky_pivot": float(np.diag(lower).min()), "min_eigenvalue": float(eig[0]),
            "max_eigenvalue": float(eig[-1]), "diagonally_scaled_condition": float(eig[-1]/eig[0])}


def normalized_adjoint(ax, y, x, aty):
    left, right = np.vdot(ax, y).real, np.vdot(x, aty).real
    return abs(float(left-right))/(norm(ax)*norm(y) + norm(x)*norm(aty))


def checked_error(value, label, gate=TOL):
    check(np.isfinite(value) and 0 <= value <= gate, f"{label} exceeds {gate}: {value}")
    return float(value)


def rng(*scope):
    return np.random.default_rng(np.random.SeedSequence([2612930632, 1, *scope]))


def synthetic_spectra(length):
    n = length//2+1
    white = np.broadcast_to(np.eye(3), (n,3,3)).copy()*.75
    p = np.linspace(0.,1.,n)
    base = np.broadcast_to(np.eye(3, dtype=complex)[None],(n,3,3)).copy()
    base[:, 0,0] = .85+.22*p
    base[:, 1,1] = .72-.25*p
    base[:, 2,2] = .32+.45*p**2
    base[:, 0,1] = .23*np.exp(2j*np.pi*p)
    base[:, 1,2] = -.15j*np.sin(np.pi*p)
    base[:, 2,0] = .3j*np.sin(np.pi*p)
    col = base @ base.conj().swapaxes(-1,-2)
    col[0] = col[0].real
    if length % 2 == 0:
        col[-1] = col[-1].real
    return {"white": white, "complex_cross_spectrum": col}


def bounded_lags(length):
    """Covariance of three delayed, correlated AR channels plus white noise."""
    delay = np.array([0, 2, 5])
    signed_offset = np.arange(length)[:,None,None]-delay[None,:,None]+delay[None,None,:]
    lags = .68**np.abs(signed_offset)
    lags *= np.array([.8,.6,.4])[None,:,None]*np.array([.8,.6,.4])[None,None,:]
    lags[0] += np.diag([.15,.24,.4])
    return lags


def full_basis_test(projection, operator, dense, explicit, name, seed_scope, nfft, bins, days):
    endpoint = (np.asarray(bins) == 0) | ((nfft%2==0) & (np.asarray(bins)==nfft//2))
    retain = np.broadcast_to(~endpoint[:,None,None] | (np.arange(2)[None,:,None]==0),
                             (days,len(bins),2,3)).ravel()
    zero_rows = np.flatnonzero(~retain)
    check(not np.any(explicit[zero_rows]), "Imaginary endpoint row of dense oracle must vanish")
    explicit = explicit[retain]
    dimension, nt = explicit.shape
    want = explicit@dense@explicit.T
    computed = np.column_stack([operator.matvec(col) for col in np.eye(dimension)])
    projection_errors = []
    adjoint_errors = []
    random = rng(seed_scope)
    for _ in range(4):
        x = random.standard_normal(nt).reshape(-1,3)
        y = random.standard_normal(dimension)
        ax = projection.forward(x).ravel()
        aty = projection.adjoint(y).reshape(-1,3)
        projection_errors.append(relative(ax, explicit@x.ravel()))
        adjoint_errors.append(relative(aty.ravel(), explicit.T@y))
        adjoint_errors.append(normalized_adjoint(ax,y,x,aty))
    d = dict(
        dimension=dimension, time_length=nt//3,
        dense_frobenius_relative=checked_error(relative(computed,want), name+" dense"),
        symmetry_relative=checked_error(sym_error(computed), name+" symmetry"),
        forward_rows_relative=checked_error(max(projection_errors), name+" projection"),
        adjoint_relative=checked_error(max(adjoint_errors), name+" adjoint"),
        structurally_zero_imaginary_endpoint_coordinates=zero_rows.tolist(),
        positive_definite_retained=positive_definite(computed),
    )
    return d, want, computed


def periodic_operator(obs, left, cadence):
    return PeriodicStationaryCovariance(obs, one_sided_multiplier(left, cadence, obs.sample_count))


def pack_archive(matrix, nbin=5):
    """P3 uses [Re all XYZ, Im all XYZ]; change to day,bin,part,channel."""
    order = np.arange(4*nbin*3).reshape(2,2,nbin,3).transpose(1,2,0,3).ravel()
    sign = np.tile(np.repeat([1.,-1.],3),2*nbin)
    b = np.kron(np.eye(4*nbin), BASIS)
    return b @ (matrix[np.ix_(order,order)]*sign[:,None]*sign[None,:]) @ b.T


def archive_gw_dense(transfer, left_spectrum, sample_count, cadence):
    """Explicit weighted Hermitian spectral Gram in archived P3 row order."""
    return (np.einsum("af,fij,bf->aibj",transfer.conj(),left_spectrum.conj(),transfer,
                      optimize=True).real/ (sample_count*cadence)).reshape(3*len(transfer),-1)


def archived_omega(f, theta):
    x = f/10.**theta[9]
    ast = 10.**theta[6] * (f/.001)**theta[7]
    sw = 10.**theta[8] * x**3 * (7./(4.+3.*x*x))**3.5
    return ast, sw


def galactic_ratio(kernel, theta):
    """Independent fixed log-frequency quadrature of the four Galactic parameters."""
    nodes, weights = np.polynomial.legendre.leggauss(kernel["quadrature_order"].item())
    edge = np.log(kernel["band_edges_hz"])
    bands = kernel["populated_band_indices"]
    width = (edge[bands+1]-edge[bands])*.5
    log_freq = edge[bands,None]+width[:,None]*(1.+nodes)
    log_x = log_freq-np.log(kernel["reference_frequency_hz"])
    omega = (10.**theta[2] * np.exp(theta[3]*log_x))/(
        1.+10.**theta[4]*np.exp(theta[5]*log_x))
    constant = 3.*float(kernel["hubble_si"])**2/(4.*np.pi**2)
    power = constant * width * ((omega*np.exp(-2.*log_freq)) @ weights)
    return power/kernel["uncut_catalogue_power"]


def archived_galactic(kernel, theta):
    return np.einsum("b,bij->ij",galactic_ratio(kernel,theta),kernel["band_covariance"])


def physical_archived_case(left, theta, name, obs, layout, cache, kernel, artifacts):
    nraw = layout["raw_samples_per_day"]
    nfft = layout["fft_samples"]
    bins = np.asarray(layout["projection_fft_bins"])
    length = nraw*2
    f = cache["stationary_frequency_hz"]
    pre = (3*float(cache["hubble_si"])**2/(4*np.pi**2*f**3))[:,None,None]
    ast, sw = archived_omega(f,theta)
    known_xyz = (
        cache["acc_real_for_code_unit"]*theta[0]**2,
        cache["oms_real_for_code_unit"]*theta[1]**2,
        archive_gw_dense(cache["transfer"], cache["summed_response"]*pre*ast[:,None,None], length, DT),
        archive_gw_dense(cache["transfer"], cache["summed_response"]*pre*sw[:,None,None], length, DT),
    )
    archived = np.stack([pack_archive(matrix) for matrix in known_xyz])
    independently_dense = np.stack([dense_band_periodic(m,nraw,nfft,bins) for m in left.conj()/(2*DT)])
    matvec = np.eye(60)
    computed = []
    for matrix in left:
        operator = periodic_operator(obs, matrix, DT)
        computed.append(np.column_stack([operator.matvec(col) for col in matvec]))
    computed = np.stack(computed)
    # The LC57 reference tracks the same packed data basis as the new routine.
    kernel_archived = np.stack((
        kernel["acc"]*theta[0]**2,
        kernel["oms"]*theta[1]**2,
        archive_gw_dense(kernel["transfer"], kernel["gw"]*ast[:,None,None], length, DT),
        archive_gw_dense(kernel["transfer"], kernel["gw"]*sw[:,None,None], length, DT),
    ))
    galactic = archived_galactic(kernel, theta)
    total = computed.sum(axis=0)+galactic
    total_archive = kernel_archived.sum(axis=0)+galactic
    artifacts.update({
        f"{name}_component_60_dense": independently_dense,
        f"{name}_component_60_operator": computed,
        f"{name}_component_60_archive": kernel_archived,
        f"{name}_galactic_60_archive": galactic,
        f"{name}_full_60_covariance": total,
    })
    return dict(
        dimension=60, parameter_point=theta.tolist(), retained_bins=bins.tolist(),
        component_differences={
            which: {
                "dense_relative":checked_error(relative(got,dense),f"{name}/{which} explicit"),
                "archive_P3_relative":checked_error(relative(got,p3),f"{name}/{which} P3 archived"),
                "archive_LC57_relative":checked_error(relative(got,lc),f"{name}/{which} LC57 archived"),
                "symmetry_relative":checked_error(sym_error(got),f"{name}/{which} symmetry"),
            }
            for which, got, dense, p3, lc in zip(
                COMPONENTS, computed, independently_dense, archived, kernel_archived, strict=True)
        },
        full_D_relative=checked_error(relative(total,total_archive),f"{name} full D"),
        full_D_positive_definite=positive_definite(total),
        stationary_positive_definite=positive_definite(computed.sum(axis=0)),
    )


def wide_probes(dim, days, bins):
    source, names = [], []
    stream = rng(4,1)
    for index in range(4):
        source.append(stream.standard_normal(dim))
        names.append(f"global_random_{index}")
    for day in range(days):
        for frequency in (0, 1, len(bins)//2, len(bins)-2, len(bins)-1):
            for part in (0,1):
                v = np.zeros((days,len(bins),2,3))
                v[day,frequency,part,2] = 1
                source.append(v.ravel())
                names.append(f"common_channel_day{day}_bin{bins[frequency]}_part{part}")
    for day, frequency, channel in ((0,0,0),(0,-1,1),(1,0,0),(1,-1,1)):
        v = np.zeros((days,len(bins),2,3))
        v[day,frequency,0,channel] = 1
        source.append(v.ravel())
        names.append(f"edge_day{day}_bin{bins[frequency]}_channel{channel}")
    for sign in (1,-1):
        v = np.zeros((days,len(bins),2,3))
        v[0,len(bins)//2,0,0] = 1.
        v[1,len(bins)//2,0,0] = sign
        names.append(f"cross_day_bin{bins[len(bins)//2]}_sign{sign}")
        source.append(v.ravel())
    return names, np.stack(source)


def checked_probe(name, m, d, v, global_norm):
    action_norm = norm(d)
    # The smallest physical XYZ common-channel action is about 1e-8 of
    # the global operator scale. Only use the global convention near zero.
    scale = global_norm*norm(v)
    use_global = action_norm <= 1e-7*scale
    return {
        "norm_of_dense_action": action_norm,
        "absolute_error": norm(m-d),
        "local_relative": relative(m,d),
        "global_relative": relative(m,d,floor=scale),
        "global_scale_used": use_global,
        "checked_relative": checked_error(relative(m,d,floor=scale if use_global else 0.),name),
    }


def physical_wide_case(components, projection, layout, theta, kernel, artifacts):
    nraw = layout["raw_samples_per_day"]
    nfft = layout["fft_samples"]
    days = layout["days"]
    bins = np.arange(layout["full_fft_bin_inclusive"][0],layout["full_fft_bin_inclusive"][1]+1)
    dim = layout["full_real_dimension"]
    check(dim == days*len(bins)*6, "Incomplete two-day scope")
    names, probes = wide_probes(dim,days,bins)
    with np.load(GB_ACTIONS,allow_pickle=False) as source, np.load(GB_PREVIOUS,allow_pickle=False) as old:
        np.testing.assert_array_equal(source["bins"],bins)
        np.testing.assert_array_equal(source["source_band_indices"],kernel["populated_band_indices"])
        np.testing.assert_array_equal(source["probes"],old["probes"])
        np.testing.assert_array_equal(source["source_band_indices"],old["source_band_indices"])
        gb_probes = source["probes"]
        archived = source["covariance_actions"]
        rebuilt = np.einsum("cj,jvd->cvd",source["power_ratio"],source["moments_by_band"])
        # Reweight both archived renderer outputs at the exact 06.0.3 point.
        ratio = galactic_ratio(kernel,theta)
        gb_actions = np.einsum("j,jvd->vd",ratio,old["moments_by_band"])
        recomputed = np.einsum("j,jvd->vd",ratio,source["moments_by_band"])
    check(gb_probes.shape == gb_actions.shape == (3,dim)
          and np.all(np.linalg.norm(gb_actions,axis=1) > 0), "Archive did not exercise coherent GB")
    gb_closure = checked_error(relative(rebuilt,archived), "06.0.2 band weights")
    gb_center = checked_error(relative(recomputed,gb_actions), "06.0.3 coherent GB weights")
    for i in range(3):
        names.append(f"coherent_gb_06_0_2_probe{i}")
    probes = np.concatenate((probes,gb_probes),axis=0)
    dense_seconds, dense = {}, np.zeros((dim,dim))
    separate = {}
    for component, left in zip(COMPONENTS,components,strict=True):
        started = perf_counter()
        matrix = dense_band_periodic(left.conj()/(2*DT),nraw,nfft,bins)
        dense_seconds[component] = perf_counter()-started
        check(np.isfinite(matrix).all(), f"Nonfinite dense {component}")
        dense += matrix
        want = probes@matrix.T
        operation = periodic_operator(projection,left,DT)
        got = np.stack([operation.matvec(probe) for probe in probes])
        global_norm = norm(matrix)
        separate[component] = {
            name: checked_probe(component+"/"+name,m,d,v,global_norm)
            for name,m,d,v in zip(names,got,want,probes,strict=True)
        }
        artifacts[f"wide_{component}_dense_actions"] = want
        artifacts[f"wide_{component}_operator_actions"] = got
        del matrix
    operator = periodic_operator(projection,components.sum(axis=0),DT)
    started = perf_counter()
    got = np.stack([operator.matvec(probe) for probe in probes])
    matvec_seconds = perf_counter()-started
    wanted = probes@dense.T
    full_scale = norm(dense)
    antisym = sym_error(dense)
    probe_report = {
        name: checked_probe(name,m,d,v,full_scale)
        for name,m,d,v in zip(names,got,wanted,probes,strict=True)
    }
    full_d_wanted = wanted[-3:] + gb_actions
    full_d_got = got[-3:] + recomputed
    full_d_residuals = [
        checked_error(relative(actual,expected),f"full D + coherent GB probe {i}")
        for i,(actual,expected) in enumerate(zip(full_d_got,full_d_wanted,strict=True))
    ]
    artifacts.update(wide_full_d_dense_actions=full_d_wanted,
                     wide_full_d_operator_actions=full_d_got,
                     wide_coherent_gb_actions=gb_actions)
    sym = max(pair_error(probes[i],probes[j],got[i],got[j])
              for i in range(len(got)) for j in range(i))
    random = rng(4,2)
    adjoint = []
    for _ in range(4):
        x = random.standard_normal(days*nraw*3).reshape(-1,3)
        y = random.standard_normal(dim)
        ax, aty = projection.forward(x).ravel(),projection.adjoint(y).reshape(-1,3)
        adjoint.append(normalized_adjoint(ax,y,x,aty))
    spd_start = perf_counter()
    diag = np.diag(dense).copy()
    check(np.all(diag > 0), "Full stationary reference has zero/negative coordinate variance")
    scale = np.sqrt(diag)
    normalized = dense/scale[:,None]/scale[None,:]
    lower = cholesky(normalized, lower=True, overwrite_a=True, check_finite=False)
    pivots = np.diag(lower)
    check(np.isfinite(pivots).all() and np.min(pivots) > 0,
          "Full stationary covariance Cholesky did not certify SPD")
    spd_report = dict(
        passed=True, direction_count=dim, positive_pivot_min=float(np.min(pivots)),
        positive_pivot_max=float(np.max(pivots)), stabilization="diagonal scaling",
        added_diagonal=0.0, seconds=perf_counter()-spd_start,
    )
    d = dim//2
    cross_day = norm(dense[:d,d:])/full_scale
    check(cross_day > 0, "No cross-day covariance exercised")
    artifacts.update(wide_probes=probes, wide_dense_actions=wanted, wide_operator_actions=got,
                     wide_diagonal=diag, wide_scaled_cholesky_pivots=pivots.copy())
    return dict(
        dimension=dim, days=days, frequencies_per_day=len(bins), time_length=days*nraw,
        number_of_reference_entries=dim**2, dense_seconds=sum(dense_seconds.values()),
        dense_seconds_per_component=dense_seconds,
        matvec_total_seconds=matvec_seconds, mean_matvec_seconds=matvec_seconds/len(got),
        reference_symmetry_relative=checked_error(antisym,"full physical dense symmetry"),
        operator_symmetry_relative=checked_error(sym,"full physical operator symmetry"),
        adjoint_relative=checked_error(max(adjoint),"full physical adjoint"),
        cross_day_frobenius_over_total=cross_day, dense_frobenius_scale=full_scale, stationary_full_cholesky=spd_report,
        probe_results=probe_report, component_probe_results=separate,
        coherent_gb_archive_sha256=file_sha(GB_ACTIONS),
        coherent_gb_reference_sha256=file_sha(GB_PREVIOUS),
        reused_center_band_power_ratios=ratio.tolist(),
        coherent_gb_center_cross_renderer_relative=gb_center,
        coherent_gb_weighted_action_relative=gb_closure,
        complete_D_same_probe_relative_errors=full_d_residuals,
    )


def synthetic_cases(result_arrays):
    cases, sequence = {}, 0
    for nraw, nfft, days, bins in (
            (24,20,2,np.array([0,1,4,9,10])),
            (25,21,1,np.array([0,1,5,10]))):
        length = nraw*days
        crop = (nraw-nfft)//2
        S = synthetic_spectra(length)
        explicit = projection_rows(nraw,nfft,bins,days)
        starts = np.arange(days)*nraw+crop
        projection = ObservationOperator(length,nfft,starts,bins)
        relation = np.full(length//2+1,2*DT)
        relation[0] = DT
        if length % 2 == 0:
            relation[-1] = DT
        for name, m in S.items():
            name = f"{name}_{length}_samples"
            left = m.conj()*relation[:,None,None]
            sequence += 1
            diagonal_check = (
                np.max(np.abs(dense_time_periodic(m,length)-np.eye(length*3)*.75))
                if name.startswith("white_") else 0.
            )
            op = periodic_operator(projection,left,DT)
            report,dense,computed = full_basis_test(projection,op,dense_time_periodic(m,length),
                                                    explicit,name,sequence,nfft,bins,days)
            report["white_time_known_answer_max_abs"] = checked_error(diagonal_check,name+" white variance")
            if name.startswith("complex_"):
                # A transposed spectral cross phase should change the covariance.
                swapped = periodic_operator(projection,left.conj(),DT)
                negative = np.column_stack([swapped.matvec(v) for v in np.eye(len(dense))])
                error = relative(negative,dense)
                check(error > TOL, "Complex cross-spectrum fails to detect a handedness error")
                report["incorrect_conjugation_control_relative"] = error
            cases[name] = report
            result_arrays[f"{name}_dense"] = dense
            result_arrays[f"{name}_operator"] = computed
    name = "nonperiodic_multichannel_Toeplitz"
    nraw, nfft, days = 24,20,2
    bins = np.array([1,3,7,9])
    length = nraw*days
    starts = np.arange(days)*nraw+2
    proj = ObservationOperator(length,nfft,starts,bins)
    lags = bounded_lags(length)
    dense_time = dense_time_bounded(lags)
    op = EmbeddedStationaryCovariance(proj,lags)
    explicit = projection_rows(nraw,nfft,bins,days)
    report, dense, computed = full_basis_test(proj,op,dense_time,explicit,name,3,nfft,bins,days)
    # Form a valid circularized stationary comparison by summing wrapped lags.
    offsets = np.arange(length)[:,None,None]
    channel_delays = np.array([0,2,5])
    off = offsets-channel_delays[None,:,None]+channel_delays[None,None,:]
    periodized = np.zeros_like(lags)
    for wrap in range(-4,5):
        periodized += .68**np.abs(off+wrap*length)
    factor = np.array([.8,.6,.4])
    periodized *= factor[None,:,None]*factor[None,None,:]
    periodized[0] += np.diag([.15,.24,.4])
    circ = dense_time_periodic(np.fft.rfft(periodized,axis=0),length)
    wrap = relative(explicit@circ@explicit.T,dense)
    check(wrap > TOL, "Nonperiodic fixture could not detect cyclic wrap")
    report["incorrect_periodic_boundary_control_relative"] = wrap
    report["edge_lag_covariance_reference"] = float(dense_time[0,-3])
    report["edge_lag_covariance_wrapped"] = float(circ[0,-3])
    cases[name] = report
    result_arrays[f"{name}_dense"] = dense
    result_arrays[f"{name}_operator"] = computed
    result_arrays[f"{name}_lags"] = lags
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=DEFAULT_PROTOCOL)
    parser.add_argument("--spectra",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    layout = protocol["layout"]
    check(layout == json.loads(PREVIOUS.read_text())["observational_layout"] and
          layout["cadence_s"] == DT and layout["basis"] == BASIS.tolist() and
          protocol["development_rng"]["root"] == 2612930632 and
          protocol["development_rng"]["roles"]["dense_controls"] == 1,
          "Frozen layout or development random stream does not match")
    for field in ("matrix_relative_frobenius_max", "vector_relative_l2_max",
                  "normalized_adjoint_max", "normalized_symmetry_max"):
        check(protocol["acceptance"][field] == TOL, f"Changed frozen gate: {field}")
    for path in (GB_ACTIONS, GB_PREVIOUS):
        receipt = json.loads(path.with_suffix(".json").read_text())
        check(receipt["artifact_sha256"] == file_sha(path) and receipt["passed"],
              "Coherent GB source archive from 06.0.2 did not pass")
    gb_receipt = json.loads(GB_ACTIONS.with_suffix(".json").read_text())
    check(gb_receipt["renderer"] == "sequential_retardation", "Expected new 06.0.2 renderer")
    needed = (PREVIOUS, P3_CACHE, LC57_CACHE, GB_ACTIONS.with_suffix(".json"))
    for path in needed:
        check(protocol["pinned_sha256"][str(path)] == file_sha(path), f"Pinned source changed: {path}")
    check(layout["projection_fft_bins"] == [87,88,284,285,481], "Changed five-bin coordinates")
    started = perf_counter()
    arrays = {}
    small = synthetic_cases(arrays)
    print("PASS white, complex cross-spectrum, endpoint and finite Toeplitz dense checks",flush=True)
    with np.load(args.spectra,allow_pickle=False) as data:
        points = data["theta"]
        if "left_psds" in data.files:
            left_psd = data["left_psds"]
        else:
            tables = {k:data[k] for k in ("frequency_hz","response","acc_transfer","oms_transfer")}
            components = [stationary_component_psds(tables, theta, data["hubble_si"].item()) for theta in points]
            left_psd = np.stack([[entry[name] for name in COMPONENTS] for entry in components])
        names = data["point_names"].astype(str)
        check(tuple(data["component_names"].astype(str)) == COMPONENTS,"Spectrum component names changed")
        check(len(points) == 2 and np.array_equal(points[0],protocol["physical_theta"])
              and np.all(points[1,:2] == 0)
              and np.array_equal(points[0,2:],points[1,2:]),
              "Registered physical point and ACC/OMS zero corner expected")
        nraw, nfft = layout["raw_samples_per_day"],layout["fft_samples"]
        length = nraw*layout["days"]
        check(left_psd.shape==(2,4,length//2+1,3,3) and
              np.array_equal(data["frequency_hz"],np.fft.rfftfreq(length,DT)) and
              not np.any(left_psd[:,:,[0,-1]]),
              "Unexpected physical FFT support or DC/Nyquist power")
    with np.load(P3_CACHE,allow_pickle=False) as src, np.load(LC57_CACHE,allow_pickle=False) as old:
        cache,kernel = dict(src.items()),dict(old.items())
    starts = np.arange(layout["days"])*nraw+layout["crop_each_side"]
    projection = ObservationOperator(length,nfft,starts,np.asarray(layout["projection_fft_bins"]))
    fixed = {
        name: physical_archived_case(p,t,name,projection,layout,cache,kernel,arrays)
        for name,p,t in zip(names,left_psd,points,strict=True)
    }
    print("PASS archived 60-dimensional stationary components and full D decomposition",flush=True)
    low,high = layout["full_fft_bin_inclusive"]
    wide_projection = ObservationOperator(length,nfft,starts,np.arange(low,high+1))
    full = physical_wide_case(left_psd[0],wide_projection,layout,points[0],kernel,arrays)
    print(f"PASS full {full['dimension']}D and {len(full['probe_results'])} probe actions",flush=True)
    args.output.mkdir(parents=True,exist_ok=True)
    artifact = args.output/"dense-reference.npz"
    with artifact.open("xb") as stream:
        np.savez_compressed(stream,**arrays)
    with np.load(artifact,allow_pickle=False) as reread:
        check(set(reread.files) == arrays.keys(), "Reference payload dropped arrays after saving")
        for name,data in arrays.items():
            np.testing.assert_array_equal(reread[name],data)
    result = dict(
        passed=True, stage="v1.9.3 06.0.3", max_relative_threshold=TOL,
        protocol_sha256=file_sha(args.protocol),
        rng_root=2612930632, scope="two-day equal-arm periodic physical covariance plus known bounded Toeplitz fixture",
        physical_spectra_sha256=file_sha(args.spectra), dense_reference_npz_sha256=file_sha(artifact),
        archived_cache_sha256={str(p):file_sha(p) for p in (P3_CACHE,LC57_CACHE)},
        synthetic_cases=small, physical_small=fixed, physical_wide=full,
        confirmation_opened=False, total_wall_seconds=perf_counter()-started,
    )
    with (args.output/"dense-reference.json").open("x") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
