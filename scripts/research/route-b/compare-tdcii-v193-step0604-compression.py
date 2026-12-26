#!/usr/bin/env python3
"""Compare frozen 06.0.4 front ends with the same diagnostic frequency tree."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import file_digest, sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import cholesky, solve_triangular, svd

from sgwb_diffusion.likelihoods.tdcii_fixed_prewhitening import FixedWindowPrewhitening


PROTOCOL = Path("configs/research/route-b/v193-step0604/protocol.json")
LC54 = Path("results/research/route-b/p66-tdcii-lc54/known-answer.npz")


class Breakdown(ValueError):
    """An unmodified coupling has no positive covariance factorization."""


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def array_digest(values, dtype):
    return sha256(np.ascontiguousarray(values, dtype=dtype)).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def require(test, name):
    if not test:
        raise ValueError(name)


def relative(actual, expected):
    return float(np.linalg.norm(actual-expected)/np.linalg.norm(expected))


def tree(covariance, rank, width, features, boundaries, nodes, start=0, depth=0):
    """Factored inverse square root, retaining both sides of each coupling.

    Each internal coupling is whitened with the actual child representations.
    This uses dense per-node SVDs for the comparison. It does not define a
    fixed production projection basis.
    """
    d = len(covariance)
    bins = d//features
    if bins <= width:
        factor = cholesky(covariance, lower=True, check_finite=False)
        boundaries.append([start, start+bins])

        def white(rhs):
            return solve_triangular(factor, rhs, lower=True, check_finite=False)

        return white, float(np.log(factor.diagonal()).sum())

    middle = bins//2
    split = features*middle
    p, logdet_left = tree(covariance[:split,:split], rank, width, features, boundaries, nodes,
                          start, depth+1)
    q, logdet_right = tree(covariance[split:,split:], rank, width, features, boundaries, nodes,
                           start+middle, depth+1)
    cross = q(p(covariance[:split,split:]).T).T
    u, s, vh = svd(cross, full_matrices=False, check_finite=False)
    keep = len(s) if rank is None else min(rank,len(s))
    entry = dict(
        depth=depth, frequency_positions=[start,start+middle,start+bins],
        cross_dimension=list(cross.shape), max_canonical_correlation=float(s[0]),
        retained_directions=keep, original_directions=len(s),
        first_discarded=float(s[keep]) if keep<len(s) else 0.,
        discarded_frobenius=float(np.linalg.norm(s[keep:])),
        discarded_relative_frobenius=float(np.linalg.norm(s[keep:])/np.linalg.norm(s)),
        finite=bool(np.isfinite(s).all()),
    )
    nodes.append(entry)
    if not entry["finite"] or s[0] >= 1.:
        raise Breakdown(f"Uncontractive coupling at frequency positions {entry['frequency_positions']}")
    u, s, vh = u[:,:keep], s[:keep], vh[:keep]
    # Stable expressions for (1 ± s)^(-1/2) - 1 near s=0.
    positive = .5*np.expm1(-.5*np.log1p(s))[:,None]
    negative = .5*np.expm1(-.5*np.log1p(-s))[:,None]

    def white(rhs):
        a, b = p(rhs[:split]), q(rhs[split:])
        x, y = u.T@a, vh@b
        h, j = positive*(x+y), negative*(x-y)
        return np.vstack((a+u@(h+j),b+vh.T@(h-j)))

    return white, logdet_left+logdet_right+.5*np.log1p(-s*s).sum()


def conditioned(covariance, observations):
    scale = np.sqrt(np.diagonal(covariance))
    require(np.all(scale>0) and np.isfinite(scale).all(), "Invalid coordinate variance")
    matrix = covariance/scale[:,None]/scale[None,:]
    return matrix, observations.T/scale[:,None], float(np.log(scale).sum())


def parts(matrix, vectors, scale_logdet):
    factor = cholesky(matrix, lower=True, check_finite=False)
    x = solve_triangular(factor, vectors, lower=True, check_finite=False)
    return np.einsum("io,io->o",x,x), 2*(scale_logdet+np.log(np.diag(factor)).sum())


def basis(mode, layout, bins, anchor):
    active = [bins]*layout["days"]
    if mode == "window_only":
        return FixedWindowPrewhitening.from_window(layout["fft_samples"],active)
    if mode in ("diagonal_only","development_anchor"):
        return FixedWindowPrewhitening.from_anchor(anchor,active,diagonal_only=mode=="diagonal_only")
    raise ValueError(f"Unknown prewhitening family {mode}")


def mode_run(mode, physical, protocol, nodes, width, ranks, observations, source_fingerprints):
    started = perf_counter()
    layout = protocol["layout"]
    bins = np.arange(layout["full_fft_bin_inclusive"][0],layout["full_fft_bin_inclusive"][1]+1)
    features = 6*layout["days"]
    dimension = features*len(bins)
    permutation = np.arange(dimension).reshape(layout["days"],len(bins),6).transpose(1,0,2).ravel()
    anchor = np.load(physical/"anchor.npy",mmap_mode="r",allow_pickle=False)
    transform = basis(mode,layout,bins,anchor)
    del anchor
    whitened_obs = transform.forward(observations)
    ordered = whitened_obs[:,permutation]
    design = "raw packed stable XYZ"
    rows = []
    errors = np.full((len(ranks),len(nodes),len(observations)),np.nan)
    q_shift = np.full_like(errors,np.nan)
    logdet_shift = np.full((len(ranks),len(nodes)),np.nan)
    exact_log_density, exact_log_density_no_jacobian, raw_log_density = [], [], []
    center_all_rank = None
    common = .5*dimension*np.log(2*np.pi)
    for j, point in enumerate(nodes):
        path = physical/f"cov-{point}.npy"
        before = perf_counter()
        require(digest(path)==source_fingerprints[point], f"Changed dense file {path}")
        raw = np.load(path,mmap_mode="r",allow_pickle=False)
        require(raw.shape==(dimension,dimension) and np.isfinite(raw).all(), "Invalid dense reference shape or values")
        raw_matrix, raw_v, raw_scale = conditioned(raw,observations)
        raw_q, raw_logdet = parts(raw_matrix,raw_v,raw_scale)
        del raw_matrix,raw_v
        transformed = transform.covariance(raw)
        sym = relative(transformed,transformed.T)
        require(sym<=protocol["acceptance"]["relative_roundtrip_max"], "Transformed covariance symmetry")
        covariance = transformed[np.ix_(permutation,permutation)]
        del raw,transformed
        scaled, y, offset = conditioned(covariance,ordered)
        del covariance
        exact_q, exact_logdet = parts(scaled,y,offset)
        unadjusted = -.5*(exact_logdet+exact_q)-common
        raw_density = -.5*(raw_logdet+raw_q)-common
        adjusted = unadjusted+transform.logabsdet
        require(np.isfinite(adjusted).all() and np.isfinite(raw_density).all(), "Nonfinite exact density")
        exact_log_density.append(adjusted)
        exact_log_density_no_jacobian.append(unadjusted)
        raw_log_density.append(raw_density)
        direct_gap = adjusted-raw_density
        guarded_max = protocol["acceptance"]["strict_reference_pair_nat_max"]
        require(np.max(np.abs(direct_gap))<=guarded_max, "Direct full-density arithmetic exceeds strict reference budget")
        print(f"{mode} p{point} exact abs {np.abs(direct_gap).max():.3e} ({perf_counter()-before:.2f}s)",flush=True)

        trial_ranks = [*ranks,None] if point==nodes[-1] else ranks
        for k, rank in enumerate(trial_ranks):
            before = perf_counter()
            boundary, stats = [], []
            row = dict(point=point, rank=rank, covariance_sha256=source_fingerprints[point],
                       direct_symmetry_relative=sym, max_direct_abs_invariance_nat=float(np.abs(direct_gap).max()))
            try:
                white, logdet_half = tree(scaled,rank,width,features,boundary,stats)
                x = white(y)
                qdelta = np.einsum("io,io->o",x,x)-exact_q
                ldelta = 2*(offset+logdet_half)-exact_logdet
                delta = -.5*(qdelta+ldelta)
                if not np.isfinite(delta).all():
                    raise Breakdown("Recursive density is not finite")
                require(boundary[0][0]==0 and boundary[-1][-1]==len(bins)
                        and all(0<hi-lo<=width for lo,hi in boundary)
                        and all(one[1]==two[0] for one,two in zip(boundary[:-1],boundary[1:],strict=True)),
                        "Recursive leaves have a gap or overlap")
                row.update(
                    completed=True, max_absolute_density_error_nat=float(np.abs(delta).max()),
                    max_quadratic_error=float(np.abs(qdelta).max()), logdet_error=float(ldelta),
                )
                if rank is None:
                    center_all_rank = float(np.abs(delta).max())
                    require(center_all_rank <= guarded_max,"Untruncated recursive check exceeds strict reference budget")
                else:
                    errors[k,j] = delta
                    q_shift[k,j] = qdelta
                    logdet_shift[k,j] = ldelta
            except (Breakdown,np.linalg.LinAlgError) as exc:
                row.update(completed=False,failure=str(exc))
            row.update(elapsed_s=perf_counter()-before,leaves=boundary,nodes=stats)
            rows.append(row)
            highest = max((n["max_canonical_correlation"] for n in stats),default=0.)
            outcome = f"{row['max_absolute_density_error_nat']:.7g}" if row["completed"] else row["failure"]
            print(f"{mode} p{point} rank {rank}: {outcome}; rho {highest:.6g} ({row['elapsed_s']:.2f}s)",flush=True)
    require(center_all_rank is not None, f"{mode} all-rank likelihood identity did not run")
    comparisons = []
    a,b = np.triu_indices(len(nodes),1)
    for k, rank in enumerate(ranks):
        ok = np.isfinite(errors[k]).all(axis=1)
        pair_mask = ok[a]&ok[b]
        residual = errors[k,a[pair_mask]]-errors[k,b[pair_mask]]
        comparison = dict(rank=rank, completed_nodes=int(ok.sum()),
                          max_absolute_pair_error_nat=float(np.abs(residual).max()) if residual.size else None,
                          pair_rmse_nat=float(np.sqrt(np.mean(residual**2))) if residual.size else None,
                          observation_pairs_expected=len(a)*len(observations),
                          observation_pairs_measured=residual.size)
        comparisons.append(comparison)
    archive = dict(
        exact_log_density=np.stack(exact_log_density),
        exact_log_density_no_jacobian=np.stack(exact_log_density_no_jacobian),
        raw_log_density=np.stack(raw_log_density),
        approximate_errors=errors, quadratic_errors=q_shift, logdet_errors=logdet_shift,
    )
    shift = archive["exact_log_density"]-archive["raw_log_density"]
    report = dict(
        mode=mode, transform_fingerprint=transform.fingerprint, prewhite_logabsdet=transform.logabsdet,
        coordinate_measure=design, comparisons=comparisons, exact_recursive_absolute_nat=center_all_rank,
        max_direct_density_absolute_error_nat=float(np.abs(shift).max()),
        max_direct_density_pair_error_nat=float(np.abs(shift[a]-shift[b]).max()),
        per_point_rank=rows, wall_s=perf_counter()-started,
    )
    return mode, archive, report


def run(protocol_path, physical, output, workers):
    protocol = read_json(protocol_path)
    screen = protocol["compression_screen"]
    require(protocol["pinned_sha256"][str(LC54)]==digest(LC54), "Changed historical observations")
    with np.load(LC54,allow_pickle=False) as old:
        observations = old["G_observations"]
        theta = old["theta"]
    nodes, modes, width, ranks = (screen[k] for k in ("physical_nodes","modes","leaf_width_max_bins","ranks"))
    layout = protocol["layout"]
    require(observations.shape == (screen["historical_G"],layout["full_real_dimension"])
            and len(nodes)*(len(nodes)-1)//2 == screen["pairs"],"Unexpected comparison denominator")
    fingerprints = {i:digest(physical/f"cov-{i}.npy") for i in nodes}
    tasks = [(mode,physical,protocol,nodes,width,ranks,observations,fingerprints) for mode in modes]
    started = perf_counter()
    if workers == 1:
        completed = [mode_run(*task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            future = [pool.submit(mode_run,*task) for task in tasks]
            completed = [job.result() for job in future]
    result_by_mode = {}
    out = dict(nodes=nodes, ranks=ranks, theta=theta[nodes], modes=modes,
               raw_observation_ids=np.arange(len(observations)),
               frequency_permutation=(np.arange(layout["full_real_dimension"])
                                      .reshape(layout["days"],-1,6).transpose(1,0,2).ravel()),
               pair_nodes=np.asarray(nodes)[np.stack(np.triu_indices(len(nodes),1),axis=1)])
    for name, archive, report in completed:
        result_by_mode[name] = report
        out.update({f"{name}_{k}":v for k,v in archive.items()})
    output.mkdir(parents=True,exist_ok=False)
    arrays = output/"compression-screen.npz"
    with arrays.open("xb") as f:
        np.savez_compressed(f,**out)
    report = dict(
        passed=True, purpose=screen["purpose"], protocol_sha256=digest(protocol_path),
        source_sha256=digest(Path(__file__)), array_sha256=digest(arrays),
        observation_file_sha256=digest(LC54), observation_values_sha256=array_digest(observations,"<f8"),
        anchor_sha256=digest(physical/"anchor.npy"), covariance_sha256=fingerprints,
        nodes=nodes, observations=observations.shape[0], leaf_width_max_bins=width, ranks=ranks,
        complete_configurations_expected=len(modes)*len(ranks), exact_recursive_row=nodes[-1],
        source_coordinate_order="day, frequency, real/negative-imaginary, stable XYZ channel",
        tree_coordinate_order=screen["ordering"],
        shared_internal_factorization="Exact per-point diagonal equilibration applied to all methods, with determinant restored",
        archived_xyz_jacobian=layout["full_real_dimension"]//3*np.log(6.),
        modes=result_by_mode, stage_admission_requires_no_compression_checks=True,
        compression_is_diagnostic=True, production_solver_accepted=False,
        independent_physical_confirmation_opened=False, legacy_sampling=protocol["legacy_sampling"],
        wall_s=perf_counter()-started,
    )
    (output/"compression-screen.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--protocol",type=Path,default=PROTOCOL)
    cli.add_argument("--physical",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--workers",type=int,choices=(1,2,3),default=1)
    args = cli.parse_args()
    run(args.protocol,args.physical,args.output,args.workers)
