#!/usr/bin/env python3
"""Independent 06.0.5 analytic and historical 60D Gaussian tree controls."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import cholesky, eigvalsh, solve_triangular

from sgwb_diffusion.likelihoods.tdcii_fixed_prewhitening import FixedWindowPrewhitening
from sgwb_diffusion.likelihoods.tdcii_frequency_tree import FrequencyGaussianTree, NonPositiveCoupling


PROTOCOL = Path("configs/research/route-b/v193-step0605/protocol.json")
HISTORICAL = Path("results/research/route-b/p66-tdcii-lc54/known-answer.npz")


def digest(path):
    with Path(path).open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def unstable(condition, reason):
    if not condition:
        raise ValueError(reason)


def relative(actual, expected):
    return float(np.linalg.norm(actual-expected)/np.linalg.norm(expected))


def vector_hash(x):
    return sha256(np.ascontiguousarray(x,dtype="<f8")).hexdigest()


def require_relative(metrics, threshold):
    unstable(all(np.isfinite(value) and value <= threshold for value in metrics.values()),
             f"Algebra tolerance {threshold} exceeded: {metrics}")


def analytic_two_bin():
    """The symmetric two-bin inverse square root has elementary eigenmodes."""
    first_sigma, second_sigma = 2., 3.
    rho = .37
    c = np.array([[first_sigma**2,first_sigma*second_sigma*rho],
                  [first_sigma*second_sigma*rho,second_sigma**2]])
    factor = FrequencyGaussianTree.factor(c,coordinates_per_bin=1,leaf_width=1)
    orthogonal = np.array([[1.,1.],[1.,-1.]])/np.sqrt(2)
    eigenvalues = np.array([1+rho,1-rho])
    manual_q = (orthogonal @ np.diag(eigenvalues**(-.5)) @ orthogonal.T) / [first_sigma,second_sigma]
    manual_logdet = 2*np.log(first_sigma*second_sigma)+np.log1p(-rho**2)
    observations = np.array([[.3,-1.,2.],[1.2,.4,-.5]])
    manual_white = manual_q@observations
    manual_solve = np.linalg.solve(c,observations)
    result = dict(
        whitening_relative=relative(factor.whiten(observations),manual_white),
        whitening_transpose_relative=relative(factor.whiten_adjoint(observations),manual_q.T@observations),
        inverse_whitening_relative=relative(factor.unwhiten(manual_white),observations),
        solve_relative=relative(factor.solve(observations),manual_solve),
        action_relative=relative(factor.matvec(observations),c@observations),
        absolute_logdet_nat_error=float(abs(factor.logdet-manual_logdet)),
        absolute_logpdf_nat_error=float(np.max(np.abs(factor.logpdf(observations)
            +.5*(np.sum(manual_white**2,axis=0)+manual_logdet+2*np.log(2*np.pi))))),
        storage_bytes=factor.storage_bytes,
    )
    require_relative({k:v for k,v in result.items() if k != "storage_bytes"},1e-10)
    return result


def rejected_bad_covariances():
    checks = []
    for rho in (1.,1.01):
        covariance = np.array([[1.,rho],[rho,1.]])
        # A rejected test must reach the cross-block check, not an earlier
        # input guard or a failed standalone one-dimensional leaf.
        try:
            FrequencyGaussianTree.factor(covariance,coordinates_per_bin=1,leaf_width=1)
        except NonPositiveCoupling as exc:
            unstable(exc.frequency_positions == (0,1,2) and exc.rho >= 1.,
                     "Rejection was not a positive-definiteness rejection")
            checks.append(dict(requested_rho=rho,reported_rho=exc.rho,frequency_split=list(exc.frequency_positions)))
        else:
            raise ValueError(f"Accepted noncontractive coupling {rho}")
    return checks


def random_truncation_control(rng):
    """Check exact and reduced models as represented covariances, and verify eta."""
    a = rng.normal(size=(90,12))
    original = np.eye(len(a)) + (a@a.T)/100.
    action = rng.normal(size=(len(a),3))
    full = FrequencyGaussianTree.factor(original,coordinates_per_bin=3,leaf_width=5)
    low = FrequencyGaussianTree.factor(original,coordinates_per_bin=3,leaf_width=5,rank=3,capture_basis=True)
    q = low.whiten(np.eye(len(a)))
    represented = low.matvec(np.eye(len(a)))
    difference = q @ (original-represented) @ q.T
    eta = float(np.max(np.abs(eigvalsh((difference+difference.T)/2))))
    replay = FrequencyGaussianTree.factor(original,coordinates_per_bin=3,leaf_width=5,
                                          rank=3,frozen_basis=low.basis(),audit_residual=True)
    frozen_error = relative(replay.matvec(action),low.matvec(action))
    algebra = dict(
        full_action_relative=relative(full.matvec(action),original@action),
        truncated_solve_relative=relative(low.solve(action),np.linalg.solve(represented,action)),
        truncated_whitening_relative=relative(q@represented@q.T,np.eye(len(a))),
        frozen_same_point_action_relative=frozen_error,
    )
    require_relative(algebra,1e-10)
    unstable(0 < eta <= low.relative_covariance_error_bound+1e-12,
             "Structural truncation envelope failed its measured dense control")
    return dict(**algebra,rank=3,measured_eta=eta,analytical_truncation_eta=low.relative_covariance_error_bound,
                true_action_difference_relative=relative(low.matvec(action),original@action),
                residual_audited_freeze_eta=replay.relative_covariance_error_bound)


def physical_reference(cfg, physical):
    reference_path = Path(cfg["reference_archive"])
    cache = json.loads(Path(cfg["physical_cache_manifest"]).read_text())
    archive = Path(cfg["window_archive"])
    with (np.load(HISTORICAL,allow_pickle=False) as h,
          np.load(reference_path,allow_pickle=False) as raw,
          np.load(archive,allow_pickle=False) as factors):
        theta, observations, mini = h["theta"], h["G_observations"], raw["small_indices"]
        expected = raw["small_stable_reference"]
        np.testing.assert_array_equal(theta,raw["theta"])
        np.testing.assert_array_equal(observations[:,mini],raw["G_observations_60"])
        full_window_fingerprint = factors["fingerprint"].item()
    layout = cfg["layout"]
    local_bins = np.asarray(layout["projection_fft_bins"])
    days = layout["days"]
    coords = 6*days
    deuter = FixedWindowPrewhitening.from_window(layout["fft_samples"],[local_bins]*days)
    permutation = np.arange(coords*len(local_bins)).reshape(days,len(local_bins),6).transpose(1,0,2).ravel()
    z = deuter.forward(observations[:,mini]).T[permutation]
    identity = np.eye(len(permutation))
    stable_xyz_log_jac = float(len(permutation)/3*np.log(6))
    j = deuter.logabsdet + stable_xyz_log_jac
    quantities = {k:[] for k in ("matrix_action_relative","inverse_factor_relative","whitening_relative",
                                 "solve_relative","whiten_adjoint_relative","tree_logdet","dense_logdet",
                                 "tree_quadratic","dense_quadratic","tree_logpdf","dense_logpdf",
                                 "stored_factor_bytes","frequency_merges","largest_retained_rho")}
    started = perf_counter()
    for i, point in enumerate(theta):
        path = physical/f"cov-{i}.npy"
        row = cache["matrices"][i+1]
        unstable(digest(path) == row["sha256"] and np.array_equal(point,row["theta"]),
                 f"Physical covariance digest changed at {i}")
        full = np.load(path,mmap_mode="r",allow_pickle=False)
        selected = full[np.ix_(mini,mini)]
        transformed = deuter.covariance(selected)[np.ix_(permutation,permutation)]
        transformed = (transformed+transformed.T)/2
        scale = np.sqrt(transformed.diagonal())
        equilibrium = transformed/scale[:,None]/scale[None,:]
        y = z/scale[:,None]
        factor = FrequencyGaussianTree.factor(equilibrium,coordinates_per_bin=coords,leaf_width=1)
        lower = cholesky(equilibrium,lower=True)
        dense_y = solve_triangular(lower,y,lower=True)
        dense_solution = solve_triangular(lower,dense_y,lower=True,trans="T")
        explicit_w = factor.whiten(identity)
        rec_y = factor.whiten(y)
        inv = factor.unwhiten(identity)
        real_logdet_scale = float(2*np.log(scale).sum())
        dense_logdet = real_logdet_scale+float(2*np.log(lower.diagonal()).sum())
        tree_logdet = real_logdet_scale+factor.logdet
        q = np.sum(rec_y**2,axis=0)
        q0 = np.sum(dense_y**2,axis=0)
        ell = factor.logpdf(y,log_jacobian=j-.5*real_logdet_scale)
        ell0 = -.5*(q0+dense_logdet+len(permutation)*np.log(2*np.pi))+j
        merges = [visit for visit in factor.nodes if visit["kind"]=="coupling"]
        row = dict(
            matrix_action_relative=relative(factor.matvec(identity),equilibrium),
            inverse_factor_relative=relative(inv@explicit_w,identity),
            whitening_relative=relative(explicit_w@equilibrium@explicit_w.T,identity),
            solve_relative=relative(factor.solve(y),dense_solution),
            whiten_adjoint_relative=relative(factor.whiten_adjoint(y),explicit_w.T@y),
            tree_logdet=tree_logdet,dense_logdet=dense_logdet,
            tree_quadratic=q,dense_quadratic=q0,tree_logpdf=ell,dense_logpdf=ell0,
            stored_factor_bytes=factor.storage_bytes,frequency_merges=len(merges),
            largest_retained_rho=max(item["rho_retained"] for item in merges),
        )
        for key,value in row.items():
            quantities[key].append(value)
        unstable(len(merges) == 4 and factor.relative_covariance_error_bound == 0., "Full-rank tree scope")
    quantities = {k:np.asarray(v) for k,v in quantities.items()}
    differences = quantities["tree_logpdf"]-expected
    qdiff = quantities["tree_quadratic"]-quantities["dense_quadratic"]
    ldiff = quantities["tree_logdet"]-quantities["dense_logdet"]
    ctrl = quantities["tree_logpdf"]-quantities["dense_logpdf"]
    results = dict(
        relative_checks={k:float(values.max()) for k,values in quantities.items() if k.endswith("_relative")},
        same_covariance_absolute_logpdf_nat=float(np.max(np.abs(ctrl))),
        same_covariance_max_pair_logpdf_nat=float(np.ptp(ctrl,axis=0).max()),
        archive_absolute_logpdf_nat=float(np.max(np.abs(differences))),
        archive_pair_difference_nat=float(np.ptp(differences,axis=0).max()),
        logdet_absolute_difference_nat=float(np.max(np.abs(ldiff))),
        quadratic_absolute_difference=float(np.max(np.abs(qdiff))),
        max_retained_rho=float(quantities["largest_retained_rho"].max()),
        counted_array_bytes_per_factor=np.unique(quantities["stored_factor_bytes"]).tolist(),
        full_reference_window_fingerprint=full_window_fingerprint,
        projected_window_fingerprint=deuter.fingerprint,projected_window_logabsdet=deuter.logabsdet,
        xyz_basis_logabsdet=stable_xyz_log_jac,frequency_leaf_width=1,
        frequency_leaves=5,frequency_binary_merges=4,parameters=len(theta),
        historical_g_observations=observations.shape[0],observation_sha256=vector_hash(observations[:,mini]),
        dimension=len(permutation),wall_seconds=perf_counter()-started,
    )
    require_relative(results["relative_checks"],cfg["error_budget"]["algebra_relative_max"])
    nat_errors = {k:v for k,v in results.items() if k.endswith("_nat") or k=="quadratic_absolute_difference"}
    require_relative(nat_errors,1e-7)
    quantities.update(theta=theta,frequency_permutation=permutation,observed_indices=mini,
                      archived_logpdf=expected,retained_frequency_bins=local_bins)
    return results, quantities


def run(protocol, matrices, output):
    cfg = json.loads(protocol.read_text())
    for name, checksum in cfg["pinned_sha256"].items():
        unstable(digest(name) == checksum,f"Frozen input changed: {name}")
    random = np.random.default_rng(np.random.SeedSequence([cfg["development_randomness"]["root"],605,196]))
    controls = dict(analytic_two_bin=analytic_two_bin(),rejected_controls=rejected_bad_covariances(),
                    random_small_truncation=random_truncation_control(random))
    physical, quantities = physical_reference(cfg,matrices)
    output.mkdir(parents=True,exist_ok=False)
    archive = output/"known-answer-60d.npz"
    with archive.open("xb") as handle:
        np.savez_compressed(handle,**quantities)
    receipt = dict(passed=True,protocol_sha256=digest(protocol),archive_sha256=digest(archive),
                   runner_sha256=digest(__file__),analytic_controls=controls,physical_60d=physical,
                   legacy_sampling=cfg["legacy_sampling"],independent_physical_confirmation_opened=False)
    (output/"known-answer-60d.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
    print(json.dumps(receipt,indent=2,allow_nan=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol",type=Path,default=PROTOCOL)
    ap.add_argument("--physical",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    inputs = ap.parse_args()
    run(inputs.protocol,inputs.physical,inputs.out)
