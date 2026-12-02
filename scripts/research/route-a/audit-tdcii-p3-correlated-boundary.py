#!/usr/bin/env python3
"""Audit the correlated pilot at low noise against a 60-digit density oracle."""

import argparse
from decimal import Decimal, localcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import runpy
from time import perf_counter

import numpy as np

from verify_tdcii_p2_pilot import ROOT, file_digest, read
from sgwb_diffusion.likelihoods.tdcii_correlated import MODES, load_tdcii_correlated, packed_probes


HERE = Path(__file__).resolve()
CHECKER = HERE.with_name("check-tdcii-p3-correlated.py")
MATRIX = ROOT / "configs/research/route-a/tdcii-p3-experiment-matrix.json"
EVIDENCE = ROOT / "results/research/route-a/p3-tdcii-correlated"
CHANNELS = ((1, -1, 0), (1, 1, -2), (1, 1, 1))
FRACTIONS = (0, 1e-6, 1e-4, 1e-2, .1, 1)
TOLERANCE = 1e-7
PI = Decimal("3.1415926535897932384626433832795028841971693993751058209749445923078164")


def rotate_blocks(matrices):
    """Independent Decimal channel sums of the published float64 cache entries."""
    m = np.asarray(matrices)
    out = np.empty(m.shape, dtype=m.dtype)
    flat, target = m.reshape(-1, 3, 3), out.reshape(-1, 3, 3)
    filters = [[(i, j, a[i]*b[j]) for i,j in np.ndindex(3,3) if a[i]*b[j]]
               for a in CHANNELS for b in CHANNELS]
    with localcontext() as ctx:
        ctx.prec = 60
        for k, block in enumerate(flat):
            for (i,j), terms in zip(np.ndindex(3,3), filters):
                real = sum(Decimal.from_float(float(block[x,y].real))*w for x,y,w in terms)
                if np.iscomplexobj(m):
                    imag = sum(Decimal.from_float(float(block[x,y].imag))*w for x,y,w in terms)
                    target[k,i,j] = complex(real, imag)
                else:
                    target[k,i,j] = float(real)
    return out


def rotate_moment(m):
    n = m.shape[-1]//3
    tiles = m.reshape(*m.shape[:-2], n,3,n,3).swapaxes(-3,-2)
    return rotate_blocks(tiles).swapaxes(-3,-2).reshape(m.shape)


def rotate_vector(x):
    with localcontext() as ctx:
        ctx.prec = 60
        return np.array([float(sum(Decimal.from_float(float(v))*w for v,w in zip(row,coeff)))
                         for row in x.reshape(-1,3) for coeff in CHANNELS])


def decimal_loglike(cov, vectors):
    """Factor once in Decimal and evaluate raw XYZ density with the Jacobian."""
    with localcontext() as ctx:
        ctx.prec = 60
        n = len(cov)
        a = [[Decimal.from_float(float(v)) for v in row] for row in cov]
        scale = [a[i][i].sqrt() for i in range(n)]
        lower = [[Decimal(0)]*n for _ in range(n)]
        for i in range(n):
            for j in range(i+1):
                term = a[i][j]/(scale[i]*scale[j]) - sum(lower[i][k]*lower[j][k] for k in range(j))
                lower[i][j] = term.sqrt() if i == j else term/lower[j][j]
        norm = n*(2*PI).ln() + 2*sum((lower[i][i]*scale[i]).ln() for i in range(n))
        jacobian = (n//3)*Decimal(6).ln()
        ratios = []
        for y in vectors:
            sol = []
            for i,v in enumerate(y):
                residual = Decimal.from_float(float(v))/scale[i]
                sol.append((residual-sum(lower[i][j]*z for j,z in enumerate(sol)))/lower[i][i])
            ratios.append(float(jacobian-(norm+sum(z*z for z in sol))/2))
        return np.array(ratios)


def joint_whitened_check(ensemble, model, truth, positions, oracle):
    """Check cross-coordinate whitening with independent P2.7 G observations."""
    with np.load(ensemble, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["theta"][1],truth)
        g = np.array([packed_probes(x,positions) for x in data["G_fft_xyz"][1]])
    d = g.shape[1]
    result = {}
    rng = np.random.default_rng(260317)
    # Compare the full centered covariance to Gaussian realizations of the same size.
    reference = rng.standard_normal((1024,len(g),d))
    reference -= reference.mean(axis=1,keepdims=True)
    cov = reference.transpose(0,2,1) @ reference/(len(g)-1)
    level = np.linalg.norm(cov-np.eye(d), axis=(-2,-1))
    for mode in MODES:
        whitened,_ = oracle["distances"](g,np.asarray(model[mode].covariance(truth)))
        error = float(np.linalg.norm(np.cov(whitened,rowvar=False)-np.eye(d)))
        result[mode] = {"gaussian_realizations":len(g),"dimension":d,"frobenius_error":error,
                        "reference_percentile":float(np.mean(level<=error))}
    if result[MODES[2]]["reference_percentile"]>.99:
        raise ValueError("Coupled Gaussian whitening failed the joint covariance check")
    return result


def run(args):
    started = perf_counter()
    original = read(EVIDENCE/"verification.json")
    if (file_digest(args.cache)!=original["cache_sha256"] or file_digest(args.fixture)!=original["fixture_sha256"]
            or file_digest(args.ensemble)!=original["p2_7_ensemble_sha256"]):
        raise ValueError("Input fingerprints changed")
    reference = runpy.run_path(str(CHECKER))
    with np.load(args.cache,allow_pickle=False) as data:
        saved = dict(data)
    positions = saved["probe_positions"]
    try:
        load_tdcii_correlated(MATRIX,args.fixture,args.cache,"E5",expected_cache_sha256="0"*64)
    except ValueError as error:
        if "SHA-256" not in str(error):
            raise
    else:
        raise ValueError("Bad cache digest accepted")
    with TemporaryDirectory(prefix="tdcii-correlated-negative-") as folder:
        path = Path(folder)/"invalid-cache.npz"
        for field, values in (
                ("stationary_frequency_hz", saved["stationary_frequency_hz"]*2),
                ("uncut_catalogue_power", np.zeros_like(saved["uncut_catalogue_power"]))):
            np.savez(path, **{**saved, field: values})
            try:
                load_tdcii_correlated(MATRIX,args.fixture,path,"E5")
            except ValueError:
                pass
            else:
                raise ValueError(f"Invalid cache {field} accepted")
    cases, models, vectors = {}, {}, []
    for selection in ("primary_interior_pair","secondary_interior_pair"):
        for eid in ("E5","E6"):
            key = selection+"/"+eid
            entry, modes = load_tdcii_correlated(MATRIX,args.fixture,args.cache,eid,selection,
                                                expected_cache_sha256=original["cache_sha256"], include_conditioned=True)
            cases[key],models[key] = entry["case"],modes
            vectors.append(rotate_vector(packed_probes(entry["case"]["data/fft_xyz"],positions)))
    first = next(iter(cases))
    case = cases[first]
    truth = case["parameters_true"]
    rotated_case = {**case, **{f"tables/{k}":rotate_blocks(case[f"tables/{k}"])
                              for k in ("response","acc_transfer","oms_transfer")}}
    transformed = {**saved, "summed_response": rotate_blocks(saved["summed_response"])}
    for key in ("acc_real_for_code_unit","oms_real_for_code_unit","galactic_left","galactic_pseudo"):
        transformed[key] = rotate_moment(saved[key])
    dimension = len(vectors[0])
    groups = np.tile(np.repeat(np.arange(dimension//6),3),2)
    mask = groups[:,None] == groups
    tested = []
    grid = []
    for a in FRACTIONS:
        for o in FRACTIONS:
            theta = truth.copy()
            theta[:2] *= (a,o)
            grid.append(("truth_spectrum",a,o,theta))
    bounds = load_tdcii_correlated(MATRIX,args.fixture,args.cache,"E5")[0]["prior_bounds_code"]
    rng = np.random.default_rng(260318)
    spectra = rng.uniform(bounds[2:,0],bounds[2:,1],(12,len(truth)-2))
    for spectrum in spectra:
        for a,o in ((0,0),(1e-2,1e-2)):
            grid.append(("off_anchor_spectrum",a,o,np.r_[truth[:2]*(a,o),spectrum]))
    for family,a,o,theta in grid:
        joint,gal = reference["reference_finite"](theta,transformed)
        expected = (reference["reference_local"](theta,transformed,rotated_case,positions,np.where(mask,gal,0)),
                    np.where(mask,joint,0),joint)
        for mode,cov in zip(MODES,expected):
            oracle = decimal_loglike(cov,vectors)
            actual = np.array([float(m[mode].loglike(theta)) for m in models.values()])
            own_cov = np.asarray(models[first][mode].conditioned_covariance(theta))
            own = decimal_loglike(own_cov,vectors)
            scale = np.sqrt(np.diag(cov))
            scaled = cov/(scale[:,None]*scale)
            error = np.abs(oracle-actual)
            tested.append({"family":family,"theta_code":theta.tolist(),"acc_fraction":a,"oms_fraction":o,"mode":mode,
                           "solver_max_abs_error_at_same_covariance":float(np.max(np.abs(own-actual))),
                           "max_end_to_end_absolute_error":float(error.max()),
                           "actual_loglike":actual.tolist(),"decimal_oracle_loglike":oracle.tolist(),
                           "scaled_condition_number":float(np.linalg.cond(scaled))})
    max_error = max(x["max_end_to_end_absolute_error"] for x in tested)
    worst = max(tested,key=lambda x:x["max_end_to_end_absolute_error"])
    if max_error > TOLERANCE:
        raise ValueError(f"Boundary likelihood regression {worst}")
    validation = joint_whitened_check(args.ensemble,models[first],truth,positions,reference)
    result = {
        "status":"pass_correlated_low_noise_grid_and_joint_gaussian_whitening",
        "fixture_sha256":original["fixture_sha256"],"cache_sha256":original["cache_sha256"],
        "ensemble_sha256":original["p2_7_ensemble_sha256"],"frozen_coordinate_count_real":dimension,
        "code_sha256":{str(x.relative_to(ROOT)):file_digest(x) for x in (HERE,CHECKER,
            ROOT/"src/sgwb_diffusion/likelihoods/tdcii_correlated.py",
            ROOT/"src/sgwb_diffusion/likelihoods/tdcii_null_basis.py")},
        "oracle_scope":"Decimal 60-digit basis sums and Cholesky applied to the published float64 transfer and moment tables; independent NumPy Fourier projection",
        "boundary_fractions_of_truth":FRACTIONS,"regular_error_limit":TOLERANCE,
        "scalar_density_comparisons":len(tested)*len(cases),
        "cache_negative_controls":["wrong SHA-256","wrong stationary frequency grid","zero uncut catalogue power"],
        "max_end_to_end_absolute_error":max_error,
        "max_solver_only_absolute_error":max(x["solver_max_abs_error_at_same_covariance"] for x in tested),
        "max_double_zero_absolute_error":max(x["max_end_to_end_absolute_error"] for x in tested
                                            if x["acc_fraction"]==x["oms_fraction"]==0),
        "gaussian_joint_whitening":validation,"cases":list(cases),"grid_results":tested,
        "wall_seconds":perf_counter()-started,
    }
    with args.output.open("x") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print(f"PASS: {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("fixture","cache","ensemble","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    run(parser.parse_args())
