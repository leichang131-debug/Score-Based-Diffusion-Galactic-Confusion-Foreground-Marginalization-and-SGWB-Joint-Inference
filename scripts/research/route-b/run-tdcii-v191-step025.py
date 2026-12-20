#!/usr/bin/env python3
"""Validate the frozen explicit non-Gaussian E and its source-block truncations."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import runpy
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy.special import logsumexp, roots_hermitenorm
from scipy.stats import multivariate_normal

from tdcii_explicit_covariance import CovarianceKernel
from tdcii_explicit_density import ExplicitDensity, phase_blocks
from tdcii_explicit_tensor import build_caches, compare_tensors

SCRIPTS = Path("scripts/research/route-b")
CONFIG = Path("configs/research/route-b/tdcii-v191-step025.json")
RESULTS = Path("results/research/route-b")
METHODS = ("D", "E", "source_1pct", "source_5pct", "source_10pct")


def check(condition, message):
    if not np.all(condition):
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n")


def protocol():
    cfg = read(CONFIG)
    commit = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", str(CONFIG)], text=True
    ).strip()
    check(subprocess.check_output(["git", "show", f"{commit}:{CONFIG}"]) == CONFIG.read_bytes(),
          "Use the Git-frozen protocol")
    for name, sha in cfg["pinned_sha256"].items():
        check(digest(Path(name)) == sha, f"Changed pinned input {name}")
    gate = read(RESULTS / "v191-step024/verification.json")
    check(gate["admission"]["step025_prototype"] and all(cfg["sampling"].values()), "Handoff")
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        check(os.environ.get(var) == str(cfg["evaluation"]["threads"]), f"Frozen thread count: {var}")
    return cfg, commit


def new_density(evaluated, bank, log_unit, design, n_phase=4):
    c, amplitude, dc, dlogamplitude = evaluated
    return ExplicitDensity(c, dc, bank, amplitude, dlogamplitude, log_unit,
                           design["lambda"], design["delta_max"], n_phase)


def source_bank(old, ctx, kernel, positions, step1, old_cfg, scale):
    batches, gram, src_error, gram_error = old["library"](
        ctx, kernel, positions, step1, old_cfg["engineering"]
    )
    scaled = [(band, ix, a/scale[ix], b/scale[ix]) for band, ix, a, b in batches]
    return scaled, gram / scale[:, None] / scale, src_error, gram_error


def ranking(batches, transform, amp, fractions):
    values = []
    for band, ix, a, b in batches:
        x = a @ transform[ix]
        y = b @ transform[ix]
        values.append(.5 * amp[band]**2 * np.sum(x*x+y*y, axis=1))
    power = np.concatenate(values)
    order = np.argsort(-power, kind="stable")
    masks = []
    for fraction in fractions:
        mask = np.zeros(len(power), dtype=bool)
        mask[order[:math.ceil(fraction*len(power))]] = True
        masks.append(mask)
    return masks, order


def direction_probes(batches, transform, order, preset):
    # The first two anchor-ranked sources and their four merged axes.
    requested = order[:2]
    vectors = []
    total = 0
    for band, cols, a, b in batches:
        for index in requested[(requested >= total) & (requested < total+len(a))] - total:
            x, y = a[index] @ transform[cols], b[index] @ transform[cols]
            for v in (x, x+y, y, y-x):
                if np.linalg.norm(v) > 0:
                    vectors.append((int(index)+total, len(vectors), v/np.linalg.norm(v)))
        total += len(a)
    check(len(vectors) == 8, "Two frozen source-axis probes, four nonzero per source")
    vectors.sort(key=lambda value: (int(value[0] != requested[0]), value[1]))
    return np.vstack((preset, np.array([val[2] for val in vectors])))


def fixtures(batches, gram, evaluated, seed, index, nrep):
    cov, amp, _, _ = evaluated
    C_fg = np.einsum("b,bij->ij", amp**2, gram)
    C_others = cov - C_fg
    L, L_other = np.linalg.cholesky(cov), np.linalg.cholesky((C_others+C_others.T)/2)
    total = sum(len(batch[-1]) for batch in batches)
    rows = []
    for rep in range(nrep):
        nuisance = np.random.default_rng([seed,index,rep,1]).normal(size=len(cov))
        phases = np.random.default_rng([seed,index,rep,2]).uniform(0., 2*np.pi, total)
        co, si = np.cos(phases), np.sin(phases)
        foreground = np.zeros(len(cov))
        start = 0
        for band, cols, a, b in batches:
            end = start + len(a)
            foreground[cols] += amp[band]*(co[start:end] @ a + si[start:end] @ b)
            start = end
        rows.append([L @ nuisance, L_other @ nuisance + foreground])
    return np.array(rows).reshape(-1, len(cov))


def known_answer(design, nodes, weights):
    # Separate raw Gaussian reference, with nontrivial covariance, scale and moving band amplitude.
    a = np.array([[.11,.07,-.02],[-.05,.09,.17]])
    b = np.array([[.04,-.08,.12],[.01,.07,-.09]])
    blocks = phase_blocks([(0, np.arange(3), a, b)])
    C = np.array([[1.2,.1,.2],[.1,.9,.06],[.2,.06,1.1]])
    dc = np.array([[[.2,.05,.04],[.05,-.1,0],[.04,0.,.07]]])
    scale = np.array([.13, 1.8, .04])
    observation = np.array([[.15,.8,-1.1],[1.9,-.1,.3]])
    log_unit = np.log(scale).sum()
    amp = np.array([1.05])
    dl_amp = np.array([[.2]])
    E = new_density((C, amp, dc, dl_amp), blocks, log_unit, design)
    observed, score = E.evaluate(observation)

    def direct(s):
        cov = C + s * dc[0]
        amp1 = amp[0]*np.exp(.2*s)
        lo = np.linalg.cholesky(cov)
        c = np.concatenate([a*np.cos(j*np.pi/4)+b*np.sin(j*np.pi/4) for j in range(8)])
        v = amp1 * np.linalg.solve(lo, c.T).T
        norm = np.linalg.norm(v, axis=1)
        mass = norm**4/8
        delta = (mass.sum()/(2*design["lambda"]))**.25
        rows = [np.log1p(-design["lambda"]) + multivariate_normal.logpdf(
            observation*scale, cov=cov*scale[:,None]*scale)]
        for u, w in zip(v/norm[:,None], mass, strict=True):
            moved = lo @ u * scale
            cov1 = cov*scale[:,None]*scale - delta**2*np.outer(moved,moved)
            for sign in (-1, 1):
                rows.append(np.log(design["lambda"]*w/mass.sum()/2) + multivariate_normal.logpdf(
                    observation*scale, mean=sign*delta*moved, cov=cov1))
        return logsumexp(rows, axis=0)

    numeric = (direct(1e-5)-direct(-1e-5))/(2e-5)
    zero = new_density((C, amp, dc, dl_amp), [], log_unit, design)
    zlog, zscore = zero.evaluate(observation)
    raw = observation*scale
    zero_answer = multivariate_normal.logpdf(raw, cov=C*scale[:,None]*scale)
    dense_numeric = (multivariate_normal.logpdf(raw, cov=(C+1e-5*dc[0])*scale[:,None]*scale) -
                     multivariate_normal.logpdf(raw, cov=(C-1e-5*dc[0])*scale[:,None]*scale))/(2e-5)
    cap_rejected = False
    try:
        new_density((C, amp*100, dc, dl_amp), blocks, log_unit, design)
    except ValueError as ex:
        cap_rejected = "exceeds cap" in str(ex)
    check(cap_rejected, "Out-of-cap fixture must be rejected")
    return dict(known_density=float(np.max(np.abs(observed-direct(0)))),
                known_score=float(np.max(np.abs(score[:,0]-numeric))),
                zero_density=float(np.max(np.abs(zlog-zero_answer))),
                zero_score=float(np.max(np.abs(zscore[:,0]-dense_numeric))),
                known_moments=E.moment_errors(nodes, weights).tolist(),
                cap_rejected=cap_rejected)


def measure(model_bank, y, kernel, theta, directions, log_unit, design, repeats):
    result = np.empty((repeats, 2))
    for rep in range(repeats):
        start = perf_counter()
        candidate = new_density(kernel.evaluate(theta, directions), model_bank, log_unit, design)
        candidate.evaluate(y)
        result[rep, 0] = perf_counter()-start
        start = perf_counter()
        candidate.evaluate(y)
        result[rep, 1] = perf_counter()-start
    return result


def matrix_ball(tensor, vector):
    return [np.max(np.abs(tensor["K_ref"]-tensor["K_E"])),
            np.max(np.abs(tensor["k4_ref"]-tensor["k4_E"])),
            abs(tensor["H_ref"]-tensor["H_E"]), np.sqrt(tensor["full_error_squared"]),
            abs(tensor["H_E"]-vector)]


def evaluate_panel(args, cfg, commit, start):
    d, e = cfg["design"], cfg["evaluation"]
    gates = e["thresholds"]
    old = runpy.run_path(str(SCRIPTS / "verify-tdcii-v19-step02.py"))
    old_cfg = read(old["CONFIG"])
    step1, _ = old["input_checks"](old_cfg)
    lc = runpy.run_path(str(SCRIPTS / "run-tdcii-p66-lc57.py"))
    project = runpy.run_path(str(SCRIPTS / "audit-tdcii-p66-lc5.py"))["project_stationary"]
    with np.load(old["KERNEL"], allow_pickle=False) as file:
        raw_kernel = dict(file)
    with np.load(d["center_archive"], allow_pickle=False) as file:
        theta = file["theta"]
        original_H = file["H"][d["center_rows"]]
    reference = lc["covariance_kernel"](raw_kernel)
    scale = np.sqrt(np.diag(reference(theta[d["anchor_row"]])))
    log_unit = np.log(scale).sum()
    kernel = CovarianceKernel(raw_kernel, project, scale)
    preset = np.asarray(old_cfg["coordinates"]["independent_directions"])
    registered = np.asarray(read(RESULTS/"p66-tdcii-lc58-prep/confirmation-plan.json")["directions"])
    dirs = np.vstack((registered, np.diag(np.ptp(old_cfg["design"]["bounds_code"], axis=1))))
    basis = lc["bases"]()
    args.out.mkdir(parents=True, exist_ok=False)

    source_start = perf_counter()
    ctx = runpy.run_path(str(SCRIPTS / "run-tdcii-p6-pn.py"))["load_context"](point_index=1)
    batches, gram, source_error, gram_error = source_bank(
        old, ctx, raw_kernel, np.asarray(cfg["observation"]["positions"]), step1, old_cfg, scale
    )
    source_seconds = perf_counter() - source_start
    check(source_error <= gates["source_sum_peak_relative"] and
          gram_error <= gates["gram_peak_relative"], "Stage 01 source and covariance closure")
    anchor_cov, amplitude, _, _ = kernel.evaluate(theta[d["anchor_row"]])
    anchor_map = np.linalg.solve(np.linalg.cholesky(anchor_cov).T, basis)
    masks, rank = ranking(batches, anchor_map, amplitude, d["selected_fraction"])
    full = phase_blocks(batches, rows_per_block=e["source_block_rows"])
    banks = [[], full] + [phase_blocks(batches, take=mask, rows_per_block=e["source_block_rows"])
                         for mask in masks]
    half_size = phase_blocks(batches, rows_per_block=e["repeat_block_rows"])
    eight = phase_blocks(batches, rows_per_block=e["repeat_block_rows"], merged=False)
    tensor_start = perf_counter()
    tensor_caches = build_caches(batches, masks)
    tensor_seconds = perf_counter()-tensor_start
    hermite_x, hermite_w = roots_hermitenorm(e["hermite_nodes"])
    known = known_answer(d, hermite_x, hermite_w)
    check(known["known_density"] <= gates["known_density_nat"] and
          known["known_score"] <= gates["known_score_nat_per_u"] and
          known["zero_density"] <= gates["zero_identity_nat"] and
          known["zero_score"] <= gates["zero_identity_score_nat_per_u"], "LC2 known answers")

    centers = theta[d["center_rows"]]
    moments, tensors, checks, densities, gradients, stencils, all_timing, observations = (
        [] for _ in range(8)
    )
    for i, t in enumerate(centers):
        value = kernel.evaluate(t)
        cov, amp, _, _ = value
        old_cov = reference(t) / scale[:, None] / scale
        np.testing.assert_allclose(cov, old_cov, rtol=0, atol=1e-12)
        np.testing.assert_allclose(amp, old["weights"](raw_kernel,t), rtol=1e-12, atol=0)
        white = np.linalg.solve(np.linalg.cholesky(cov).T, basis)
        probes = direction_probes(batches, white, rank, preset)
        tensor = compare_tensors(tensor_caches, white, amp, probes)
        E_panel = [new_density(value, bank, log_unit, d) for bank in banks]
        tensor_check = matrix_ball(tensor, E_panel[1].H)
        check(np.max(tensor_check) <= gates["tensor_abs"], f"Tensor closure, row {i}")
        check(abs(tensor["H_ref"] - original_H[i]) <= gates["tensor_abs"], "02.4 H cross-check")
        check(np.allclose(tensor["H_compressed"], [x.H for x in E_panel[2:]], atol=1e-12, rtol=0),
              "Retained H cross-check")
        moment = np.array([E.moment_errors(hermite_x, hermite_w) for E in E_panel])
        check(moment[:,0] <= gates["weight_abs"], "Density normalization")
        check(np.max(moment[:,1:3]) <= gates["mean_cov_abs"] and
              np.max(moment[:,3]) <= gates["tensor_abs"], "Numerical scalar moments")
        moments.append(moment)
        tensors.append(tensor)
        checks.append(tensor_check)
        observations.append(fixtures(batches, gram, value, d["observation_stream"],
                                     d["center_rows"][i], d["replicates"]))
        print(f"02.5 moments and tensor verified at center {i+1}/{len(centers)}", flush=True)

    # Fixed-observation derivatives and numerical comparisons after all moment checks.
    lc1_ref, lc1_base, block_ref, stencil_valid = [], [], [], []
    for i, (t, obs) in enumerate(zip(centers, observations, strict=True)):
        main_value = kernel.evaluate(t, dirs)
        analytic = [new_density(main_value, bank, log_unit, d).evaluate(obs) for bank in banks]
        densities.append(np.stack([pair[0] for pair in analytic]))
        gradients.append(np.stack([pair[1] for pair in analytic]))
        rough, medium, fine, finest = e["fd_steps"]
        all_scores = np.zeros((len(METHODS), len(obs), len(dirs), len(e["fd_steps"])))
        valid = np.zeros((len(dirs),len(e["fd_steps"])), dtype=bool)
        local_8, local_4, local_block = [], [], []
        for j, v in enumerate(dirs):
            for k, h in enumerate(e["fd_steps"]):
                if j >= len(registered) and h in (rough, medium):
                    continue
                valid[j,k] = True
                plus_minus = []
                for sign in (-1,1):
                    value = kernel.evaluate(t+sign*h*v)
                    log = np.stack([new_density(value, bank, log_unit, d).evaluate(obs)[0] for bank in banks])
                    plus_minus.append(log)
                    if k == 0:
                        local_4.append(log)
                        local_8.append(new_density(value,eight,log_unit,d,n_phase=8).evaluate(obs)[0])
                        local_block.append(new_density(value,half_size,log_unit,d).evaluate(obs)[0])
                all_scores[:,:,j,k] = (plus_minus[1]-plus_minus[0])/(2*h)
        stencils.append(all_scores)
        stencil_valid.append(valid)
        value = kernel.evaluate(t)
        local_4.append(densities[-1])
        local_8.append(new_density(value,eight,log_unit,d,n_phase=8).evaluate(obs)[0])
        local_block.append(new_density(value,half_size,log_unit,d).evaluate(obs)[0])
        lc1_ref.append(np.array(local_8))
        lc1_base.append(np.array(local_4))
        block_ref.append(np.array(local_block))
        all_timing.append(np.stack([measure(bank, obs[:1],kernel,t,registered,log_unit,d,e["timing_repeats"])
                                    for bank in banks]))
        print(f"02.5 derivatives and timing evaluated at center {i+1}/{len(centers)}", flush=True)

    densities = np.stack(densities)
    gradients = np.stack(gradients)
    stencils = np.stack(stencils)
    timing = np.stack(all_timing)
    lc1_ref, lc1_base, block_ref = map(np.stack, (lc1_ref,lc1_base,block_ref))
    lc1_error = lc1_base[:,:,1,:]-lc1_ref
    tight_error = lc1_base[:,:,1,:]-block_ref
    exact = dict(
        lc1_pair_range=float(np.ptp(lc1_error,axis=1).max()),
        strict_block_max_abs=float(np.abs(tight_error).max()),
        lc3_step=float(np.max(np.abs(stencils[:,1,:,:3,0]-stencils[:,1,:,:3,1]))),
        lc3_analytic=float(np.max(np.abs(stencils[:,1,:,:3,1]-gradients[:,1,:,:3]))),
        fine_step=float(np.max(np.abs(stencils[:,1,:,:,2]-stencils[:,1,:,:,3]))),
        fine_analytic=float(np.max(np.abs(stencils[:,1,:,:,3]-gradients[:,1]))),
    )
    for k, val in exact.items():
        threshold = gates[{
            "lc1_pair_range":"lc1_pair_range_nat", "strict_block_max_abs":"strict_block_nat",
            "lc3_step":"lc3_step_nat_per_u", "lc3_analytic":"lc3_analytic_nat_per_u",
            "fine_step":"fine_step_nat_per_u", "fine_analytic":"fine_analytic_nat_per_u",
        }[k]]
        check(val <= threshold, f"Exact E numerical budget: {k} {val} > {threshold}")

    tensors = {key:np.stack([item[key] for item in tensors]) for key in tensors[0]}
    within_wall = perf_counter()-start
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024)
    check(within_wall <= gates["wall_seconds"] and rss <= gates["max_rss_gib"]*1024**3, "Resource budget")
    thresholds = e["compression_diagnostic_targets"]
    compressed = []
    for j,name in enumerate(METHODS[2:]):
        k = j+2
        relative_t = np.sqrt(tensors["omitted_norm_squared"][:,j] / tensors["norm_ref_squared"])
        paired_error = lc1_base[:,:,k,:]-lc1_base[:,:,1,:]
        score_error = gradients[:,k]-gradients[:,1]
        errors = dict(
            relative_tensor_error_max=float(relative_t.max()),
            relative_tensor_error_median=float(np.median(relative_t)),
            log_density_abs_max=float(np.abs(paired_error).max()),
            pair_range_nat=float(np.ptp(paired_error,axis=1).max()),
            gradient_max_abs=float(np.abs(score_error).max()),
            mean_gradient_bias_by_direction=score_error.mean(axis=(0,1)).tolist(),
            gradient_rmse_by_direction=np.sqrt(np.mean(score_error**2,axis=(0,1))).tolist(),
            all_parameter_fine_stencil_max_abs=float(np.max(
                np.abs(stencils[:,k,:,:,3]-gradients[:,k]))),
            delta_T_min_max=[float(np.min(tensors["compressed_delta_T"][:,j])),
                             float(np.max(tensors["compressed_delta_T"][:,j]))],
        )
        passes = (errors["relative_tensor_error_max"] <= thresholds["relative_frobenius_tensor_error_max"]
                  and errors["pair_range_nat"] <= thresholds["pair_range_nat"] and
                  errors["gradient_max_abs"] <= thresholds["max_abs_score_difference_nat_per_u"])
        compressed.append(dict(method=name, selected_sources=int(masks[j].sum()),
                               errors=errors, all_screening_targets=passes))
    archive = args.out/"panel.npz"
    np.savez_compressed(
        archive, centers=centers, directions=dirs, scaled_y=observations, fixed_scale=scale,
        methods=np.array(METHODS), known_moments=known["known_moments"], moments=moments,
        tensors_check=checks, density=densities, score=gradients, stencil=stencils,
        stencil_valid=stencil_valid, lc1_base=lc1_base, lc1_ref=lc1_ref, block_ref=block_ref,
        timing=timing, anchor_order=rank,
        **tensors
    )
    receipts = dict(
        disposition=dict(step025_complete=True, step026_development=True, formal_step03=False),
        protocol_commit=commit, protocol_sha256=digest(CONFIG), data_sha256=digest(archive),
        code_sha256={name:digest(Path(__file__).with_name(name)) for name in (
            Path(__file__).name, "tdcii_explicit_covariance.py", "tdcii_explicit_density.py",
            "tdcii_explicit_tensor.py")},
        sampling=cfg["sampling"],
        support=dict(sources=len(rank), merged_terms=sum(len(x.vectors) for x in full),
                     unmerged_terms=sum(len(x.vectors) for x in eight),
                     active_center_rows=d["center_rows"], observations=len(centers)*len(observations[0])),
        source_closure=dict(source_sum=source_error, gram=gram_error),
        moment_max_by_column=np.max(moments,axis=(0,1)).tolist(),
        tensor_max_by_column=np.max(checks,axis=0).tolist(),
        exact_delta_min_max=[float(np.min((tensors["H_E"]/(2*d["lambda"]))**.25)),
                             float(np.max((tensors["H_E"]/(2*d["lambda"]))**.25))],
        known_answer=known, numerical=exact, compressed=compressed,
        timing=dict(methods=list(METHODS), calls_per_method=len(timing)*e["timing_repeats"],
                    columns=["fresh_theta_and_fixed_y_score","prepared_theta_fixed_y_score"],
                    slots_p50_p95=np.quantile(timing,[.5,.95],axis=(0,2)).tolist(),
                    source_rebuild_seconds=source_seconds, tensor_cache_seconds=tensor_seconds,
                    wall_seconds=within_wall, peak_rss_bytes=rss, numpy=np.__version__,
                    python=sys.version.split()[0], hardware=subprocess.check_output(
                        ["uname","-m"],text=True).strip())
    )
    write(args.out/"verification.json",receipts)
    print(json.dumps(receipts,indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    start = perf_counter()
    cfg, commit = protocol()
    evaluate_panel(args, cfg, commit, start)


if __name__ == "__main__":
    main()
