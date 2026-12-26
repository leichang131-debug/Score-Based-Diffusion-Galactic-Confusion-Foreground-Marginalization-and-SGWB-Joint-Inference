#!/usr/bin/env python3
"""Audit a frozen physical-block basis while preserving exact sibling near fields."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import cholesky, qr, solve_triangular, svd

from sgwb_diffusion.likelihoods.tdcii_fixed_prewhitening import FixedWindowPrewhitening
from sgwb_diffusion.likelihoods.tdcii_frequency_tree import FrequencyGaussianTree, NonPositiveCoupling


PROTOCOL = Path("configs/research/route-b/v193-step0605/protocol.json")
LC54 = Path("results/research/route-b/p66-tdcii-lc54/known-answer.npz")
LC54_CURVATURE = LC54.with_name("curvature.npz")
COVARIANCE_CACHE = Path("/private/tmp/step0604/physical")


def sha(path):
    with Path(path).open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def expect(value, text):
    if not value:
        raise ValueError(text)


def relative(x, y):
    scale = np.linalg.norm(y)
    return float(np.linalg.norm(x-y) / scale) if scale > 0 else float(np.any(x != 0))


def topology(start, end, width):
    """Yield preordered balanced frequency splits."""
    if end-start > width:
        mid = (start+end)//2
        yield start, mid, end
        yield from topology(start, mid, width)
        yield from topology(mid, end, width)


def equilibrate_day_order(cov, window, permutation):
    """Apply the frozen W and follow it with invertible diagonal scaling."""
    transformed = window.covariance(cov)
    freq = transformed[np.ix_(permutation,permutation)]
    scales = np.sqrt(np.diag(freq))
    expect(np.all(np.isfinite(scales)) and np.min(scales) > 0, "Invalid coordinate scales")
    out = (freq/scales[:,None])/scales[None,:]
    del transformed, freq
    out = (out+out.T)/2
    return scales, out


def fit_frozen_axes(matrix, bins, width, features, near_width, max_rank):
    """Fit only the far subblock of each sibling split at the development anchor."""
    axes, design = {}, []
    edge = near_width*features
    for lo, mid, hi in topology(0,bins,width):
        far = matrix[lo*features:mid*features-edge, mid*features+edge:hi*features]
        expect(min(far.shape) > 0, f"No far field at {(lo,mid,hi)}")
        u, s, vt = svd(far,full_matrices=False,check_finite=False)
        rank = min(max_rank,len(s))
        left = np.ascontiguousarray(u[:,:rank])
        right = np.ascontiguousarray(vt[:rank].T)
        left.setflags(write=False)
        right.setflags(write=False)
        axes[lo,mid,hi] = left,right
        design.append(dict(
            positions=[lo,mid,hi],far_shape=list(far.shape),frozen_rank=rank,
            anchor_discarded_relative_frobenius=float(np.linalg.norm(s[rank:])/np.linalg.norm(s)),
        ))
    return axes,design


class FrozenPhysicalCross:
    """Retain both near strips exactly and project the remaining off-diagonal.

    The frozen basis lives in the (window-prewhitened, diagonally equilibrated)
    covariance chart. Candidate-specific children apply their whitening to thin
    factors after the projection. Only SVD of the resulting compact core is
    needed. The optional audit explicitly computes discarded block residuals.
    """

    def __init__(self, axes, edge_width, audit=False):
        self.axes = axes
        self.edge_width = edge_width
        self.audit = audit
        self.summary = []

    def __call__(self, cross, positions, left, right):
        begin = perf_counter()
        u,v = self.axes[positions]
        e = self.edge_width
        m,n = cross.shape
        rank = u.shape[1]
        far = cross[:-e,e:]
        near_l = cross[-e:,:]
        near_r = cross[:-e,:e]
        core = u.T @ (far @ v)
        # The first 2e columns contain the two exact near strips. Counting the
        # shared corner in the first strip only avoids double counting.
        k = rank+2*e
        factors_l = np.zeros((m,k))
        factors_r = np.zeros((n,k))
        idx = np.arange(e)
        factors_l[m-e+idx,idx] = 1.
        factors_r[:,:e] = near_l.T
        factors_l[:-e,e:2*e] = near_r
        factors_r[idx,e+idx] = 1.
        factors_l[:-e,2*e:] = u
        factors_r[e:,2*e:] = v
        input_s = perf_counter()-begin
        left_q,left_r = qr(left.white(factors_l),mode="economic",check_finite=False)
        right_q,right_r = qr(right.white(factors_r),mode="economic",check_finite=False)
        reduced = left_r[:,:2*e] @ right_r[:,:2*e].T
        reduced += (left_r[:,2*e:]@core)@right_r[:,2*e:].T
        uu,s,vv = svd(reduced,full_matrices=False,check_finite=False)
        left_v,right_v = left_q@uu,right_q@vv.T
        elapsed = perf_counter()-begin
        note = dict(
            positions=list(positions),far_rank=rank,exact_near_bins_each_side=e//(m//(positions[1]-positions[0])),
            distinct_exact_near_entries=near_l.size+near_r.size,
            full_cross_entries=cross.size,near_and_small_core_entries=near_l.size+near_r.size+core.size,
            compact_svd_shape=list(reduced.shape),dense_svd_shape=list(cross.shape),
            candidate_input_seconds=input_s,compact_build_seconds=elapsed,
        )
        if self.audit:
            raw_approx = (factors_l[:,:2*e]@factors_r[:,:2*e].T
                          + (factors_l[:,2*e:]@core)@factors_r[:,2*e:].T)
            near_scale = np.linalg.norm(near_l)+np.linalg.norm(near_r)
            near_residual = (np.linalg.norm(raw_approx[-e:,:]-near_l)
                             + np.linalg.norm(raw_approx[:-e,:e]-near_r))
            note.update(
                exact_near_block_relative_residual=float(near_residual/near_scale) if near_scale else 0.,
                raw_off_basis_relative_frobenius=relative(raw_approx[:-e,e:],far),
                raw_far_exact_nonzero_fraction=float(np.count_nonzero(far)/far.size),
                raw_cross_exact_nonzero_fraction=float(np.count_nonzero(cross)/cross.size),
            )
        self.summary.append(note)
        return left_v,s,right_v


def delta_metrics(result, historic, solver_cfg):
    """Compute separate empirical and certified finite-domain envelopes."""
    a,b = np.triu_indices(len(result["dense"]),1)
    near = np.unique(np.r_[0,historic["near"].ravel()])
    adjacent = np.isin(a,near) & np.isin(b,near)
    have_node = np.isfinite(result["candidate"]).all(axis=1)
    pair_measured = have_node[a] & have_node[b]
    errors = result["candidate"]-result["dense"]
    pair_error = np.abs(errors[a]-errors[b])
    ref_gap = result["stable_reference"]-result["lu_reference"]
    historic_gap = result["stable_reference"]-result["historical_reference"]
    ref_uncert = np.abs(ref_gap[a]-ref_gap[b])+np.abs(historic_gap[a]-historic_gap[b])
    target_gap = result["dense"]-result["stable_reference"]
    arithmetic_gap = np.abs(target_gap[a]-target_gap[b])
    empirical = pair_error + ref_uncert + arithmetic_gap
    local_bound = result["global_density_bound"]
    certified = local_bound[a]+local_bound[b]+ref_uncert+arithmetic_gap
    ref_bound = ref_uncert+arithmetic_gap

    def summary(matrix):
        usable = np.isfinite(matrix).all(axis=1) & pair_measured
        near_usable,far_usable = usable & adjacent,usable & ~adjacent
        def maximum(z):
            return float(np.max(z)) if z.size else None
        return dict(
            comparisons=int(matrix[usable].size),near_max_nat=maximum(matrix[near_usable]),
            far_max_nat=maximum(matrix[far_usable]),
            rmse_nat=float(np.sqrt(np.mean(matrix[usable]**2))) if np.any(usable) else None,
        )

    steps = np.asarray(solver_cfg["full_matrix"]["steps"])[None,:,None]
    m,p = historic["near"][:,:,0],historic["near"][:,:,1]
    stable_center = result["stable_reference"]
    exact_curvature = ((stable_center[p]-stable_center[0])+(stable_center[m]-stable_center[0]))/(steps**2)
    denominator = np.maximum(1.,np.abs(exact_curvature))
    stable_uncert = np.abs(ref_gap-ref_gap[0])+np.abs(historic_gap-historic_gap[0])
    stable_uncert += np.abs(target_gap-target_gap[0])
    direction_ref = (stable_uncert[p]+stable_uncert[m])/(2.*steps)
    curvature_ref = (stable_uncert[p]+stable_uncert[m])/(steps**2)
    local_full = errors-errors[0]
    local_dir = np.abs(local_full[p]-local_full[m])/(2.*steps)+direction_ref
    local_curv = (np.abs(local_full[p]+local_full[m])/(steps**2)+curvature_ref)/denominator
    certified_dir = (local_bound[p]+local_bound[m])/(2.*steps)+direction_ref
    certified_curv = ((local_bound[p]+local_bound[m]+2.*local_bound[0])/(steps**2)
                      + curvature_ref)/denominator

    def max_available(x):
        return float(np.max(x[np.isfinite(x)])) if np.any(np.isfinite(x)) else None

    score = dict(
        empirical_direction_max_nat_per_u=max_available(local_dir),
        empirical_scaled_curvature_max=max_available(local_curv),
        certified_direction_max_nat_per_u=max_available(certified_dir),
        certified_scaled_curvature_max=max_available(certified_curv),
    )
    out = dict(
        expected_pair_comparisons=int(pair_error.size),
        empirical=summary(empirical),certified=summary(certified),
        reference_uncertainty=summary(ref_bound),**score,
    )
    acceptance = solver_cfg["error_budget"]
    e0_pair = historic["full_matched"]-result["historical_reference"]
    e0 = float(np.sqrt(np.mean((e0_pair[a]-e0_pair[b])**2)))
    cert = out["certified"]
    out["e0_pair_rmse_nat"] = e0
    out["pair_rmse_limit_nat"] = min(acceptance["pair_rmse_nat_cap"],acceptance["pair_relative_to_E0_cap"]*e0)
    out["certificate_meets_registered_metrics"] = bool(
        cert["comparisons"]==int(pair_error.size)
        and cert["near_max_nat"]<=acceptance["near_max_nat"] and cert["far_max_nat"]<=acceptance["far_max_nat"]
        and cert["rmse_nat"]<=out["pair_rmse_limit_nat"]
        and score["certified_direction_max_nat_per_u"] is not None
        and score["certified_scaled_curvature_max"] is not None
        and score["certified_direction_max_nat_per_u"]<=acceptance["direction_max_nat_per_u"]
        and score["certified_scaled_curvature_max"]<=acceptance["scaled_curvature_max"]
    )
    return out,dict(pair_model_abs_error=pair_error,pair_reference_and_arithmetic_budget=ref_bound,
                    pair_certified_budget=certified,relative_score_error=local_dir,
                    scaled_curvature_error=local_curv)


def run(config, physical, output):
    cfg = read(config)
    for path, expected in cfg["pinned_sha256"].items():
        expect(sha(Path(path))==expected, "Changed registered input "+path)
    manifest = read(Path(cfg["physical_cache_manifest"]))
    verify = {x["file"]:x["sha256"] for x in manifest["matrices"]}
    parent = read(Path(cfg["parent_decision"]))
    expect(parent["eligible_for_06_0_5"] and parent["passed"], "No parent stage admission")
    expect(cfg["legacy_sampling"]==parent["legacy_sampling"], "Wrong sampling registry")
    layout = cfg["layout"]
    rows = cfg["fixed_basis_comparator"]["evaluation_nodes"]
    count = cfg["full_matrix"]["historical_G_observations"]
    low,high = layout["full_fft_bin_inclusive"]
    bins = np.arange(low,high+1)
    features = cfg["tree"]["coordinates_per_bin"]
    width = cfg["tree"]["leaf_max_bins"]
    dimension = layout["full_real_dimension"]
    expect(features==6*layout["days"] and dimension==features*len(bins),"Wrong frequency order")
    perm = np.arange(dimension).reshape(layout["days"],len(bins),6).transpose(1,0,2).ravel()
    w = FixedWindowPrewhitening.from_window(layout["fft_samples"], [bins]*layout["days"])
    with np.load(cfg["window_archive"],allow_pickle=False) as wf:
        expect(w.fingerprint==wf["fingerprint"].item(),"Window fingerprint mismatch")
    expect(sha(physical/"anchor.npy")==verify["anchor.npy"],"Anchor differs from its independent registration")
    rank = cfg["fixed_basis_comparator"]["cap_rank"]
    near_width = 2
    expect("two bins" in cfg["tree"]["near_field"],"Unexpected frozen near strips")
    before = perf_counter()
    _,anchor = equilibrate_day_order(np.load(physical/"anchor.npy",mmap_mode="r",allow_pickle=False),w,perm)
    axes,design = fit_frozen_axes(anchor,len(bins),width,features,near_width,rank)
    frozen_seconds = perf_counter()-before
    del anchor
    historic = {}
    with np.load(LC54,allow_pickle=False) as hf:
        for field in ("theta","G_observations","near","full_matched"):
            historic[field] = hf[field]
    expect(historic["G_observations"].shape == (count,dimension),"Changed observation count")
    expect(rows == list(range(len(historic["theta"]))),"Missing historic parameter row")
    y = w.forward(historic["G_observations"])[:,perm].T
    with (np.load(cfg["reference_archive"],allow_pickle=False) as r,
          np.load(LC54_CURVATURE,allow_pickle=False) as q):
        stable = r["full_stable_reference"]
        lu = r["full_centered_lu"]+r["full_center_density"]
        np.testing.assert_array_equal(r["theta"],historic["theta"])
        historical = q["full_stable_reference"]
    result = dict(
        nodes=rows,theta=historic["theta"],sequential_G=np.arange(count),permutation=perm,
        inverse_permutation=np.argsort(perm),stable_reference=stable,lu_reference=lu,
        historical_reference=historical,
        dense=np.empty((len(rows),count)),candidate=np.full((len(rows),count),np.nan),
        global_density_bound=np.full((len(rows),count),np.nan),
        global_eta=np.full((len(rows),),np.nan),
        dense_quad=np.empty((len(rows),count)),candidate_quad=np.full((len(rows),count),np.nan),
        dense_logdet=np.empty(len(rows)),candidate_logdet=np.full(len(rows),np.nan),
    )
    release_nodes = []
    jac = (dimension//3)*np.log(6.)+w.logabsdet
    constant = -.5*dimension*np.log(2*np.pi) + jac
    for row in rows:
        started = perf_counter()
        key = f"cov-{row}.npy"
        expect(sha(physical/key)==verify[key],"Candidate covariance changed at row "+str(row))
        source = np.load(physical/key,mmap_mode="r",allow_pickle=False)
        s,data = equilibrate_day_order(source,w,perm)
        source_time = perf_counter()-started
        nobs = y/s[:,None]
        scaling_logdet = 2.*np.log(s).sum()
        dense_l = cholesky(data,lower=True,check_finite=False)
        dense_white = solve_triangular(dense_l,nobs,lower=True,check_finite=False)
        result["dense_quad"][row] = np.sum(dense_white**2,axis=0)
        result["dense_logdet"][row] = 2.*np.log(np.diag(dense_l)).sum()+scaling_logdet
        result["dense"][row] = constant -.5*(result["dense_quad"][row]+result["dense_logdet"][row])
        del source,dense_l,dense_white
        # The timed path creates only the compact representation. Separate
        # audit builds the omitted/residual matrices to certify the bound.
        compact_builder = FrozenPhysicalCross(axes,near_width*features)
        audit_builder = FrozenPhysicalCross(axes,near_width*features,True)
        row_report = dict(
            row=int(row),matrix_sha256=verify[key],source_and_congruence_s=source_time,
            count_true_matrix_nonzero=int(np.count_nonzero(data)),density_finite=False,
        )
        try:
            timed = perf_counter()
            compact = FrequencyGaussianTree.factor(
                data,coordinates_per_bin=features,leaf_width=width,cross_builder=compact_builder)
            row_report["compact_factor_s"] = perf_counter()-timed
            timed = perf_counter()
            q = compact.whiten(nobs)
            candidate_q = np.sum(q*q,axis=0)
            solution = compact.solve(nobs)
            result["candidate_quad"][row] = candidate_q
            result["candidate_logdet"][row] = compact.logdet+scaling_logdet
            result["candidate"][row] = constant-.5*(candidate_q+result["candidate_logdet"][row])
            row_report["compact_apply_all_64_s"] = perf_counter()-timed
            row_report["represented_equation_relative"] = relative(compact.matvec(solution),nobs)
            row_report["true_target_equation_relative"] = relative(data@solution,nobs)
            row_report["density_finite"] = bool(np.isfinite(result["candidate"][row]).all())
            timed = perf_counter()
            audit = FrequencyGaussianTree.factor(
                data,coordinates_per_bin=features,leaf_width=width,
                cross_builder=audit_builder,audit_residual=True)
            row_report["residual_audit_s"] = perf_counter()-timed
            eta = audit.relative_covariance_error_bound
            expect(eta is not None and np.isfinite(eta), "Nonfinite global physical projection bound")
            result["global_eta"][row] = eta
            if eta < 1.:
                result["global_density_bound"][row] = .5*(
                    -dimension*np.log1p(-eta)+eta*candidate_q/(1.-eta))
            row_report.update(
                global_relative_covariance_bound=float(eta),
                represented_storage_bytes=int(compact.storage_bytes),
                max_absolute_reference_difference=float(np.abs(result["candidate"][row]-stable[row]).max()),
                compact_vs_audited_density_max_abs_nat=float(np.abs(compact.logpdf(nobs)-audit.logpdf(nobs)).max()),
                max_canonical_corr=max(x["rho_retained"] for x in audit.nodes if x["kind"]=="coupling"),
                nodes=audit_builder.summary, factor_nodes=audit.nodes,
            )
        except (np.linalg.LinAlgError,NonPositiveCoupling) as exc:
            # Preserve the unsupported point without clipping or retrying with
            # a different rank or basis.
            row_report["failure"] = str(exc)
            row_report["nodes"] = compact_builder.summary
        print(f"frozen compact row {row}: {row_report.get('max_absolute_reference_difference')}, "
              f"eta {row_report.get('global_relative_covariance_bound')} "
              f"in {perf_counter()-started:.2f}s",flush=True)
        release_nodes.append(row_report)
        del data,nobs
    metrics,more = delta_metrics(result,historic,cfg)
    for x in release_nodes:
        if not x["density_finite"]:
            continue
        expect(max(z["exact_near_block_relative_residual"] for z in x["nodes"])<=1e-13,
               "Discarded exact near-field entry")
        expect(x["compact_vs_audited_density_max_abs_nat"]<=1e-7,
               "Audit changed the candidate representation")
        expect(x["represented_equation_relative"]<=cfg["error_budget"]["algebra_relative_max"],
               "Compact factor has inconsistent represented solve")
    output.mkdir(parents=True,exist_ok=False)
    candidate_file = output/"projected-screen.npz"
    np.savez_compressed(candidate_file,**result,**more)
    axes_file = output/"projected-bases.npz"
    np.savez_compressed(axes_file,**{f"edge_{'_'.join(map(str,key))}_{side}":value
                                   for key,pair in axes.items() for side,value in zip(("u","v"),pair,strict=True)})
    completed = [x for x in release_nodes if x["density_finite"]]
    report = dict(
        passed=True, stage=cfg["stage"],purpose="Frozen candidate block projection with exact near-field and full finite dense diagnostics",
        projection_certified_for_production=False,protocol_sha256=sha(config),source_sha256=sha(Path(__file__)),
        reference_archive_sha256=sha(Path(cfg["reference_archive"])),axis_archive_sha256=sha(axes_file),
        candidate_archive_sha256=sha(candidate_file),anchor_sha256=verify["anchor.npy"],
        fixed_window_sha256=w.fingerprint,frozen_axis_fit_nodes=["registered development anchor"],
        reference_uses_full_dense_matrix=True,production_componentwise_block_access_tested=False,
        exact_near_field_bins_each_side=near_width,frozen_far_rank=rank,
        coordinates_per_bin=features,leaf_max_bins=width,dimension=dimension,
        freeze_seconds=frozen_seconds,basis=design,
        anchor_axes_bytes=sum(u.nbytes+v.nbytes for u,v in axes.values()),
        candidates=release_nodes,comparison_denominator_full=int(len(rows)*(len(rows)-1)/2*count),
        completed_candidate_factorizations=len(completed),registered_candidate_factorizations=len(rows),
        density_budget=metrics,legacy_sampling=cfg["legacy_sampling"],
        fitted_using_lc54=False,independent_physical_confirmation_opened=False,
        reference_and_residual_timing_separated=True,
        optimizer_scope="CPU comparison. Dense archived covariance upstream. Candidate tree uses only the candidate leaf blocks, two exact near strips per split and projected far core.",
    )
    if completed:
        row_profile = completed[0]
        for name in ("compact_factor_s","source_and_congruence_s","residual_audit_s"):
            report["median_"+name] = float(np.median([x[name] for x in completed]))
        report["exact_dense_matrix_entry_fill"] = row_profile["count_true_matrix_nonzero"]/dimension**2
        report["topology_max_dense_svd_rows"] = max(x["dense_svd_shape"][0] for x in row_profile["nodes"])
        report["topology_max_compact_svd_rows"] = max(x["compact_svd_shape"][0] for x in row_profile["nodes"])
        report["cross_block_input_entries_ratio"] = (
            sum(x["near_and_small_core_entries"] for x in row_profile["nodes"])
            /sum(x["full_cross_entries"] for x in row_profile["nodes"]))
    (output/"projected-screen.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("PASS complete frozen projection diagnostic with recorded failures and original standard",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=PROTOCOL)
    parser.add_argument("--physical",type=Path,default=COVARIANCE_CACHE)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    run(args.protocol,args.physical,args.out)
