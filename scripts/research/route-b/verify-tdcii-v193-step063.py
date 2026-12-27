#!/usr/bin/env python3
"""Independently verify the v1.9.3 06.3 capacity and sound-information panel."""

import argparse
import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np


CONFIG = Path("configs/research/route-b/v193-step063/protocol.json")
PARENT_PROTOCOL = Path("configs/research/route-b/v193-step062/protocol.json")
PARENT_REPORT = Path("results/research/route-b/v193-step062/independent-verification.json")
RELEASE = Path("results/research/route-b/v193-step063")
PAUSES = {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True}
HISTORY_B = Path("configs/research/route-b/tdcii-v191-step028-redo.json")
HISTORY_E = Path("configs/research/route-b/tdcii-v191-step025.json")


def require(ok, why):
    if not np.all(ok):
        raise ValueError(why)


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_manifest(root):
    manifest = root/"SHA256SUMS"
    expected = {p.relative_to(root).as_posix() for p in root.rglob("*")
                if p.is_file() and p != manifest}
    seen = set()
    for line in manifest.read_text().splitlines():
        signature, relative_path = line.split("  ", 1)
        target = root/relative_path
        require(relative_path in expected and relative_path not in seen
                and target.resolve().is_relative_to(root.resolve()),
                f"Unexpected artifact in SHA256SUMS: {relative_path}")
        require(digest(target) == signature, f"Reported archive changed: {relative_path}")
        seen.add(relative_path)
    require(seen == expected, "Incomplete 06.3 release manifest")


def array(source, key, shape=None):
    value = source[key]
    require(isinstance(value, np.ndarray) and value.dtype.kind in "fiu" and np.isfinite(value).all(),
            f"Invalid observed numeric array {key}")
    require(shape is None or value.shape == shape, f"{key} has an unregistered shape")
    return value


def magnitude(x):
    return float(np.max(np.abs(x)))


def relative(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return float(np.linalg.norm((x-y).ravel())/
                 max(np.linalg.norm(x.ravel()), np.linalg.norm(y.ravel()), np.finfo(np.float64).tiny))


def configured_windows(cfg):
    return {w["id"]: np.asarray(w["fft_bins"], dtype=np.int64)
            for level in cfg["ladders"] for w in level["windows"]}


def inherited_window_gate(cfg):
    old = read(PARENT_PROTOCOL)
    accepted = read(PARENT_REPORT)
    windows = configured_windows(cfg)
    previous = configured_windows(old)
    require(set(windows) == set(previous) == set(accepted["windows"]) and len(windows) == 14,
            "06.3 FFT inventory differs from 06.2")
    for key, bins in windows.items():
        np.testing.assert_array_equal(previous[key], bins, err_msg=f"Changed 06.2 selector: {key}")
        require(accepted["windows"][key]["dense_engineering_reference_passed"],
                f"No accepted exact dense D entry point for {key}")
    require(accepted["passed"] and not accepted["full_band_production_admitted"]
            and not accepted["full_band_radius128_standalone_admitted"], "Invalid 06.2 engineering authority")
    require(old["foreground"] == cfg["foreground"], "Physical source or phase contract changed")
    require(old["layout"] == cfg["layout"], "Physical observation chart changed")
    return windows


def expected_centers(cfg):
    previous = read(PARENT_PROTOCOL)
    centers = cfg["centers"]
    ids = [entry["id"] for entry in centers]
    theta = np.asarray([entry["theta"] for entry in centers], dtype=np.float64)
    require(len(ids) == len(set(ids)) == 6 and theta.shape == (6,10) and np.isfinite(theta).all()
            and np.unique(theta, axis=0).shape[0] == len(ids), "Incomplete or overlapping 06.3 centers")
    rows = np.asarray(previous["panel"]["theta"] +
                      [item["theta"] for item in previous["panel"]["additional_diagnostics"]])
    np.testing.assert_array_equal(theta[0], rows[26], err_msg="Historical anchor was changed")
    seed = cfg["center_design"]["primary_root"]
    for index, (entry, point) in enumerate(zip(centers[1:], theta[1:], strict=True)):
        b = np.asarray(entry["bounds"], dtype=np.float64)
        require(b.shape == (10,2) and np.all(point >= b[:,0]) and np.all(point <= b[:,1])
                and not np.any(np.all(rows == point, axis=1)), f"{entry['id']} repeats data or leaves its stratum")
        key = [seed,1,index]
        require(entry["seed_key"] == key and entry["role"] == "new_development", "Unexpected center stream")
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(key)))
        exact = b[:,0]+(b[:,1]-b[:,0])*rng.random(10)
        np.testing.assert_array_equal(point,exact,err_msg=f"Moved frozen independent center {entry['id']}")
    return ids, theta


def capacity(h, jensen, trace, total_sources, active_sources, lam, delta, numerical_rtol):
    """Reciprocally certify a single-axis exclusion and strict group lower rank."""
    cap = 2*lam*delta**4
    require(min(h, jensen, trace) >= 0 and 1 <= active_sources <= total_sources,
            "Invalid physical fourth moment or source count")
    lower = trace**2/total_sources
    lower_active = trace**2/active_sources
    scale = max(h, jensen, lower_active, cap)
    require(lower <= lower_active+numerical_rtol*scale and lower_active <= jensen+numerical_rtol*scale
            and jensen <= h+numerical_rtol*scale, "Inconsistent source-power inequalities")
    margin = numerical_rtol*scale
    return {
        "H_P": float(h), "sum_source_white_energy_squared": float(jensen),
        "white_foreground_power_trace": float(trace), "coherent_active_source_count": int(active_sources),
        "H_Cauchy_lower_full_roster": float(lower), "H_Cauchy_lower_active": float(lower_active),
        "single_active_axis_H_upper_B": float(cap), "single_active_axis_H_upper_E": float(cap),
        "physical_H_over_cap": float(h/cap), "physical_E_delta_required": float((h/(2*lam))**.25),
        "retire_single_axis_full_match_from_exact_H": bool(h > cap+margin),
        "retire_single_axis_full_match_from_lower_bound": bool(lower > cap+margin),
        "necessary_simultaneously_active_axes_from_measured_H": max(1,int(np.floor(max(0.,h-margin)/cap))+1),
        "necessary_simultaneously_active_axes_after_Cauchy_bound": max(1,int(np.floor(max(0.,lower-margin)/cap))+1),
    }


def stable_log_function(delta):
    """Evaluate x−log(1+x) accurately for small x."""
    x = np.asarray(delta, dtype=np.float64)
    require((x > -1).all(), "Non-positive generalized eigenvalue")
    calc = x-np.log1p(x)
    near = np.abs(x)<1e-3
    y = x[near]
    calc[near] = y*y*(.5+y*(-1/3+y*(1/4+y*(-1/5+y*(1/6+y*(-1/7+y/8))))))
    return calc


def conditioned_extrema(values, label):
    require(values.shape == (2,) and values[1] >= values[0] > 0, f"{label} is not positive definite")
    return {"min": float(values[0]), "max": float(values[1]), "condition_2": float(values[1]/values[0])}


def audit_information(bundle, prefix, dimension, cuts, acceptance):
    raw = conditioned_extrema(array(bundle,prefix+"raw_eigen_extrema",(2,)), "Raw D")
    scaled = conditioned_extrema(array(bundle,prefix+"scaled_eigen_extrema",(2,)), "Scaled D")
    known = {"conditioning": {"raw":raw, "diagonal_equilibrated":scaled}}
    independent = array(bundle,prefix+"kl_independent",(2,))
    for i,label in enumerate(("remove","shift")):
        delta = array(bundle,prefix+"kl_eig_"+label,(dimension,))
        kl = float(.5*np.sum(stable_log_function(delta)))
        sd = float(np.sqrt(.5*np.dot(delta,delta)))
        known[label] = {"KL_nat":kl, "one_realization_log_ratio_SD_nat":sd,
                        "independent_KL_nat":float(independent[i]),
                        "KL_closure_nat":float(abs(independent[i]-kl))}
    qr = array(bundle,prefix+"qr_r",(12,12))
    gram = array(bundle,prefix+"gram",(12,12))
    require(relative(qr.T@qr,gram) <= acceptance["moment_and_tensor_relative_max"],
            f"{prefix} covariance score Gram and QR disagree")
    left, singular, _ = np.linalg.svd(qr[:,:8], full_matrices=True)
    np.testing.assert_allclose(array(bundle,prefix+"nuisance_singular",(8,)),singular,rtol=1e-8,atol=1e-10)
    provided = array(bundle,prefix+"efficient_gram",(len(cuts),4,4))
    projected, residual_diff = [], []
    for i,cutoff in enumerate(cuts):
        rank = int(np.sum(singular>cutoff*singular[0]))
        coordinates = left[:,rank:].T@qr[:,8:]
        fisher = coordinates.T@coordinates
        orthogonality = magnitude((left[:,:rank].T @ left[:,rank:]) @ coordinates) if 0 < rank < 12 else 0.
        ref_scale = max(magnitude(gram[8:,8:]),np.finfo(float).tiny)
        residual_diff.append(magnitude(fisher-provided[i])/ref_scale)
        eigen_fixed = np.linalg.eigvalsh(gram[8:10,8:10])
        eigen_adjusted = np.linalg.eigvalsh(fisher[:2,:2])
        efficient_sd = np.sqrt(np.maximum(0,np.diag(fisher[2:,2:])))
        require(np.all(np.diag(fisher)<=np.diag(gram[8:,8:])+1e-10*ref_scale)
                and orthogonality<=1e-10*max(1.,np.linalg.norm(qr)), "Invalid nuisance projection")
        projected.append({
            "sv_cutoff":float(cutoff), "nuisance_rank":rank,
            "Fisher_sound_fixed_eigenvalues":eigen_fixed.tolist(),
            "Fisher_sound_efficient_eigenvalues":eigen_adjusted.tolist(),
            "efficient_Fisher_sound_matrix":fisher[:2,:2].tolist(),
            "finite_covariance_contrast_tangent_projected_sd":efficient_sd.tolist(),
            "finite_covariance_contrast_tangent_projected_half_norm":
                (.5*efficient_sd**2).tolist(),
        })
    # Archived right singular vectors are determined only up to vector
    # signs and rotations in repeated singular subspaces.
    vr = array(bundle,prefix+"nuisance_right",(8,8))
    gram_nuisance = gram[:8,:8]
    require(relative(vr@vr.T,np.eye(8)) <= acceptance["moment_and_tensor_relative_max"]
            and relative((vr.T*singular**2)@vr,gram_nuisance)
            <= acceptance["moment_and_tensor_relative_max"], f"{prefix} nuisance SVD does not close")
    tolerance = acceptance["fisher_normalized_psd_absolute_tolerance"]
    require(max(residual_diff) <= tolerance
            and magnitude(array(bundle,prefix+"nuisance_projection_residual",(len(cuts),))) <= tolerance,
            f"{prefix} nuisance residual disagrees")
    for current in projected:
        high = max(1.,magnitude(current["Fisher_sound_fixed_eigenvalues"]))
        require(min(current["Fisher_sound_efficient_eigenvalues"]) >= -high*tolerance,
                f"{prefix} non-positive efficient score covariance")
    known["nuisance"] = projected
    known["nuisance_efficient_gram_replay_max_scaled"] = max(residual_diff)
    known["nuisance_singular_values"] = singular.tolist()
    return known


def packed_selector(bins, layout):
    first, last = layout["full_fft_bin_inclusive"]
    return np.arange((last-first+1)*12).reshape(2,-1,6)[:,bins-first].ravel()


def tensor_rows(data, name, bins, cfg, center_count, random_probes):
    prefix = name+"__"
    dimension = len(bins)*12
    count = (center_count,)
    tol = cfg["acceptance"]["moment_and_tensor_relative_max"]
    trace_phase = array(data,prefix+"H_phase",count)
    trace_analytic = array(data,prefix+"H_analytic",count)
    trace_solve = array(data,prefix+"trace_solve",count)
    trace_sources = array(data,prefix+"trace_sources",count)
    sources = array(data,prefix+"source_count")
    if sources.ndim == 0:
        sources = np.repeat(sources,center_count)
    require(sources.shape == count and np.all(sources == np.rint(sources)), "Invalid active-source denominator")
    jensen = array(data,prefix+"jensen",count)
    probe_count = cfg["tensor"]["projection_count"]
    subdim = cfg["tensor"]["explicit_subspace_dimension"]
    rows = array(data,prefix+"projection_directions",(probe_count,dimension))
    expected = random_probes[packed_selector(bins,cfg["layout"]),:].T.copy()
    expected /= np.linalg.norm(expected,axis=1)[:,None]
    require(relative(rows,expected) <= tol, f"{name} registered independent projections changed")
    subspace = array(data,prefix+"subspace_directions",(subdim,dimension))
    basis, tri = np.linalg.qr(expected[:subdim].T)
    basis = (basis*np.where(np.diag(tri)>=0,1.,-1.)).T
    require(relative(subspace,basis) <= tol and relative(subspace@subspace.T,np.eye(subdim)) <= tol,
            f"{name} independent subspace changed")
    diag = array(data,prefix+"projection_closed",(center_count,probe_count))
    diag_other = array(data,prefix+"projection_phase",diag.shape)
    sub_tensor = array(data,prefix+"subspace_tensor_closed",(center_count,)+(subdim,)*4)
    sub_other = array(data,prefix+"subspace_tensor_phase",sub_tensor.shape)
    simple = array(data,prefix+"coord_iijj_closed",(center_count,60,60)) if dimension == 60 else None
    simple_cmp = array(data,prefix+"coord_iijj_phase",simple.shape) if simple is not None else None
    in_subspace = np.einsum("cijij->c",sub_tensor)
    subdiag = np.einsum("ciiii->ci",sub_tensor)
    atoms = array(data,prefix+"top_atom_rows")
    require(atoms.ndim == 2 and atoms.shape[0] == center_count, "Wrong top phase atom counts")
    atom_count = atoms.shape[1]
    phase_indices = np.triu_indices(atom_count)
    require(atom_count >= 1, "Missing tensor norm witness")
    phases = array(data,prefix+"top_atom_phases",atoms.shape)
    masses = array(data,prefix+"top_atom_trace_mass",atoms.shape)
    sparse_mass = array(data,prefix+"top_atom_raw_precision_mass",atoms.shape)
    gram_diagonal = array(data,prefix+"top_atom_gram_diag",atoms.shape)
    gram_fourth = array(data,prefix+"top_atom_gram_fourth_sums",atoms.shape)
    anchor_gram_key = prefix+"top_atom_anchor_gram_packed_upper"
    require((anchor_gram_key in data) == (name in {"five-scattered","f395-0"}),
            "Historical full Gram coverage differs from the archive claims")
    if anchor_gram_key in data:
        anchor_gram = np.empty((atom_count,atom_count))
        anchor_gram[phase_indices] = array(data,anchor_gram_key,(len(phase_indices[0]),))
        anchor_gram[phase_indices[::-1]] = anchor_gram[phase_indices]
        require(relative(anchor_gram.diagonal(),gram_diagonal[0])<=tol
                and relative(np.sum(anchor_gram**4,axis=0),gram_fourth[0])<=tol,
                "Historical dense top-atom Gram failed independent replay")
    bound = array(data,prefix+"frobenius_bounds",(center_count,2))
    self_sq = array(data,prefix+"frobenius_self_squared",count)
    physical = []
    for index in range(center_count):
        h, t = trace_analytic[index], sub_tensor[index]
        tensor_norm = float(np.linalg.norm(t))
        subtrace = float(in_subspace[index])
        comparison = {
            "H_from_two_phase_forms": relative(h,trace_phase[index]),
            "source_white_energy_vs_dense_trace": relative(trace_solve[index],trace_sources[index]),
            "independent_projected_cumulants": relative(diag[index],diag_other[index]),
            "complete_eight_dimensional_tensor": relative(t,sub_other[index]),
            "complete_eight_tensor_symmetric": max(relative(t,t.swapaxes(a,a+1)) for a in range(3)),
        }
        if simple is not None:
            comparison.update(
                all_60d_diagonal_and_mixed=relative(simple[index],simple_cmp[index]),
                full_60d_double_trace=relative(-simple[index].sum(),h),
                all_60d_mixed_symmetric=relative(simple[index],simple[index].T),
            )
            require(simple[index].max() <= h*tol, f"{name} unexpectedly positive mixed cumulant")
        require(max(comparison.values()) <= tol, f"{name} tensor or variance closure exceeds budget: {comparison}")
        symmetry_margin = tol*max(h,np.finfo(float).tiny)
        require(diag[index].max()<=symmetry_margin and subdiag[index].max()<=symmetry_margin
                and subtrace<=symmetry_margin and -subtrace<=h+symmetry_margin,
                f"{name} physical cumulant sign or restriction is impossible")
        require(np.issubdtype(atoms.dtype,np.integer) and np.issubdtype(phases.dtype,np.integer)
                and np.all((atoms[index]>=0) & (atoms[index]<cfg["foreground"]["source_ids_count"]))
                and np.all((phases[index]>=0)&(phases[index]<4))
                and len(np.unique(4*atoms[index]+phases[index]))==atom_count,
                f"{name} repeated or unsupported source/phase atom")
        top = masses[index]
        raw_top = sparse_mass[index]
        direct_gap = relative(raw_top,top)
        require(np.min(top)>0 and np.min(raw_top)>0 and np.all(np.diff(raw_top)<=tol*h)
                and np.sum(top)<=h+symmetry_margin
                and np.min(gram_diagonal[index])>=0 and np.min(gram_fourth[index])>=0
                and relative(gram_diagonal[index]**2/4,top)<=tol
                and direct_gap<=cfg["acceptance"]["physical_H_absolute_or_relative_scale_max"],
                f"{name} tensor norm atom mass and Gram disagree")
        # Gram fourth-power sums count both orientations of the complete atom pairs.
        subset_frob = float(np.sqrt(np.sum(gram_fourth[index]))/4)
        remainder = max(0.,h-float(top.sum()))
        lower = max(tensor_norm, h/np.sqrt(dimension*(dimension+2)/3.), subset_frob, np.sqrt(self_sq[index]))
        upper = min(h,subset_frob+remainder)
        require(self_sq[index]>=float(np.dot(top,top))-tol*h*h
                and lower <= upper+symmetry_margin and relative((lower,upper),bound[index])<=tol,
                f"{name} Frobenius implications contradict the exact implicit tensor")
        cap = cfg["capacity"]
        reported = capacity(h,jensen[index],trace_solve[index], cfg["foreground"]["source_ids_count"],
                            int(sources[index]),cap["lambda"],cap["delta_cap"],
                            cfg["acceptance"]["physical_H_absolute_or_relative_scale_max"])
        physical.append({
            "white_foreground_fraction":float(trace_solve[index]/dimension),
            "full_tensor_Frobenius_lower":float(lower), "full_tensor_Frobenius_upper":float(upper),
            "retained_tensor_atom_count":atom_count,
            "retained_tensor_atom_mass_fraction":float(top.sum()/h),
            "retained_tensor_atom_exact_Frobenius":subset_frob,
            "ranked_sparse_vs_direct_atom_mass_relative":direct_gap,
            "computed_eight_dimensional_tensor_Frobenius":float(tensor_norm),
            "computed_eight_dimensional_tensor_H":float(-subtrace),
            "projection_K4_range":[float(diag[index].min()),float(diag[index].max())],
            "all_60d_diagonal_and_mixed_replayed":simple is not None,
            "closure_relative":comparison,
            **reported,
        })
    return physical


def bind_archive(cfg, protocol, receipt, root):
    for path,signature in cfg["pinned_repository_sha256"].items():
        require(digest(Path(path)) == signature,f"Pinned source or evidence changed: {path}")
    require(Path(cfg["parent_report"]) == PARENT_REPORT, "Unexpected accepted D parent")
    require(receipt["passed"] and receipt["protocol_sha256"] == digest(protocol)
            and receipt["parent_report_sha256"] == digest(PARENT_REPORT),
            "Missing 06.3 or 06.2 acceptance provenance")
    require(receipt["legacy_sampling"] == cfg["legacy_sampling"] == PAUSES
            and not receipt["held_out_physical_confirmation_opened"]
            and not cfg["held_out_physical_confirmation_opened"] and not cfg["production_admitted"],
            "Unexpected stage scope")
    assert_path = np.asarray([point["theta"] for point in cfg["centers"]],dtype="<f8")
    require(sha256(np.ascontiguousarray(assert_path)).hexdigest() == receipt["centers_sha256"],
            "Frozen centers changed")
    source = read(root/"source-bank.json")
    foreground = cfg["foreground"]
    require(source["protocol_sha256"] == digest(protocol) and source["passed"]
            and source["source_count"] == receipt["source_count"] == foreground["source_ids_count"]
            and source["source_ids_sha256"] == receipt["source_ids_sha256"] == foreground["source_ids_sha256"]
            and source["phase_epoch_tcb_s"] == foreground["phase_epoch_tcb_s"]
            and source["matrix_dimension"] == cfg["layout"]["full_real_dimension"],
            "Sparse physical source bank is outside approved scope")
    require(sum(row["count"] for row in source["coefficient_files"]) == source["source_count"]
            and len({row["file"] for row in source["coefficient_files"]}) == len(source["coefficient_files"])
            and max(source["moment_witness"].values()) <= cfg["acceptance"]["covariance_relative_max"],
            "Source moment/projection bank did not pass")
    b_config, e_config = read(HISTORY_B)["design"], read(HISTORY_E)["design"]
    cap = cfg["capacity"]
    require(cap["lambda"] == b_config["lambda_value"] == e_config["lambda"]
            and cap["delta_cap"] == b_config["delta_cap"] == e_config["delta_max"]
            and cap["B_single_axis_cap"] == cap["E_single_axis_cap"] == 2*cap["lambda"]*cap["delta_cap"]**4,
            "B/E cap changed from saved likelihood definitions")
    history = cfg["center_design"]["archived_comparison_paths"]
    widths = np.ptp(np.asarray(cfg["sound"]["prior_bounds"]),axis=1)
    distances = receipt["historical_center_comparisons"]
    require(set(history)==set(distances), "Missing archived center separation checks")
    floor = cfg["center_design"]["archived_center_min_prior_scaled_max_distance"]
    for path in history:
        with np.load(path,allow_pickle=False) as data:
            other = data["theta"].reshape(-1,10)
        dist = np.abs((assert_path[1:,None]-other[None])/widths).max(axis=-1).min(axis=-1)
        require(len(other)==distances[path]["count"] and np.all(dist>floor)
                and relative(dist,distances[path]["minimum_prior_scaled_chebyshev"])<=1e-14,
                f"An archived historical center overlaps or is unaccounted: {path}")
    return source


def historical_information_map(cfg):
    path = next(Path(path) for path in cfg["pinned_repository_sha256"] if path.endswith("v1.9.2-audit/bands.csv"))
    with path.open(newline="") as stream:
        raw = list(csv.DictReader(stream))
    return {(int(row["bins_per_day"]),int(row["first_index_0based"])):row for row in raw}


def information_fields(bundle, meta, center, point, name, bins, cfg):
    dim = 12*len(bins)
    require(meta["dimension"] == dim and meta["fft_bins"] == bins.tolist(),
            f"{center}/{name} invalid signal selector")
    prefix = f"{center}__{name}__"
    acc = cfg["acceptance"]
    cuts = cfg["sound"]["fisher_relative_svd_cutoffs"]
    results = audit_information(bundle,prefix,dim,cuts,acc)
    for alternate,label in (("remove_sw","remove"),("shift_peak","shift")):
        message = f"{center}/{name} {alternate} KL or variance replay differs"
        original, independent = meta["sound_KL"][alternate], results[label]
        require(max(independent["KL_closure_nat"],
                    abs(independent["KL_nat"]-original["kl_nat"]),
                    abs(independent["KL_nat"]-original["kl_raw_logdet_nat"]))
                <= acc["sound_KL_oracle_abs_nat_max"], message)
        require(relative(independent["one_realization_log_ratio_SD_nat"],original["log_ratio_sd_nat"])
                <= acc["moment_and_tensor_relative_max"], message)
        candidate = meta["feasible_endpoint_upper_bounds"][alternate]
        physical_prior = np.asarray(cfg["sound"]["prior_bounds"])
        selected = np.array([0,1,2,6])
        widths = np.ptp(physical_prior,axis=1)[selected]
        proposed = np.asarray(candidate["nuisance_parameters"])
        basis = np.asarray(candidate["score_coefficient"])
        require(np.array_equal(selected,candidate["nuisance_indices"])
                and proposed.shape == basis.shape == (4,)
                and np.all(proposed>=physical_prior[selected,0]-1e-12)
                and np.all(proposed<=physical_prior[selected,1]+1e-12),
                f"{center}/{name} optimized bound is outside the declared prior")
        p0 = point[selected]
        alpha = np.r_[(proposed[:2]**2-p0[:2]**2)/(2.*p0[:2]*widths[:2]),
                      np.expm1(np.log(10)*(proposed[2:]-p0[2:]))/(np.log(10)*widths[2:])]
        np.testing.assert_allclose(alpha,basis,atol=1e-12,rtol=1e-10,err_msg=f"{center}/{name} nonlinear nuisance map")
        eig = array(bundle,prefix+"feasible_relative_eig_"+label,(dim,))
        require(eig.min()>-1.,f"{center}/{name} feasible candidate covariance lost support")
        calc = float(.5*np.sum(stable_log_function(-eig/(1+eig))))
        best = min(independent["KL_nat"],calc)
        require(max(abs(calc-candidate["candidate_kl_nat"]),
                    abs(best-candidate["best_feasible_kl_upper_bound_nat"]))
                <= acc["sound_KL_oracle_abs_nat_max"],f"{center}/{name} feasible finite KL replay failed")
        feature = array(bundle,prefix+"qr_r",(12,12))
        target = feature[:,10 if label == "remove" else 11]
        quadratic = float(.5*np.sum((feature[:,selected]@basis-target)**2))
        require(relative(quadratic,candidate["quadratic_objective_at_candidate"]) <= 1e-8
                and relative(quadratic,.25*np.dot(eig,eig)) <= 1e-8,
                f"{center}/{name} feasible finite nuisance Gram closure failed")
        independent["feasible_profile_KL_upper_bound_nat"] = float(best)
        independent["feasible_candidate_nuisance_parameter_values"] = proposed.tolist()
    for logged, exact in zip(meta["nuisance"]["threshold_sensitivity"],results["nuisance"],strict=True):
        require(logged["retained_nuisance_rank"] == exact["nuisance_rank"],
                f"{center}/{name} nuisance rank drift")
        np.testing.assert_allclose(logged["efficient_sw_fisher"],exact["efficient_Fisher_sound_matrix"],
                                   rtol=1e-8,atol=1e-11)
        np.testing.assert_allclose(
            [logged["remove_sw_local_quadratic_kl"],logged["shift_peak_local_quadratic_kl"]],
            exact["finite_covariance_contrast_tangent_projected_half_norm"],rtol=1e-8,atol=1e-11)
    for name,key in (("raw","raw_condition"),("diagonal_equilibrated","equilibrated_condition")):
        require(relative(results["conditioning"][name]["condition_2"],meta["conditioning"][key])
                <= acc["moment_and_tensor_relative_max"], f"{center}/{name} raw condition changed")
    return results


def replay_bridge(root, cfg, covariance, protocol, ids, windows, freeze):
    metadata = read(root/"dense-bridge.json")
    witness = root/"dense-bridge-witness.npz"
    require(metadata["protocol_sha256"] == digest(protocol)
            and metadata["covariance_bank_sha256"] == digest(covariance)
            and metadata["witness_sha256"] == digest(witness)
            and metadata["observations"] == 66 and not metadata["random_observations_generated"],
            "Dense bridge lost its identity")
    comparison = metadata["prior_anchor_matrix_comparison"]
    previously = read(PARENT_PROTOCOL)
    info = cfg["acceptance"]
    roster = read(PARENT_REPORT)["physical_covariance_bank_verification"]
    bank = read(covariance)
    require(metadata["observation_sha256"] == read(RELEASE.parent/"v193-step062/input-freeze.json")["observations_sha256"]
            and bank["source_ids_sha256"] == freeze["source_ids_sha256"] == roster["source_ids_sha256"]
            and comparison["source_node"] == 26
            and comparison["accepted_matrix_sha256"] == read(RELEASE.parent/"v193-step062/covariance-bank.json")["nodes"][26]["sha256"]
            and comparison["rebuilt_matrix_sha256"] == bank["nodes"][0]["sha256"],
            "Historical D observation or bank identity changed")
    if comparison["local_matrix_checked"]:
        require(comparison["relative_frobenius"] <= info["covariance_relative_max"],
                "Historical covariance failed direct matrix comparison")
    require(set(metadata["windows"]) == set(ids),"Incomplete dense bridge centers")
    tol = info["covariance_relative_max"]
    p = cfg["action_and_whitening_probes"]
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([p["root"],p["role"]])))
    probes = rng.standard_normal((4740,p["count"])).reshape(395,2,6,-1).transpose(1,0,2,3).reshape(4740,-1)
    require(sha256(np.ascontiguousarray(probes,dtype="<f8")).hexdigest() == metadata["probe_sha256"],
            "Bridge probe stream mismatched")
    maximums = dict(lu_density_nat=0.,fixed_hann_density_nat=0.,historical_density_nat=0.,
                    fixed_hann_algebra_relative=0.)
    validated = {}
    with (np.load(RELEASE.parent/"v193-step062/solver-witness.npz",allow_pickle=False) as old,
          np.load(witness,allow_pickle=False) as raw):
        for i,center in enumerate(ids):
            listings = metadata["windows"][center]
            require(set(listings) == set(windows), f"Incomplete dense bridge selectors at {center}")
            rows = {}
            for name,bins in windows.items():
                entry = listings[name]
                take = packed_selector(bins,previously["layout"])
                d = len(take)
                require(entry["dimension"] == d and
                        sha256(np.ascontiguousarray(take,dtype="<i8")).hexdigest() == entry["selector_hash"],
                        "Dense bridge selector was changed")
                prefix = f"c{i:02d}__{name}__"
                q = array(raw,prefix+"quadratic",(3,66))
                det = array(raw,prefix+"logdet",(3,))
                diagonal = array(raw,prefix+"covariance_diagonal",(d,))
                require(np.min(diagonal)>0 and np.min(q)>=0,"Invalid dense bridge quadratic or covariance")
                log = d//3*np.log(6.)-.5*(d*np.log(2*np.pi)+det[:,None]+q)
                lu_delta = magnitude(log[1]-log[0])
                native_delta = magnitude(log[2]-log[0])
                h_error = magnitude(old[name+"__dense__logpdf"][26]-log[0]) if i==0 else 0.
                require(abs(lu_delta-entry["lu_density_max_abs_nat"])<=1e-10
                        and abs(native_delta-entry["hann_density_max_abs_nat"])<=1e-10
                        and abs(h_error-entry.get("prior_06_2_max_abs_nat",0.))<=1e-10,
                        "Incorrect dense bridge density summary")
                algebra = max(entry["independent_fixed_hann_algebra"].values())
                local = {"lu_density_nat":lu_delta,"fixed_hann_density_nat":native_delta,
                         "historical_density_nat":h_error,"fixed_hann_algebra_relative":algebra}
                for key,value in local.items():
                    maximums[key]=max(maximums[key],value)
                passed = algebra<=tol and max(lu_delta,native_delta,h_error)<=info["same_matrix_density_abs_nat_max"]
                require(passed == entry["passed"], "Dense bridge gate differs from independent replay")
                rows[name] = passed
            validated[center] = rows
    verdict = all(passed for rows in validated.values() for passed in rows.values())
    require(verdict == metadata["passed"], "Dense bridge global verdict changed")
    return {"passed":verdict,"replayed_windows":sum(len(x) for x in validated.values()),
            "witness_sha256":digest(witness),"metadata_sha256":digest(root/"dense-bridge.json"),
            "discrepancy_maxima":maximums,"prior_anchor_matrix_comparison":comparison}


def replay_projected_weights(root, cfg, protocol, ids):
    path = root/"projected-B-capacity.json"
    report = read(path)
    cap = cfg["capacity"]
    require(report["passed"] and report["protocol_sha256"] == digest(protocol)
            and report["input_freeze_sha256"] == digest(root/"input-freeze.json")
            and report["centers"] == ids and report["legacy_sampling"] == PAUSES
            and not report["held_out_physical_confirmation_opened"], "Projected B replay is unbound")
    require(report["B"]["strict_H_cap"] == cap["B_single_axis_cap"]
            and report["E"]["strict_H_cap"] == cap["E_single_axis_cap"],
            "Projected B/E caps differ from frozen calculation")
    values = report["B"]["projected_seeds"]
    require(set(values) == {str(seed) for seed in cap["B_seed_order"]},"Incomplete projected B seed replay")
    recomputed = {}
    for seed, row in values.items():
        weight = next(path for path in cfg["pinned_repository_sha256"] if path.endswith(f"physical-B-{seed}.npz"))
        mass = 2*cap["lambda"]*np.asarray(row["delta"],dtype=np.float64)**4
        require(row["weight_sha256"] == cfg["pinned_repository_sha256"][weight] and mass.shape == (len(ids),)
                and np.all(mass < cap["B_single_axis_cap"]) and row["directions"] == 64,
                f"Projected weight, dimension or active-axis cap changed: {seed}")
        np.testing.assert_allclose(np.asarray(row["sum_weights"]),np.ones(len(ids)),rtol=0,atol=1e-12)
        np.testing.assert_allclose(np.asarray(row["negative_double_trace"]),mass,rtol=1e-12,atol=1e-14)
        recomputed[seed] = mass.tolist()
    return {"negative_double_trace_by_seed":recomputed,"sha256":digest(path)}


def replay_full_scatter(root,cfg,protocol,covariance,verdict,theta):
    path = root/"scatter-tensor-norm.json"
    report = read(path)
    tol = cfg["acceptance"]["moment_and_tensor_relative_max"]
    info = read(covariance)
    require(report["passed"] and report["protocol_sha256"] == digest(protocol)
            and report["covariance_bank_sha256"] == digest(covariance)
            and report["source_bank_sha256"] == digest(root/"source-bank.json")
            and report["legacy_sampling"] == PAUSES and not report["held_out_physical_confirmation_opened"],
            "Exact 60D reference is unbound")
    results = {}
    require(len(report["centers"]) == len(theta), "Exact 60D complete tensor centers were omitted")
    for i,(label,row,point) in enumerate(zip(verdict,report["centers"],theta,strict=True)):
        require(row["id"]==label and np.array_equal(row["theta"],point)
                and row["matrix_sha256"] == info["nodes"][i]["sha256"],
                "Exact 60D complete tensor center changed")
        candidate = verdict[label]["windows"]["five-scattered"]["quadrature"]
        measured = row["full_frobenius"]
        lower,upper = (candidate[key] for key in ("full_tensor_Frobenius_lower","full_tensor_Frobenius_upper"))
        require(candidate["coherent_active_source_count"] == report["source_rows_intersecting_five_scatter"]
                and lower<=measured+tol*upper and measured<=upper*(1+tol)
                and relative(row["full_H"],candidate["H_P"])<=tol
                and max(row["full_tensor_phase_relative_error"],row["full_norm_phase_relative_error"],
                        row["mixed_coordinate_matrix_relative_error"])<=tol,
                f"Exact 60D reference vs implicit fourth tensor does not close at {label}")
        results[label] = dict(full_tensor_Frobenius=measured,
                              independent_phase_relative_error=row["full_tensor_phase_relative_error"])
    return {"sha256":digest(path),"center_count":len(results),"centers":results}


def replay_conditioning(path,covariance,protocol,ids,windows,report):
    known = read(path)
    require(known["protocol_sha256"]==digest(protocol)
            and known["covariance_bank_sha256"]==digest(covariance)
            and known["window_count"]==len(windows)
            and set(known["centers"])==set(ids),"Conditioning replay is outside the frozen scope")
    max_gap = {}
    max_error = {}
    for label, row in known["centers"].items():
        require(set(row)==set(windows),"Independent covariance conditioning dropped a window")
        for name, values in row.items():
            primary = report[label]["windows"][name]["conditioning"]
            for mode in ("raw","diagonal_equilibrated"):
                v = values[mode]
                require(np.isfinite(list(v.values())).all() and 0.<v["lambda_min"]<=v["lambda_max"]
                        and min(v["eigensolve_relative_residual"],v["inverse_eigensolve_relative_residual"])>=0.
                        and relative(v["condition_2"],v["lambda_max"]/v["lambda_min"])<=1e-12,
                        f"{label}/{name} invalid independent condition data")
                err = max(v["eigensolve_relative_residual"],v["inverse_eigensolve_relative_residual"])
                max_error[mode] = max(max_error.get(mode,0.),err)
                delta = relative(primary[mode]["condition_2"],v["condition_2"])
                max_gap[mode] = max(max_gap.get(mode,0.),delta)
    return {
        "sha256":digest(path),"maximum_relative_extremal_solver_residuals":max_error,
        "maximum_condition_relative_difference":max_gap,
        "scope":"Secondary extremal C/inverse-C replay, with main dense D condition numbers authoritative.",
    }


def verify(protocol, root):
    cfg = read(protocol)
    receipt = read(root/"input-freeze.json")
    source = bind_archive(cfg,protocol,receipt,root)
    windows = inherited_window_gate(cfg)
    ids, theta = expected_centers(cfg)
    a = cfg["acceptance"]
    p = cfg["tensor"]
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(
        [p["projection_rng_root"],p["projection_rng_role"]])))
    random_probes = rng.standard_normal((cfg["layout"]["full_real_dimension"],p["projection_count"]))
    sound_meta = read(root/"sound-information.json")
    tensor_meta = read(root/"tensor-receipt.json")
    require(sound_meta["centers"].keys() == set(ids), "Incomplete sound information center inventory")
    covariance = root/"covariance-bank.json"
    bank = read(covariance)
    require(bank["protocol_sha256"] == digest(protocol)
            and bank["input_freeze_sha256"] == digest(root/"input-freeze.json")
            and bank["foreground_moments_receipt_sha256"] == digest(root/"source-bank.json")
            and bank["source_count"] == source["source_count"]
            and len(bank["nodes"]) == len(ids), "Covariance bank changed")
    for j,node in enumerate(bank["nodes"]):
        require(node["id"]==ids[j] and node["index"]==j and np.array_equal(node["theta"],theta[j]),
                "Dense bank center index drift")
    for meta,bank_key in ((sound_meta,"covariance_bank_sha256"),(tensor_meta,"dense_covariance_bank_sha256")):
        require(meta["protocol_sha256"] == digest(protocol)
                and meta[bank_key] == digest(covariance)
                and meta["legacy_sampling"] == PAUSES and not meta["held_out_physical_confirmation_opened"],
                "Reported numerical witness uses unregistered inputs")
    require(tensor_meta["passed"] and tensor_meta["source_bank_sha256"] == digest(root/"source-bank.json")
            and tensor_meta["source_count"] == cfg["foreground"]["source_ids_count"]
            and tensor_meta["source_ids_sha256"] == cfg["foreground"]["source_ids_sha256"]
            and tensor_meta["phase_epoch_tcb_s"] == cfg["foreground"]["phase_epoch_tcb_s"]
            and tensor_meta["projection_root"] == p["projection_rng_root"]
            and tensor_meta["projection_role"] == p["projection_rng_role"]
            and tensor_meta["registered_selector_count"] == len(windows)
            and tensor_meta["independent_new_center_count"] == len(ids)-1
            and tensor_meta["projection_count_per_selector"] == p["projection_count"]
            and tensor_meta["explicit_subspace_dimension"] == p["explicit_subspace_dimension"]
            and tensor_meta["B_config_sha256"] == digest(HISTORY_B)
            and tensor_meta["E_config_sha256"] == digest(HISTORY_E),
            "Tensor recipe or custody mismatches the frozen fourth-moment protocol")
    sound_path, tensor_path = root/"sound-information.npz",root/"tensor-witness.npz"
    require(sound_meta["sound_information_npz_sha256"] == digest(sound_path)
            and tensor_meta["witness_sha256"] == digest(tensor_path),
            "Numeric witness changes from solver receipt")
    require(sound_meta["input_freeze_sha256"] == digest(root/"input-freeze.json")
            and sound_meta["foreground_moments_receipt_sha256"] == digest(root/"source-bank.json")
            and sound_meta["fixed_peak_shift_hz"] == cfg["sound"]["shifted_peak_hz"]
            and cfg["sound"]["nuisance_indices"] == list(range(8))
            and cfg["sound"]["sound_indices"] == [8,9],
            "Sound information uses changed peak, source or nuisance configuration")
    require(np.array_equal(sound_meta["fisher_prior_widths"],np.ptp(cfg["sound"]["prior_bounds"],axis=1)),
            "Fisher parameter widths differ from the prior")
    historic = historical_information_map(cfg)
    verdict = {}
    projected_B = replay_projected_weights(root,cfg,protocol,ids)
    with np.load(sound_path,allow_pickle=False) as sound, np.load(tensor_path,allow_pickle=False) as tensor:
        physical = {key:tensor_rows(tensor,key,bins,cfg,len(ids),random_probes)
                    for key,bins in windows.items()}
        np.testing.assert_array_equal(tensor["theta"],theta)
        for i,(ident,param) in enumerate(zip(ids,theta,strict=True)):
            tensor_center = tensor_meta["centers"][i]
            require(tensor_center["id"] == ident and tensor_center["index"] == i
                    and np.array_equal(tensor_center["theta"],param)
                    and set(tensor_center["windows"]) == set(windows),"Tensor center custody differs")
            conditional = sound_meta["centers"][ident]
            require(set(conditional["windows"]) == set(windows)
                    and np.array_equal(conditional["theta"],param)
                    and conditional["covariance_bank_entry_sha256"] == bank["nodes"][i]["sha256"],
                    f"{ident} sound information center moved")
            require(0 <= conditional["component_assembly_relative_error"] <= a["covariance_relative_max"]
                    and 0 <= conditional["foreground_band_quadrature_replay_relative"]
                    <= a["covariance_relative_max"], f"{ident} covariance or foreground assembly failed")
            fd = array(sound,ident+"__derivative_fd_relative",(len(cfg["sound"]["derivative_prior_steps"]),10))
            require(np.min(fd) >= 0 and np.max(fd) <= a["finite_difference_derivative_relative_max"]
                    and np.array_equal(fd,conditional["coefficient_derivative_fd_relative_by_step"]),
                    f"{ident} analytic derivative is inconsistent with its coefficient stencil")
            center = {"role":cfg["centers"][i]["role"], "theta": param.tolist(), "windows":{}}
            for interval,bins in windows.items():
                values = information_fields(sound,conditional["windows"][interval],ident,param,interval,bins,cfg)
                moments = physical[interval][i]
                values["quadrature"] = moments
                recorded = tensor_center["windows"][interval]
                tol = a["moment_and_tensor_relative_max"]
                mapping = (
                    ("H_P","H_P"),("source_count","coherent_active_source_count"),
                    ("trace(C_inverse_C_GB)","white_foreground_power_trace"),
                    ("jensen_lower_all_roster","H_Cauchy_lower_full_roster"),
                    ("jensen_lower_active_roster","H_Cauchy_lower_active"),
                    ("tensor_frobenius_lower","full_tensor_Frobenius_lower"),
                    ("tensor_frobenius_upper","full_tensor_Frobenius_upper"),
                )
                require(recorded["passed_numerical"] and max(recorded["shape_gates_relative"].values())<=tol
                        and all(relative(recorded[found],moments[expected])<=tol for found,expected in mapping),
                        f"{ident}/{interval} tensor gate or reported moment disagrees")
                for model in ("B","E"):
                    capacity_record = recorded["capacity"][model]
                    require(capacity_record["H_strict_cap"] == moments[f"single_active_axis_H_upper_{model}"]
                            and bool(capacity_record["exact_double_trace_exceeds_cap"])
                            == moments["retire_single_axis_full_match_from_exact_H"]
                            and bool(capacity_record["roster_jensen_bound_exceeds_cap"])
                            == moments["retire_single_axis_full_match_from_lower_bound"]
                            and capacity_record["minimum_number_simultaneously_active_axes_at_existing_cap"]
                            == moments["necessary_simultaneously_active_axes_from_measured_H"],
                            f"{ident}/{interval} old {model} capacity disposition differs")
                if interval=="five-scattered":
                    for seed,mass in projected_B["negative_double_trace_by_seed"].items():
                        actual = recorded["B_60D_seeded"][seed]["H_fitted_scatter_only"]
                        require(relative(actual,mass[i])<=tol,f"{ident} existing B fourth mass does not replay")
                if i == 0:
                    row = historic[(len(bins),int(bins[0]-cfg["layout"]["full_fft_bin_inclusive"][0]))]
                    old_h = float(row["H_P"])
                    h_gap = abs(values["quadrature"]["H_P"]-old_h)
                    kl_remove = abs(values["remove"]["KL_nat"]-float(row["no_SW_KL"]))
                    kl_shift = abs(values["shift"]["KL_nat"]-float(row["shift_KL"]))
                    require(h_gap <= a["historical_external_H_abs_or_relative_scale_max"]*max(1.,old_h)
                            and max(kl_remove,kl_shift) <= a["historical_external_KL_abs_nat_max"],
                            f"{ident}/{interval} failed historical independent archive replay")
                    values["archive_replay"] = {"H_absolute_gap": h_gap, "KL_remove_absolute_gap":kl_remove,
                                                "KL_shift_absolute_gap":kl_shift}
                center["windows"][interval] = values
            verdict[ident] = center
    bridge = replay_bridge(root,cfg,covariance,protocol,ids,windows,receipt)
    bridge_gate = bridge["passed"]
    scatter = replay_full_scatter(root,cfg,protocol,covariance,verdict,theta)
    conditions_file = root/"conditions.json"
    conditions = (replay_conditioning(conditions_file,covariance,protocol,ids,windows,verdict)
                  if conditions_file.is_file() else None)
    reason = "Two-day equal-arm bounded 06.4 normalized grouped capacity engineering"
    if bridge_gate is False:
        reason = "Numerical dense bridge did not pass"
    return {
        "stage":"v1.9.3 06.3 independent physical capacity and sound information replay",
        "protocol_sha256":digest(protocol), "verifier_sha256":digest(Path(__file__)),
        "archive_sha256":{p.name:digest(p) for p in (sound_path,tensor_path,covariance)},
        "accepted_06_2_sha256":digest(PARENT_REPORT),
        "center_count":len(ids), "new_center_count":len(ids)-1, "window_count":len(windows),
        "observed_center_by_window_rows":len(ids)*len(windows),
        "source_count":source["source_count"],"source_ids_sha256":source["source_ids_sha256"],
        "full_band_old_B_E_retired_counts":{
            "among_five_independent_centers_from_exact_H":sum(
                row["windows"]["f395-0"]["quadrature"]["retire_single_axis_full_match_from_exact_H"]
                for row in list(verdict.values())[1:]),
            "among_five_independent_centers_from_all_roster_lower_bound":sum(
                row["windows"]["f395-0"]["quadrature"]["retire_single_axis_full_match_from_lower_bound"]
                for row in list(verdict.values())[1:]),
            "support_only":True,
        },
        "sound_local_information_is_not_finite_profile_or_evidence":True,
        "full_tensor_representation_exact_with_Frobenius_brackets":True,
        "historical_128_center_shift_labelling":{
            "conditional_KL_nat":verdict[ids[0]]["windows"]["f128-134"]["shift"]["KL_nat"],
            "one_realization_SD_nat":verdict[ids[0]]["windows"]["f128-134"]["shift"]["one_realization_log_ratio_SD_nat"],
            "protocol_table_displayed_nat":2.064,
            "note":"The 06.3 old table's 2.064 rounds the one-realization SD, as distinguished in the pinned CSV."},

        "centers":verdict, "dense_bridge_passed":bridge_gate,
        "dense_bridge":bridge,
        "existing_60D_projected_B":projected_B,
        "exact_60D_complete_tensor_Frobenius":scatter,
        "secondary_conditioning_audit":conditions,
        "passed":bool(bridge_gate), "eligible_for_06_4_engineering":bool(bridge_gate),
        "admission_scope":reason,
        "legacy_sampling":PAUSES,"held_out_physical_confirmation_opened":False,
        "B_full_band_production_admitted":False,
    }


def compare_receipts(archived, computed, path=""):
    # Numerical readback may use an independent LAPACK vendor and reduction
    # order. Structural verdicts, provenance, and denominators stay exact.
    if isinstance(archived,dict):
        require(isinstance(computed,dict) and archived.keys()==computed.keys(),f"{path} receipt inventory changed")
        for key,value in archived.items():
            compare_receipts(value,computed[key],path+"."+key)
    elif isinstance(archived,list):
        require(isinstance(computed,list) and len(archived)==len(computed),f"{path} receipt list changed")
        for i,(left,right) in enumerate(zip(archived,computed,strict=True)):
            compare_receipts(left,right,f"{path}[{i}]")
    elif type(archived) is float:
        require(type(computed) is float and np.isclose(archived,computed,rtol=1e-9,atol=1e-12),
                f"{path} numerical receipt drift")
    else:
        require(type(archived) is type(computed) and archived==computed,f"{path} receipt field changed")


def check_local_source_bank(source_dir,root):
    path = source_dir/"source-bank.json"
    require(digest(path)==digest(root/"source-bank.json"),"Local source-bank receipt differs from released view")
    data = read(path)
    for row in (*data["moments"],*data["coefficient_files"],data["source_ids_file"]):
        scope = (source_dir/row["file"]).resolve()
        require(scope.is_relative_to(source_dir.resolve()) and digest(scope)==row["sha256"],
                f"Local bank payload changed: {row['file']}")


def check_local_dense_bank(matrix_dir,root):
    path = matrix_dir/"covariance-bank.json"
    require(digest(path)==digest(root/"covariance-bank.json"),"Local dense-bank receipt differs from released view")
    data = read(path)
    for row in data["nodes"]:
        scope = (matrix_dir/row["file"]).resolve()
        require(scope.is_relative_to(matrix_dir.resolve()) and digest(scope)==row["sha256"],
                f"Local dense matrix changed: {row['file']}")


def bind_implementation(root, implementation):
    receipts = (
        ("source-bank.json","script_sha256","build-tdcii-v193-step063-source-bank.py"),
        ("covariance-bank.json","implementation_sha256","build-tdcii-v193-step063-bank.py"),
        ("tensor-receipt.json","script_sha256","run-tdcii-v193-step063-tensor.py"),
        ("sound-information.json","runner_sha256","measure-tdcii-v193-step063-information.py"),
        ("scatter-tensor-norm.json","verifier_sha256","replay-tdcii-v193-step063-scatter-tensor.py"),
        ("projected-B-capacity.json","implementation_sha256","evaluate-tdcii-v193-step063-capacity.py"),
    )
    if (root/"conditions.json").is_file():
        receipts += (("conditions.json","implementation_sha256","verify-tdcii-v193-step063-conditions.py"),)
    for entry,field,script in receipts:
        require(read(root/entry)[field]==digest(implementation/script),
                f"Implementation of {entry} differs from the archived execution")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=CONFIG)
    parser.add_argument("--root",type=Path,default=RELEASE)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--manifest",action="store_true")
    parser.add_argument("--source-bank",type=Path)
    parser.add_argument("--dense-bank",type=Path)
    parser.add_argument("--implementation-dir",type=Path,default=Path(__file__).parent)
    args = parser.parse_args()
    if args.source_bank:
        check_local_source_bank(args.source_bank,args.root)
    if args.dense_bank:
        check_local_dense_bank(args.dense_bank,args.root)
    if args.manifest:
        verify_manifest(args.root)
    bind_implementation(args.root,args.implementation_dir)
    receipt = verify(args.protocol,args.root)
    before = args.root/"independent-verification.json"
    if args.manifest and before.is_file():
        compare_receipts(read(before),receipt)
    if args.out is None:
        print(json.dumps(receipt,indent=2,allow_nan=False))
    else:
        with args.out.open("x") as stream:
            json.dump(receipt,stream,indent=2,allow_nan=False)
            stream.write("\n")


if __name__ == "__main__":
    main()
