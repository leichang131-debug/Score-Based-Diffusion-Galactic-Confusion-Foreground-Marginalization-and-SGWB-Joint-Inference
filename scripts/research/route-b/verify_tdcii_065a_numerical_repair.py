"""Independent deterministic replay of the 06.5a fourth-order numerical repair."""

import argparse
from hashlib import file_digest
from itertools import product
import json
import math
from pathlib import Path
import platform

import numpy as np

from verify_tdcii_v193_step065a_moments import checked_checkpoints, expected_model_mass


ROOT_A = Path("results/research/route-b/v193-step065a")
ROOT_064 = Path("results/research/route-b/v193-step064")
BASELINE = Path("configs/research/route-b/v193-step065a/protocol.json")
WINDOW = "f395-0"
REPAIR = BASELINE.with_name("numerical-repair.json")
FAMILIES = ("diagonal", "mixed", "direction", "full")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def vector(values, shape, label):
    out = np.asarray(values, dtype=float)
    require(out.shape == shape and np.isfinite(out).all(), f"{label}: invalid dimensions or nonfinite")
    return out


def near(actual, wanted, tolerance, label, scale=None):
    b = np.asarray(wanted)
    a = vector(actual, b.shape, label)
    if scale is None:
        scale = max(np.max(np.abs(a)), np.max(np.abs(b)), np.finfo(float).tiny)
    require(np.max(np.abs(a-b)) <= tolerance*scale, f"{label}: independent computation disagrees")


def frozen_setup():
    cfg = read(BASELINE)
    registry_path = ROOT_A/"development-a-registry.json"
    regist = read(registry_path)
    win = next(w for w in cfg["windows"] if w["id"]==WINDOW)
    report = read(ROOT_A/"independent-verification.json")
    require(regist["protocol_sha256"] == report["protocol_sha256"] == digest(BASELINE)
            and report["registry_sha256"] == digest(registry_path)
            and regist["stream"] == "development_a", "Original 06.5a custody mismatch")
    centers = regist["centers"]
    require(regist["registered_centers"] == len(centers) == 52 and
            len({p["id"] for p in centers}) == len(centers), "Changed original roster")
    scopes = cfg["center_layers"]
    draws = int(cfg["design"]["development_a"]["centers_per_layer"])
    require(len(scopes) == 13 and draws == 4, "Changed original layer denominator")
    n_sources = int(cfg["foreground"]["source_ids_count"])
    for ordinal, center in enumerate(centers):
        require(center["ordinal"] == ordinal and center["id"] == f"a-{ordinal:03}"
                and center["layer"] == scopes[ordinal//draws]["id"], "Registration order changed")
    weights = read(ROOT_064/"training-receipt.json")
    heads = checked_checkpoints(cfg, [win], weights, ROOT_064)[WINDOW]
    frame_file = ROOT_064/"frames.npz"
    require(digest(frame_file) == cfg["pinned_sha256"][str(frame_file)], "Original frame changed")
    with np.load(frame_file, allow_pickle=False) as frames:
        axes = frames[f"{WINDOW}__axis"]
        axes = axes.reshape(-1, axes.shape[-1])
    require(axes.shape == (256, 4740), "The 4,740D dictionary shape changed")
    near((axes**2).sum(axis=1), np.ones(len(axes)), 1e-10, "unit axes")
    return cfg, regist, report, axes, heads, n_sources


def original_receipts(registry):

    references = {}
    for line in (ROOT_A/"SHA256SUMS").read_text().splitlines():
        signature, name = line.split(maxsplit=1)
        require(name not in references, "Duplicate 06.5a historical witness")
        references[name] = signature
    records = []
    for center in registry["centers"]:
        path = ROOT_A/"development-a"/f'center-{center["ordinal"]:03d}.json'
        relative = path.relative_to(ROOT_A).as_posix()
        require(digest(path) == references.get(relative), "Historical 06.5a witness changed: "+relative)
        entry = read(path)
        require(entry["center"] == center and entry["custody"]["stream"] == "development_a"
                and not entry["custody"]["held_out_physical_confirmation_opened"],
                f"Original archive mismatch {center['id']}")
        records.append({"ref": path, "center": center, "tensor": entry["windows"][WINDOW]["tensor"]})
    return records


def endpoint_contrast(q, overlap):
    return np.array((math.fsum((q, -2.*overlap[1])), math.fsum((q, -2.*overlap[0]))))


def static_grams(axes):
    square = axes**2
    return {
        "full": (axes@axes.T)**4,
        "coordinate": (square@square.T)**2,
        "axis_fourth": square**2,
        "axis_squared": square,
    }


def candidate_terms(mass, grams):
    diagonal = mass @ grams["axis_fourth"]
    q_diag = float(diagonal @ diagonal)
    q_both = float(mass @ grams["coordinate"] @ mass)
    q_full = float(mass @ grams["full"] @ mass)
    return diagonal, [q_diag, (q_both-q_diag)*.5, q_full]



def exact_guarded_delta(q, primary_cross, reference_cross, tolerance, q_error, cross_error):
    """Compute the signed endpoint with an error budget on each positive term."""
    x = vector([q,primary_cross,reference_cross,q_error,cross_error],(5,),"signed endpoint")
    require(np.all(x>=0), "Positive norm/cross error terms required")
    cut = np.finfo(float).tiny
    require(abs(primary_cross-reference_cross) <= tolerance*max(primary_cross,reference_cross,cut),
            "Independent positive coordinate contraction outside frozen numeric tolerance")
    center = math.fsum((q,-2.*primary_cross))
    reach = q_error+2.*max(cross_error,abs(primary_cross-reference_cross))
    # A near-cancelling signed delta gets an absolute guard on q and twice c.
    reach += 4.*np.finfo(float).eps*(q+2.*max(primary_cross,reference_cross))
    return center,np.array([np.nextafter(center-reach,-np.inf),np.nextafter(center+reach,np.inf)])


def omission_error_ceiling(model_diagonal, model_mixed_squared, remaining_h, max_phase_sq=None, eta=None):
    """Bound the positive omitted atom contribution to each coordinate class."""
    require(np.all(model_diagonal>=0) and model_mixed_squared>=0 and remaining_h>=0,
            "Invalid nonnegative omitted-tensor quantities")
    largest = np.partition(model_diagonal,-2)[-2:]
    diagonal = remaining_h*np.max(model_diagonal)
    # M_ij<=sqrt(M_ii*M_jj), and sum_{i<j}v_i²v_j² <= 1/2.
    mixed = .5*remaining_h*min(math.sqrt(largest.prod()),math.sqrt(model_mixed_squared))
    if max_phase_sq is not None:
        # Sum a_s vec(v_s v_s^T) vec(v_s v_s^T)^T is PSD. Its operator bound
        # times its trace bounds the square of its Frobenius norm. Restricting to
        # i<j contributes at most 1/sqrt(2) of the symmetric coordinate norm.
        require(np.isfinite(eta) and 0<=max_phase_sq and 0<=eta, "Invalid omitted phase/covariance magnitude")
        mixed = min(mixed,math.sqrt(max_phase_sq*eta*remaining_h*.5*model_mixed_squared))
    return diagonal,mixed


def assert_cover_span(provided, necessary, label):
    want = vector(necessary,(2,),label+" reference")
    claim = vector(provided,(2,),label)
    atol = 16.*np.finfo(float).eps * max(np.max(np.abs(want)),np.max(np.abs(claim)), np.finfo(float).tiny)
    require(claim[0] <= want[0]+atol and claim[1] >= want[1]-atol and claim[0]<=claim[1],
            f"{label}: interval failed numerical/omitted-contraction containment")


def verify_mode(mode, attempted, final, endpoint, label):
    """A coefficient interval spanning zero can only be finalized by exact fallback."""
    require(mode in ("exact_all_source","guarded_retained","exact_all_source_fallback","unresolved_exact"),
            f"{label}: undefined mode")
    if mode=="guarded_retained":
        require(endpoint=="mixed" and not (final[0]<=0<=final[1]),
                f"{label}: bounded mixed interval crossing zero requires exact fallback")
    if mode=="exact_all_source_fallback":
        require(attempted is not None and attempted[0]<=0<=attempted[1],
                f"{label}: fallback chronology missing or not necessary")
    if mode=="unresolved_exact":
        require(final[0]<=0<=final[1],f"{label}: unresolved badge on decisive exact interval")


def pinned_repair(config, registry, old):
    lock = read(REPAIR)
    require(lock["schema"]=="tdcii-v193-step065a-numerical-repair-v1" and
            lock["center_count"]==len(old) and lock["dimension"]==4740 and
            lock["coordinate_counts"]=={"diagonal":4740,"mixed":11231430}, "Changed repair chart or denominator")
    require(lock["source_count"]==config["foreground"]["source_ids_count"] and
            lock["source_ids_sha256"]==config["foreground"]["source_ids_sha256"],
            "Repair source roster differs")
    require(lock["new_observation_draws"]==0 and not lock["held_out_physical_confirmation_opened"] and
            lock["legacy_sampling"]==config["legacy_sampling"] and set(lock["sealed_streams"])==set(registry["sealed"]),
            "Forbidden holdout or sampling state")
    require(lock["tolerance"]==config["statistics"]["tensor_truncation_relative_float64_guard"]==1e-10,
            "Repair changed 1e-10 gate")
    for path,value in lock["pinned_sha256"].items():
        require(digest(Path(path))==value,"Pinned repair artifact changed: "+path)
    return lock


def classification(lower, upper, strict=False):
    """Pointwise numerical interval labels; directional inclusion is separate."""
    return np.select(
        [lower > 0, (upper < 0) if strict else (upper <= 0)],
        ["positive", "strictly_negative" if strict else "nonpositive"],
        default="inconclusive",
    )


def aggregate_four_eight(slices, registry, dimension, scales, original_report):
    """Enumerate all whole-center 4^4 reweightings without accessing an RNG."""
    require(len(slices) == len(registry["centers"]) == 52, "Incomplete 52-center denominator")
    scales = vector(scales, (4,), "frozen independent scales")
    require(np.all(scales > 0), "Nonpositive scales")
    denom = np.array([dimension, dimension*(dimension-1)//2, 24, 1])*(scales**2)
    original = original_report["statistical_moment_result"]
    references = original["status_by_stratum"]
    outcome = {}
    draw = np.array(list(product(range(4), repeat=4)))
    for name, base in references.items():
        rows = [s for s,p in zip(slices,registry["centers"],strict=True) if p["layer"]==name]
        lower, upper = np.asarray(rows).transpose(3,0,1,2) / denom
        require(lower.shape == upper.shape == (4,2,4) and np.all(lower<=upper), "Invalid paired endpoint stack")
        frozen = base["windows"][WINDOW]
        alpha_four, alpha_eight = (frozen[key]["alpha_each"] for key in ("original","expanded"))
        require(alpha_four == .05/(4*13*3) and alpha_eight == .05/(8*13*3)
                and alpha_four < 1./256 and alpha_eight < 1./256, "Historical multiplicity changed")
        exhaustive_up = upper[draw].mean(axis=1)
        exhaustive_low = lower[draw].mean(axis=1)
        # Empirical inverse CDF for the complete discrete bootstrap distribution.
        # Its upper extreme atoms each have mass >= 1/256, so the frozen alphas
        # select the extrema and agree with the long historical Monte Carlo rake.
        upper_four = exhaustive_up.max(axis=0)[:, :2]
        upper_eight, lower_eight = exhaustive_up.max(axis=0), exhaustive_low.min(axis=0)
        outcome[name] = {
            "original_four_upper": upper_four.tolist(),
            "expanded_eight_upper": upper_eight.tolist(),
            "expanded_eight_descriptive_lower": lower_eight.tolist(),
            "original_four_pass": bool(np.all(upper_four<=0)),
            "expanded_eight_pass": bool(np.all(upper_eight<=0) and np.all(upper_eight[:,-1]<0)),
            "exact_draw_count":len(draw),
            "formal_inference": False,
        }
    return outcome


def outcome_counts(slices):
    values = np.asarray(slices)
    require(values.shape == (52,2,4,2), "Only the paired all-center design supports aggregation")
    classify = classification(values[...,0], values[...,1], strict=True)
    return {
        name: {direction:int((classify[:,:,index]==direction).sum())
               for direction in ("positive","strictly_negative","inconclusive")}
        for index,name in enumerate(FAMILIES)
    }


def populate_baseline(config, registry, audit_receipt, old):
    scales = audit_receipt["inference_scales_development_only"][WINDOW]["positive_upper_scale_used"]
    primary = [f'B-{seed}' for seed in config["seeds"]]
    fixed = config["statistics"]["tensor_truncation_relative_float64_guard"]
    raw, outward = [],[]
    for row in old:
        values = []
        adjusted = []
        for name in primary:
            candidate = row["tensor"]["candidates"][name]
            p = []
            interval = []
            gram_scale = (
                candidate["diagonal"]["model_norm_squared"] + 2.*candidate["mixed"]["model_norm_squared"]
            )
            for family in FAMILIES:
                elem = candidate[family]
                q = elem["model_norm_squared"]
                c = elem["physical_contraction"]
                expected = endpoint_contrast(q,c)
                near(elem["raw_squared_error_delta"], expected, fixed, f'{row["center"]["id"]} historical {family}',
                     max(q,2.*c[1],gram_scale if family=="mixed" else 0.,np.finfo(float).tiny))
                eps = fixed*max(q,2*c[1],gram_scale if family=="mixed" else 0.)
                p.append(expected)
                interval.append(expected + np.array([-eps,eps]))
            values.append(p)
            adjusted.append(interval)
        raw.append(values)
        outward.append(adjusted)
    replay = aggregate_four_eight(outward,registry,4740,scales,audit_receipt)
    maximum = 0.
    for layer,value in replay.items():
        history = audit_receipt["statistical_moment_result"]["status_by_stratum"][layer]["windows"][WINDOW]
        for key,pred in (("original","original_four"),("expanded","expanded_eight")):
            want = np.asarray(history[key]["upper"])
            found = np.asarray(value[pred+"_upper"])
            maximum = max(maximum,float(np.max(np.abs(want-found))))
            near(found,want,1e-9,f"{layer} historical {key} upper")
            require(value[pred+"_pass"] == history[key+"_pass"], f"{layer} historical flags changed")
    return {
        "baseline_sign_counts_raw":outcome_counts(raw),
        "baseline_sign_counts_with_original_numeric_padding":outcome_counts(outward),
        "baseline_four_eight_replay_maximum_absolute_difference":maximum,
        "baseline_exact_whole_center_replay":replay,
        "baseline_positive_numeric_scale":scales,
    }


def outward_delta(raw, guard):
    """Force representable arithmetic endpoints away from the interval interior."""
    return np.nextafter(np.asarray(raw)+np.array([-guard,guard]),np.array([-np.inf,np.inf]))


def verify_core_tensor(entry, array, baseline, lock, names, axes, grams, heads):
    """Read-only per-center numerical and historical-key witness replay."""
    center_id = baseline["center"]["id"]
    tol = lock["tolerance"]
    n, d = axes.shape
    tensor = entry["tensor"] if "tensor" in entry else entry
    p = tensor["physical"]
    require(tensor["dimension"]==d and tensor["candidate_axis_count"]==n and tensor["projection_count"]==24,
            f"{center_id}: native moment shape changed")
    require(p["source_count"]==lock["source_count"] and
            0 <= p["active_source_count"] <= p["source_count"] and
            0 <= p["retained_atom_count"] <= p["phase_atom_count"] <= 4*p["active_source_count"],
            f"{center_id}: excluded physical source or phase atom")
    h = float(p["total_atom_mass"])
    diag = vector(array["physical_diagonal"],(d,),f"{center_id} exact all-coordinate diagonal")
    diax = vector(array["coordinate_diagonal_axis_cross"],(n,),f"{center_id} diagonal contractions")
    old = baseline["tensor"]
    axis4 = vector(array["native_fourth_axis"],(n,),f"{center_id} complete all-source axis moments")
    projected4 = vector(array["projected_fourth"],(24,),f"{center_id} independent direction moments")
    projected6 = vector(array["projected_sixth"],(24,),f"{center_id} sixth moments")
    retained = vector(array["retained_masses"],(p["retained_atom_count"],),f"{center_id} retained atom masses")
    obs_cov = vector(array["white_foreground_variance"],(d,),f"{center_id} foreground variance")
    require(h > 0. and np.all(diag>=0.) and np.all(diax>=0.) and np.all(obs_cov>=0.) and
            np.all(axis4<=0.) and np.all(projected4<=0.) and np.all(projected6>=0.) and
            np.all(retained>0.) and np.all(retained[:-1]>=retained[1:]),
            f"{center_id}: invalid physical tensor action")
    near(diag @ grams["axis_fourth"].T,diax,tol,f"{center_id} diagonal all-coordinate action")
    near(p["diagonal_norm"],np.repeat(np.linalg.norm(diag),2),tol,f"{center_id} complete diagonal norm")
    near(p["second_trace"],math.fsum(obs_cov),tol,f"{center_id} foreground invariant")
    near(p["axis_k4"],axis4,tol,f"{center_id} complete tensor witness")
    near(p["projection_k4"],projected4,tol,f"{center_id} independent direction witness")
    near(p["projection_k6"],projected6,tol,f"{center_id} sixth witness")
    near(axis4,old["physical"]["axis_k4"],tol,f"{center_id} unchanged complete tensor axis")
    near(projected4,old["physical"]["projection_k4"],tol,f"{center_id} unchanged independent directions")
    batches = vector(array["batch_H"],(720,2),f"{center_id} all-source H blocks")
    require(np.all(batches>=0.),f"{center_id}: nonpositive closure weight")
    total_analytic, total_phase = list(map(math.fsum,batches.T))
    near(total_analytic,h,tol,f"{center_id} all-source H")
    near(total_analytic,total_phase,tol,f"{center_id} independent phase H")
    near(math.fsum(retained),p["retained_atom_mass"],tol,f"{center_id} retained H")
    actual_phase_delta = abs(total_analytic-total_phase)
    require(p["omitted_atom_mass_upper"]>=max(0.,h-math.fsum(retained))
            or p["complete_phase_roster_retained"],f"{center_id}: omitted total mass uncovered")
    if "phase_diagonal" in array:
        phase_diag = vector(array["phase_diagonal"],(d,),f"{center_id} alternate analytic diagonal")
        near(diag,phase_diag,tol,f"{center_id} independent phase-based diagonal formula")
    for e in ("mass_phase_closure_relative_error","direction_phase_closure_relative_error",
              "coordinate_phase_closure_relative_error"):
        require(0.<=p[e]<=tol,f"{center_id}: positive closure limit exceeded on {e}")
    near(actual_phase_delta/h,p["mass_phase_closure_relative_error"],tol,
         f"{center_id} stable H formula",scale=1.)

    have_exact = "coordinate_mixed_axis_cross" in array
    require(bool(p["exact_coordinate_slices"])==have_exact or p["complete_phase_roster_retained"],
            f"{center_id}: declared exact coordinate results absent")
    have_independent_mixed = "phase_coordinate_mixed_axis_cross" in array
    if have_exact:
        totax = vector(array["coordinate_total_axis_cross"],(n,),f"{center_id} coordinate totals")
        mixax = vector(array["coordinate_mixed_axis_cross"],(n,),f"{center_id} mixed contractions")
        require(np.all(totax>=0) and np.all(mixax>=0),f"{center_id}: negative exact mixed witness")
        # Audit the full contraction decomposition near cancellation on a
        # strictly positive sum scale, not on the numerically near-zero residual.
        component_error = np.abs(2.*mixax+diax-totax)
        require(np.all(component_error<=tol*(diax+totax)),
                f"{center_id}: packed upper-triangle contraction differs from full symmetric sum")
    output, case_modes = {}, {}
    quality = {"verified_diagonal_coordinates":d,
               "verified_unique_off_diagonal_coordinates":d*(d-1)//2,
               "all_source_phase_closure":float(abs(total_analytic-total_phase)/h),
               "exact_mixed_path":have_exact,
               "independent_mixed_axis_witness":have_independent_mixed}
    gaussian = tensor["whitening"]
    weak_checks = ("direct_whitening_relative","worst_direct_whitening_row_relative","direct_atom_mass_relative")
    for label in weak_checks:
        require(0.<=gaussian[label]<=tol,f"{center_id}: failed {label}")
    require(gaussian["direct_reference_rows"]>0, f"{center_id}: no independent triangular inputs")
    require(set(tensor["candidates"])==set(names), f"{center_id}: missing or added arm")
    for name in names:
        case = tensor["candidates"][name]
        weight = vector(case["axis_k4_magnitudes"],(n,),f"{center_id}/{name} candidate mass")
        expected,_ = expected_model_mass(heads[name], np.asarray(baseline["center"]["theta"]),n)
        near(weight,expected,tol,f"{center_id}/{name}: frozen head")
        mdiag,norms = candidate_terms(weight,grams)
        mprojection = vector(case["projection_k4"],(24,),f"{center_id}/{name} projected model")
        near(mprojection,old["candidates"][name]["projection_k4"],tol,f"{center_id}/{name} unchanged projection")
        pd = float(np.dot(mprojection,mprojection))
        q = np.asarray([*norms[:2],pd,norms[2]])
        comp = [float(weight @ diax),float(weight @ mixax) if have_exact else None,
                float(mprojection @ projected4),float(-weight @ axis4)]
        rep = []
        retention = case["mixed_retention_history"]
        require(set(retention)==set(map(str,lock["coordinate_rule"]["retained_phase_atom_counts"])),
                f"{center_id}/{name}: retention levels differ")
        for limits in lock["coordinate_rule"]["retained_phase_atom_counts"]:
            proof = retention[str(limits)]
            interval = vector(proof["physical_contraction"],(2,),f"{center_id}/{name} mixed bound {limits}")
            require(0<=interval[0]<=interval[1],f"{center_id}/{name}: invalid omitted cross interval")
            need = endpoint_contrast(q[1],interval)
            scale = q[1]+2.*interval[1]
            near(proof["raw_squared_error_delta"],need,tol,f"{center_id}/{name} retained signed contrast",
                 scale=max(scale,np.finfo(float).tiny))
            expected_guard = outward_delta(need,tol*scale)
            asserted = vector(proof["guarded_delta"],(2,),f"{center_id}/{name} guarded mixed history")
            # Permit one ulp difference between algebraic replay and prior BLAS.
            assert_cover_span(asserted,expected_guard,f"{center_id}/{name} guarded interval")
            upto = min(limits,len(retained))
            trace = math.fsum(obs_cov)
            omitted = max(0.,h-math.fsum(retained[:upto]))+p["rounding_slack"]
            max_omitted_phase_squared = 2.*math.sqrt(retained[upto-1])*(1.+tol) if omitted else 0.
            cap_h = min(omitted,trace*max_omitted_phase_squared)
            keep_diag = vector(array[f"retained_{limits}_diagonal"],(d,),f"{center_id} retained diagonal {limits}")
            keep_total = vector(array[f"retained_{limits}_total_axis_cross"],(n,),f"{center_id} retained cross {limits}")
            partial_diag = float(keep_diag @ mdiag)
            partial_total = float(keep_total @ weight)
            partial_mixed = .5*(partial_total-partial_diag)
            require(partial_mixed>=-tol*(partial_total+partial_diag),f"{center_id}/{name}: negative mixed contraction")
            near(interval[0],max(0.,partial_mixed),tol,f"{center_id}/{name} retained measured mixed lower",
                 scale=max(partial_total+partial_diag,np.finfo(float).tiny))
            require(np.all(keep_diag>=0.) and np.all(keep_diag<=diag*(1+tol)),
                    f"{center_id}/{name}: retained diagonal outside all-source witness")
            top_pair = np.partition(mdiag,-2)[-2:]
            global_upper = .5*cap_h*math.sqrt(top_pair.prod())
            keep_variance = vector(array[f"retained_{limits}_covariance_diagonal"],(d,),
                                   f"{center_id} retained foreground variance {limits}")
            require(np.all(keep_variance>=0.) and np.all(keep_variance<=obs_cov*(1+tol)),
                    f"{center_id}/{name}: retained second moment outside full variance")
            residual_cov = np.maximum(0.,obs_cov-keep_variance)+tol*obs_cov
            aa = grams["axis_squared"] @ residual_cov
            bb = grams["axis_fourth"] @ residual_cov
            axis_remain = max_omitted_phase_squared*np.minimum(bb,aa*grams["axis_squared"].max(axis=1))
            diag_remain = float(mdiag @ np.maximum(0.,diag-keep_diag))
            local_upper = .5*max(0.,float(weight @ axis_remain)-diag_remain+tol*float(mdiag@diag))
            core_err = min(global_upper,local_upper)
            near(interval[1]-interval[0],core_err,tol,
                 f"{center_id}/{name} retained positive remainder bound",scale=max(scale,core_err,1e-300))
            if have_exact:
                allow = tol*max(scale,abs(comp[1]),np.finfo(float).tiny)
                require(interval[0]-allow<=comp[1]<=interval[1]+allow,
                        f"{center_id}/{name}: exact mixed value escapes prior guarded certificate")
        highest = str(max(lock["coordinate_rule"]["retained_phase_atom_counts"]))
        previous = retention[highest]["guarded_delta"]
        straddles = previous[0]<=0<=previous[1]
        mode = case["mixed_mode"]
        if have_exact:
            require(mode==("exact_fallback" if straddles else "exact_supersedes_certificate"),
                    f"{center_id}/{name}: near-zero fallback lineage disagrees")
        else:
            require(mode=="certified_nonnegative_phase_bound" and not straddles,
                    f"{center_id}/{name}: unresolved retained bound requires exact fallback")
        case_modes[name] = mode
        for j,family in enumerate(FAMILIES):
            actual = case[family]
            model_q = float(q[j])
            span = vector(actual["physical_contraction"],(2,),f"{center_id}/{name}/{family} bound")
            require(0<=span[0]<=span[1],f"{center_id}/{name}/{family}: invalid physical range")
            scale = max(model_q+2.*span[1], np.finfo(float).tiny)
            near(actual["model_norm_squared"],model_q,tol,f"{center_id}/{name}/{family} frozen model norm",
                 scale=scale)
            if comp[j] is not None:
                near(span,np.repeat(comp[j],2),tol,f"{center_id}/{name}/{family} positive contraction",
                     scale=scale)
            delta = endpoint_contrast(model_q,span)
            near(actual["raw_squared_error_delta"],delta,tol,f"{center_id}/{name}/{family} signed exact replay",
                 scale=scale)
            if family in ("full","direction"):
                stable = old["candidates"][name][family]["raw_squared_error_delta"]
                near(delta,stable,tol,f"{center_id}/{name}/{family} historical signed witness",scale=scale)
            # The archive explicitly appends independent implementation errors
            # separate from finite sums/subtractions. Here this scalar is the
            # minimum reconstruction guard, before that independent contribution.
            pad = tol*scale
            if family=="mixed" and have_exact:
                before_subtraction = .5*float(weight @ (totax+diax))
                near(actual["cross_positive_cancellation_scale"],before_subtraction,tol,
                     f"{center_id}/{name} mixed-cancellation absolute allowance")
                pad = tol*(model_q+2.*max(comp[j],before_subtraction))
                assert_cover_span(actual["guarded_delta"],outward_delta(delta,pad),
                                  f"{center_id}/{name} exact mixed near-zero guard")
            rep.append({"q":model_q,"cross":span.tolist(),"delta":delta.tolist(),
                        "minimum_guarded_interval":outward_delta(delta,pad).tolist()})
        output[name] = rep
    return output,case_modes,quality


def verify_native_reference(report, tensor, contracted, lock, arrays=None):
    """Check independent all-source action and, when present, positive coordinate sheet."""
    tol = lock["tolerance"]
    reference = report["reference"]
    value = tensor["physical"]["total_atom_mass"]
    scalar = reference["all_source_independent_H"]
    require(reference["triangular_reference_source_count"]==lock["source_count"] and
            reference["source_blocks"]==720, "Independent all-source H omitted a registered batch")
    near(scalar,value,tol,"independent source H relative consistency")
    near(scalar,reference["independent_H_by_four_phase"],tol,"independent explicit-phase H")
    for name in ("relative_native_factor_F","independent_factor_closure_relative_F",
                 "primary_factor_closure_relative_F","largest_analytic_vs_phase_batch_H_relative"):
        require(0.<=reference[name]<=tol,"Independent triangular closure exceeds frozen threshold: "+name)
    coordinate = reference.get("coordinates", report.get("reference_coordinates"))
    if coordinate is None:
        return None
    require(coordinate["diagonal_coordinate_count"]==lock["coordinate_counts"]["diagonal"]
            and coordinate["mixed_coordinate_count"]==lock["coordinate_counts"]["mixed"],
            "Independent finite-window coordinate sheet dropped original coordinates")
    near(coordinate["physical_fourth_double_trace_coordinate"],scalar,tol,
         "Independent H via explicit coordinate sheet")
    for name,arm in contracted.items():
        for j,family in enumerate(("diagonal","mixed")):
            item = coordinate["candidate"][name][family]
            x = arm[j]
            v,ref = item["physical_contraction"],x["cross"]
            require(v>=0,"Negative independent positive coordinate term")
            near(item["model_norm_squared"],x["q"],tol,"Independent ordered model contraction")
            if ref[0]==ref[1]:
                near(v,ref[0],tol,"Independent all-coordinate positive inner product")
            else:
                require(ref[0] <= v <= ref[1], "Independent exact mixed value escapes retained interval")
            true = math.fsum((item["model_norm_squared"],-2.*v))
            near(item["signed_squared_error_delta"],true,tol,"Independent signed coordinate loss",
                 scale=item["model_norm_squared"]+2.*v)
    return coordinate


def verify_repaired_archive(directory, old, config, registry, archived, axes, heads, lock):
    """Replay numerical receipts by exact archive IDs, preserving any missing denominator."""
    grams = static_grams(axes)
    names = [f"{arm}-{seed}" for arm in lock["arms"] for seed in lock["seeds"]]
    primary = [f"B-{seed}" for seed in lock["seeds"]]
    groups, missing, results, modes = {},[],[],{}
    exact_provenance = True
    for row in old:
        n = row["center"]["ordinal"]
        keys = [directory/f"center-{n:03d}.json", directory/f"center-{n:03d}.npz"]
        if not all(k.exists() for k in keys):
            missing.append(row["center"]["id"])
            continue
        report = read(keys[0])
        require(report["center"]==row["center"] and report["witness_sha256"]==digest(keys[1]),
                f"Changed original row or numerical witness at a-{n:03d}")
        require(report["protocol_sha256"]==digest(REPAIR) and
                report["registry_sha256"]==digest(ROOT_A/"development-a-registry.json"),
                f"Wrong newly archived protocol/roster at a-{n:03d}")
        frozen_source = lock["pinned_sha256"]["results/research/route-b/v193-step063/source-bank.json"]
        exact_provenance = exact_provenance and report["source_bank_sha256"]==frozen_source
        require(exact_provenance, "A bridge-bank run cannot satisfy frozen physical source custody")
        with np.load(keys[1],allow_pickle=False) as arrays:
            candidate,mode,check = verify_core_tensor(report,arrays,row,lock,names,axes,grams,heads)
            reference = verify_native_reference(report,report["tensor"],candidate,lock,arrays)
        coordinate_scope = reference is not None
        layer_endpoint = {}
        for name, terms in candidate.items():
            combined = []
            for j, family in enumerate(FAMILIES):
                minimum = terms[j]["minimum_guarded_interval"]
                if j<2 and coordinate_scope:
                    final = report["guarded_coordinates"][name][family]
                    q = terms[j]["q"]
                    c = terms[j]["cross"][0]
                    q_ref = reference["candidate"][name][family]["model_norm_squared"]
                    c_ref = reference["candidate"][name][family]["physical_contraction"]
                    minimum = outward_delta((q-2*c, q-2*c),
                                             max(abs(q-q_ref)+2.*abs(c-c_ref),0.))
                    assert_cover_span(final["guarded_interval"],minimum,"Independent exact interval")
                    assert_cover_span(final["guarded_interval"],terms[j]["minimum_guarded_interval"],
                                      "Positive term finite arithmetic interval")
                    minimum = final["guarded_interval"]
                    wanted = "positive" if minimum[0]>0. else "negative" if minimum[1]<0. else "unresolved"
                    require(wanted==final["sign"], "Incorrect exact interval sign")
                    require(final["fallback_used"] == (j==1 and mode[name]=="exact_fallback"),
                            "Coordinate exact fallback record changed")
                combined.append(minimum)
            layer_endpoint[name]=combined
        results.append([layer_endpoint[name] for name in primary])
        groups[row["center"]["id"]] = {
            "independent_coordinate_sheet":coordinate_scope,
            "coordinate_scope":check,
            "probe_and_tensors_unchanged":True,
            "mixed_modes":mode,
        }
        for flag in mode.values():
            modes[flag]=modes.get(flag,0)+1
    ready = bool(not missing and len(results)==lock["center_count"] and exact_provenance and
                 all(row["independent_coordinate_sheet"] for row in groups.values()))
    scales = archived["inference_scales_development_only"][WINDOW]["positive_upper_scale_used"]
    return {
        "new_frozen_physical_repair_receipts_verified_count":len(groups),
        "physical_numeric_repair_accepted":ready,
        "pointwise_checked":groups,
        "missing_repair_centers":missing,
        "mixed_modes":modes,
        "repaired_outward_numeric_sign_counts":outcome_counts(results) if not missing else None,
        "repaired_four_eight_development_only":aggregate_four_eight(results,registry,4740,scales,archived)
                                                    if not missing else None,
    }


def replay_nonphysical_controls():
    """Exercise signed and omitted-bound arithmetic without any random stream."""
    tol = 1e-10
    q = 2.
    center, zero_case = exact_guarded_delta(q,1.,1.,tol,tol*q,tol)
    require(center == 0. and zero_case[0]<0<zero_case[1], "Cancelling endpoint was forced to zero")
    center, positive_case = exact_guarded_delta(q, .5, .5+tol*.2, tol, tol*q,tol*.5)
    require(center>0 and positive_case[0]>0, "Robust positive endpoint incorrectly withheld")
    center, negative_case = exact_guarded_delta(q, 1.5, 1.5-tol*.4,tol,tol*q,tol*1.5)
    require(center<0 and negative_case[1]<0, "Robust negative endpoint incorrectly withheld")
    rejected = []
    for mode, before, after in (
        ("guarded_retained",None,[-1e-10,0.]),
        ("exact_all_source_fallback",[2e-10,1e-9],[-1e-10,1e-10]),
        ("unresolved_exact",[-1e-10,1e-10],[2e-10,1e-9]),
    ):
        try:
            verify_mode(mode,before,after,"mixed","known answer")
        except ValueError:
            rejected.append(mode)
    require(len(rejected)==3,"Near-zero fallback can be skipped")
    # Deterministic positive normalized fourth atoms with exact full mixed truth.
    k = np.arange(1.,41.).reshape(8,5)
    w, u = np.cos(k)**2, np.sin(k)**2
    w, u = w / w.sum(axis=1,keepdims=True), u / u.sum(axis=1,keepdims=True)
    mass = np.arange(1.,9.)*.03
    c = np.linspace(.3,.8,8)
    M, O = (w.T*c)@w,(u.T*mass)@u
    i,j = np.triu_indices(5,1)
    mixedwise = float(np.dot(M[i,j],O[i,j]))
    diagonal = float(np.dot(M.diagonal(), O.diagonal()))
    diag_cap,mix_cap = omission_error_ceiling(M.diagonal(),float(np.dot(M[i,j],M[i,j])),
                                             float(mass.sum()))
    require(diagonal<=diag_cap and mixedwise<=mix_cap, "Independent omission arithmetic bound failed")
    return {
        "negative_guarded_range":negative_case.tolist(),
        "positive_guarded_range":positive_case.tolist(),
        "zero_guarded_range_stays_inconclusive":zero_case.tolist(),
        "forbidden_fallback_paths_rejected":rejected,
        "omission_reference":{"diagonal":[diagonal,diag_cap],"mixed":[mixedwise,mix_cap]},
        "uses_rng":False,
    }


def replay_source_manifest(cfg, replacement_root, authenticate_bytes=False):
    """Prove why a regenerated bank is ineligible before evaluating it."""
    origin = Path("results/research/route-b/v193-step063/source-bank.json")
    previous, new = read(origin), read(replacement_root/"source-bank.json")
    fixed = ("source_count","source_ids_sha256","source_ids_file","phase_epoch_tcb_s",
             "matrix_dimension","frequency_bins","protocol_sha256","script_sha256","physical_parent_sha256")
    mismatch = [key for key in fixed if previous[key]!=new[key]]
    drift = {}
    for family in ("coefficient_files","moments"):
        lookup = {r["file"]:r for r in previous[family]}
        current = {r["file"]:r for r in new[family]}
        require(len(lookup)==len(previous[family]) and len(current)==len(new[family]),"Duplicate source filenames")
        absent = sorted(set(lookup)-set(current))
        extra = sorted(set(current)-set(lookup))
        bad = sorted(key for key in lookup.keys() & current.keys() if lookup[key]!=current[key])
        if authenticate_bytes:
            actual = {key:digest(replacement_root/key) for key in sorted(current)}
            require(all(current[key]["sha256"]==val for key,val in actual.items()),
                    "Generated source manifest fails to describe local bytes")
        drift[family] = {"expected":len(lookup),"generated":len(current),
                         "missing":absent,"extra":extra,"mismatched":bad}
    eligible = not mismatch and all(not (section["missing"] or section["extra"] or section["mismatched"])
                                   for section in drift.values())
    if authenticate_bytes:
        key = new["source_ids_file"]["file"]
        require(digest(replacement_root/key)==new["source_ids_file"]["sha256"],"Generated source IDs not authenticated")
    return {
        "pinned_source_manifest_sha256":cfg["pinned_sha256"][str(origin)],
        "generated_source_manifest_sha256":digest(replacement_root/"source-bank.json"),
        "different_identity_fields":mismatch,
        "mismatches":drift,
        "actual_generated_bytes_authenticated":authenticate_bytes,
        "bytewise_frozen_source_bank_eligible":eligible,
        "generated_closure_witness":new["moment_witness"],
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--regenerated-source-bank", type=Path)
    cli.add_argument("--repair-receipt-dir", type=Path)
    cli.add_argument("--authenticate-generated-bytes", action="store_true")
    args = cli.parse_args()
    config, registry, archive, axes, heads, source_count = frozen_setup()
    old = original_receipts(registry)
    lock = pinned_repair(config, registry, old)
    report = populate_baseline(config, registry, archive, old)
    report["synthetic_signed_guard_and_fallback"] = replay_nonphysical_controls()
    if args.regenerated_source_bank:
        report["source_input_audit"] = replay_source_manifest(lock,args.regenerated_source_bank,
                                                            args.authenticate_generated_bytes)
    report.update({
        "schema":"tdcii-v193-065a-numerical-repair-independent-v1",
        "formal_scientific_gate_passed":False,
        "historical_source_population_verified_count":len(old),
        "new_frozen_physical_repair_receipts_verified_count":0,
        "physical_numeric_repair_accepted":False,
        "repair_protocol_sha256":digest(REPAIR),
        "bootstrap_deterministic_no_random_stream":True,
        "center_count":len(old),
        "source_count":source_count,
        "historical_protocol_sha256":digest(BASELINE),
        "historical_registry_sha256":digest(ROOT_A/"development-a-registry.json"),
        "independent_verifier_sha256":digest(Path(__file__)),
        "environment":{"platform":platform.platform(),"numpy":np.__version__},
        "legacy_sampling":config["legacy_sampling"],
    })
    if args.repair_receipt_dir:
        require(args.repair_receipt_dir.is_dir(), "Missing numerical repair receipt directory")
        report.update(verify_repaired_archive(args.repair_receipt_dir,old,config,registry,archive,axes,heads,lock))
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
