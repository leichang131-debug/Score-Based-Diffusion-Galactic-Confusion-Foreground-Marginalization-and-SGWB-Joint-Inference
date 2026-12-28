#!/usr/bin/env python3
"""Validate all seven foreground planes against source factors and archived actions."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
from scipy.linalg.blas import dsyrk


BASE = Path("results/research/route-b")
ARCHIVE = BASE/"v193-step063/source-bank.json"
RECOVERY = BASE/"v193-step065a-numerical-repair/source-recovery/recovery-inventory.json"
ACTIONS = BASE/"v193-step0602/population-forward/streamed-actions.npz"
ALTERNATE_ACTIONS = BASE/"v193-step0602/population-retarded/streamed-actions.npz"
PROTOCOL = Path("configs/research/route-b/v193-step065a/rebuilt-equivalence.json")
RECOVERED = Path("data/processed/tdcii/v193-065a-original-source-recovery")
FIELDS = ("columns", "source_rows", "source_ids", "cosine", "sine")
ROW_BLOCK = 96
U = np.finfo(np.float64).eps/2


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def load_json(path):
    return json.loads(path.read_text())


def load_npz(path, fields):
    with np.load(path, allow_pickle=False) as handle:
        return {key: handle[key] for key in fields}


def unique_file_map(rows):
    files = {row["file"]: row for row in rows}
    require(len(files)==len(rows), "Duplicate manifest files")
    return files


def rel(actual, target):
    norm = float(np.linalg.norm(target))
    err = float(np.linalg.norm(actual-target))
    require(norm>0. or err==0., "A zero archived reference changed")
    return err/norm if norm else 0.


def nonzero_relative_max(actual, target):
    err = np.abs(actual-target)
    nonzero = target != 0.
    require(np.all(err[~nonzero]==0.), "A structural-zero diagonal coordinate changed")
    return float(np.max(err[nonzero]/np.abs(target[nonzero]), initial=0.))


def describe_diagonal_deviations(actual,target,tolerance,bins):
    """Quantify failing coordinates without dropping the faintest nonzero ones."""
    err=np.abs(actual-target)
    ratio=np.divide(err,np.abs(target),out=np.zeros_like(err),where=target!=0.)
    failing=np.flatnonzero(ratio>tolerance)
    denominator=float(np.max(np.abs(target)))
    worst=int(np.argmax(ratio))
    day_width=len(bins)*6
    return {"count_over_threshold":len(failing),
            "worst_packed_coordinate_zero_based":worst,
            "worst_day_zero_based":worst//day_width,
            "worst_fft_bin":int(bins[(worst%day_width)//6]),
            "worst_positive_relative_error":float(ratio[worst]),
            "worst_reference_variance":float(target[worst]),
            "worst_reference_variance_fraction_of_band_max":float(abs(target[worst])/denominator),
            "largest_failing_variance_fraction_of_band_max":float(np.max(abs(target[failing]),initial=0.)/denominator),
            "unique_failing_fft_bins":np.unique(bins[(failing%day_width)//6]).tolist()}


def accumulate(cosine, sine):
    """Independent real Gram from stacked phase factors and a blocked DSYRK."""
    width = cosine.shape[1]
    lower = np.zeros((width,width), order="F")
    steps = 0
    for start in range(0,len(cosine),ROW_BLOCK):
        stop = start+ROW_BLOCK
        a = np.concatenate((cosine[start:stop],sine[start:stop]),axis=0)
        lower = dsyrk(.5,a,c=lower,beta=1.,trans=1,lower=1,overwrite_c=1)
        steps += 1
    return lower + np.tril(lower,-1).T, steps


def outward_psd_bound(matrix, independent, phase_count):
    """Norm bound on negative eigenvalues relative to exact decoded-input Gram.

    Positivity holds for the exact sum of phase Gram terms. Conditional on the
    ordinary FP64 product/sum error model (no overflow or gradual underflow in
    active terms), the absolute-product matrix has Frobenius norm bounded by
    the exact Gram trace. Count both operands per scalar dot and overcount the
    independent row-block and cross-batch additions.
    """
    operations = 4*ROW_BLOCK + 3*phase_count + 32
    g = operations*U/(1-operations*U)
    trace = float(np.trace(independent))
    distance = float(np.linalg.norm(matrix-independent))
    envelope = (trace*g/(1-g) + distance*(1+g))*(1+g)
    return float(np.nextafter(envelope,np.inf)), operations


def check_geometry(c, s, cols, source_rows, source_ids, expected, roster, dim):
    vectors=(cols,source_rows,source_ids)
    require(all(x.ndim==1 and x.dtype.kind in "iu" for x in vectors)
            and len(source_rows)==len(source_ids)==expected["count"]
            and len(np.unique(source_rows))==len(source_rows)
            and len(np.unique(cols))==len(cols)
            and np.all((source_rows>=0)&(source_rows<len(roster)))
            and np.all((cols>=0)&(cols<dim))
            and np.array_equal(roster[source_rows],source_ids),
            "Changed sparse layout, source rows, or ID order in "+expected["file"])
    require(c.dtype==s.dtype==np.float64 and c.shape==s.shape==(len(source_rows),len(cols))
            and np.isfinite(c).all() and np.isfinite(s).all(),
            "Changed source quadratures in "+expected["file"])


def compare_history(matrix, independent, hist, band):
    indices = hist["projection"]
    target = hist["moments_by_band"][band]
    actions = hist["probes"]@matrix
    diagonal = hist["diagonal_by_band"][band]
    mini = hist["raw_projected_covariance"][band]
    return {
        "archived_action_each_probe_relative": [rel(x,y) for x,y in zip(actions,target,strict=True)],
        "archived_diagonal_relative": rel(matrix.diagonal(),diagonal),
        "archived_diagonal_positive_coordinate_max_relative": nonzero_relative_max(matrix.diagonal(),diagonal),
        "archived_60d_covariance_relative": rel(matrix[np.ix_(indices,indices)],mini),
        "independent_action_each_probe_relative": [rel(x,y) for x,y in zip(
            hist["probes"]@independent,target,strict=True)],
        "independent_diagonal_relative": rel(independent.diagonal(),diagonal),
        "independent_diagonal_positive_coordinate_max_relative": nonzero_relative_max(
            independent.diagonal(),diagonal),
        "independent_60d_covariance_relative": rel(independent[np.ix_(indices,indices)],mini),
    }


def verify(args):
    elapsed = perf_counter()
    cfg = load_json(args.protocol)
    require(cfg["schema"]=="tdcii-v193-step065a-rebuilt-equivalence-v1"
            and cfg["new_observation_draws"]==0 and not cfg["held_out_physical_confirmation_opened"],
            "Wrong protocol or experimental scope")
    require(cfg["acceptance"]["total_relative"]==1e-10,"Original tolerance changed")
    tol = cfg["acceptance"]["total_relative"]
    for item in (ARCHIVE,RECOVERY,ACTIONS,ALTERNATE_ACTIONS):
        require(digest(item)==cfg["pinned_files"][item.as_posix()],"Pinned artifact changed: "+str(item))
    original = load_json(ARCHIVE)
    expected = unique_file_map(original["coefficient_files"])
    old_inventory = load_json(RECOVERY)["verified_payloads"]
    matching = {x["file"] for x in old_inventory["coefficient_files"]["files"] if x["recovered"]}
    missing = set(expected) - matching
    dim = original["matrix_dimension"]
    fid = original["source_ids_file"]
    require(digest(args.bank/fid["file"])==fid["sha256"],"Original source ID SHA required")
    roster = np.load(args.bank/fid["file"],allow_pickle=False)
    require(len(roster)==len(np.unique(roster))==original["source_count"]
            ==cfg["freeze_inputs"]["original_source_total"],"Changed source denominator")
    require(dim==4740 and len(expected)==720 and len(missing)==114 and len(matching)==606,
            "Frozen bank chart metadata changed")
    artifacts = load_json(args.coefficient_manifest) if args.coefficient_manifest else None
    if artifacts is not None:
        if "protocol_sha256" in artifacts:
            require(artifacts["protocol_sha256"]==digest(args.protocol),"Wrong coefficient escrow protocol")
        hashes = unique_file_map(artifacts["coefficient_files"])
        require(set(hashes) in (set(expected),missing),"Coefficient receipt denominator differs")
    else:
        hashes = {}
    phases = tuple(x for x in FIELDS if x not in ("cosine","sine"))
    hist_keys = ("probes","projection","bins","source_band_indices","source_count_per_band",
                 "moments_by_band","diagonal_by_band","raw_projected_covariance")
    hist = load_npz(ACTIONS,hist_keys)
    alt = load_npz(ALTERNATE_ACTIONS,hist_keys)
    require(np.array_equal(hist["bins"],original["frequency_bins"]) and len(hist["projection"])==60,
            "Historical coordinate layout differs")
    require(np.array_equal(alt["probes"],hist["probes"]) and
            np.array_equal(alt["projection"],hist["projection"]) and
            np.array_equal(alt["bins"],hist["bins"]),"Archived operator probes differ")
    required_planes = cfg["freeze_inputs"]["original_planes_mandatory"]
    rebuilt_planes = args.planes_out
    if rebuilt_planes:
        rebuilt_planes.mkdir(parents=True,exist_ok=False)
    seen = np.zeros(len(roster),dtype=bool)
    counts = Counter()
    reported = []
    bound_rows = []
    for band, item in enumerate(original["moments"]):
        require(item["band_index"]==band and item["catalogue_band_index"]==hist["source_band_indices"][band],
                "Band order differs from archived actions")
        canonical = np.zeros((dim,dim))
        independent = np.zeros_like(canonical)
        row_blocks = 0
        for name, rec in expected.items():
            if rec["band_index"]!=band:
                continue
            payload = args.bank/name
            content_hash = digest(payload)
            if name in matching:
                require(content_hash==rec["sha256"],"Changed recovered coefficient: "+name)
            if name in hashes:
                require(content_hash==hashes[name]["sha256"],"Changed sealed coefficient: "+name)
            bound_rows.append({"file":name,"sha256":content_hash,
                               "archive_sha_matches":content_hash==rec["sha256"]})
            batch = load_npz(payload,FIELDS)
            (cols, rows, ids) = (batch[x] for x in phases)
            c,s = (batch[x] for x in ("cosine","sine"))
            check_geometry(c,s,cols,rows,ids,rec,roster,dim)
            require(not seen[rows].any(),"Repeated original source row in "+name)
            seen[rows]=True
            counts[band] += len(rows)
            target = np.ix_(cols,cols)
            canonical[target] += (c.T@c+s.T@s)*.5
            alternate,steps=accumulate(c,s)
            independent[target] += alternate
            row_blocks += steps
        require(counts[band]==hist["source_count_per_band"][band],"Changed historical per-band source count")
        filename = item["file"]
        plane = args.recovered/filename if band in required_planes else None
        if plane:
            require(digest(plane)==item["sha256"],"Changed restored covariance plane: "+filename)
            stored = np.load(plane,allow_pickle=False)
            require(stored.shape==(dim,dim) and stored.dtype==np.float64,"Restored covariance plane dimensions differ")
            matrix = stored
        else:
            matrix = canonical
        norm = float(np.linalg.norm(matrix))
        symmetry = rel(matrix.T,matrix)
        require(np.isfinite(matrix).all() and np.all(matrix.diagonal()>=0.) and norm>0., "Invalid physical Gram")
        psd_error, counted = outward_psd_bound(matrix,independent,row_blocks)
        historic = compare_history(matrix,independent,hist,band)
        extra = compare_history(matrix,independent,alt,band)
        metrics = {
            "symmetry_relative_frobenius":symmetry,
            "psd_roundoff_negative_eigenvalue_upper_relative_frobenius":psd_error/norm,
            "canonical_to_independent_relative_frobenius":rel(canonical,independent),
            "selected_to_canonical_relative_frobenius":rel(matrix,canonical),
            "selected_to_independent_relative_frobenius":rel(matrix,independent),
        }
        estimates = [e for v in historic.values() for e in (v if isinstance(v,list) else [v])]
        passed = max(*estimates,*metrics.values()) <= tol
        if rebuilt_planes:
            dst = rebuilt_planes/filename
            if plane:
                shutil.copyfile(plane,dst)
            else:
                with dst.open("xb") as dst_handle:
                    np.save(dst_handle,matrix,allow_pickle=False)
            dst_hash = digest(dst)
            if plane:
                require(dst_hash==item["sha256"],"Copied restored plane SHA changed")
        else:
            dst_hash = digest(plane) if plane else None
        reported.append({"band_index":band,"file":filename,"coefficient_sources":counts[band],
                         "retained_original_plane_sha":bool(plane),"output_sha256":dst_hash,
                         "archived_plane_sha256":item["sha256"],"metrics":metrics,
                         "archive_forward_anchor_errors":historic,
                         "archive_retarded_anchor_diagnostic_only":extra,
                         "trace":float(np.trace(matrix)),"plane_frobenius_norm":norm,
                         "psd_certified_lower_eigenvalue_under_roundoff_model":-psd_error,
                         "psd_rounded_operation_path_bound":counted,
                         "independent_row_blocks":row_blocks,"passed":passed})
    require(seen.all(),"Incomplete coefficient source traversal")
    return {"schema":"tdcii-v193-step065a-rebuilt-band-verification-v1","protocol_sha256":digest(args.protocol),
            "source_id_sha256":fid["sha256"],"candidate":args.bank.name,"verified_source_count":int(seen.sum()),
            "verified_coefficient_count":len(bound_rows),
            "input_coefficient_manifest_sha256":digest(args.coefficient_manifest) if artifacts is not None else None,
            "sealed_coefficient_bindings":bound_rows,
            "coefficient_identity_and_manifest_families":"606 bytes exact; reconstructed files must match producer receipt when supplied",
            "all_seven_band_metrics_pass":len(reported)==7 and all(x["passed"] for x in reported),
            "interbank_comparison_performed":False,
            "historical_forward_anchors_sha256":digest(ACTIONS),
            "historical_retarded_anchors_sha256":digest(ALTERNATE_ACTIONS),
            "arithmetic_paths":"Original batch GEMM and independent 96-row concatenated phase DSYRK",
            "positive_reference_metric_threshold":tol,"bands":reported,"runtime_seconds":perf_counter()-elapsed,
            "original_source_sha_gate_changed":False,"new_observation_draws":0,"sealed_streams":cfg["sealed_streams"],
            "held_out_physical_confirmation_opened":False,"legacy_sampling":cfg["legacy_sampling"]}


def compare_rebuilt_banks(left_dir,right_dir,left_receipt,right_receipt,protocol):
    """Compare selected planes after both originating receipts are bound."""
    cfg=load_json(protocol)
    tol=cfg["acceptance"]["total_relative"]
    require(tol==1e-10,"Frozen tolerance changed")
    manifest=load_json(ARCHIVE)
    require(digest(ARCHIVE)==cfg["pinned_files"][ARCHIVE.as_posix()],"Frozen manifest changed")
    left,right=load_json(left_receipt),load_json(right_receipt)
    for report in (left,right):
        require(report["protocol_sha256"]==digest(protocol) and report["verified_source_count"]==218547
                and report["verified_coefficient_count"]==720 and len(report["bands"])==7,
                "Wrong or incomplete source-bank receipt")
    require(digest(ACTIONS)==cfg["pinned_files"][ACTIONS.as_posix()],"Frozen diagonal anchor changed")
    hist=load_npz(ACTIONS,("diagonal_by_band","bins"))
    rows=[]
    for m,a,b in zip(manifest["moments"],left["bands"],right["bands"],strict=True):
        filename=m["file"]
        require(a["file"]==b["file"]==filename,"Covariance file names changed")
        first,second=left_dir/filename,right_dir/filename
        require(digest(first)==a["output_sha256"] and digest(second)==b["output_sha256"],
                "Candidate plane bytes changed after band validation")
        mat_a=np.load(first,allow_pickle=False)
        mat_b=np.load(second,allow_pickle=False)
        frobenius=rel(mat_a,mat_b)
        diagonal=nonzero_relative_max(mat_a.diagonal(),mat_b.diagonal())
        rows.append({"band_index":m["band_index"],"left_to_right_relative_frobenius":frobenius,
                     "left_to_right_positive_diagonal_max_relative":diagonal,
                     "left_plane_sha256":a["output_sha256"],"right_plane_sha256":b["output_sha256"],
                     "original_sha_matches_both":a["output_sha256"]==b["output_sha256"]==m["sha256"],
                     "path_a_vs_archive_coordinate_diagnostics":describe_diagonal_deviations(
                         mat_a.diagonal(),hist["diagonal_by_band"][m["band_index"]],tol,hist["bins"]),
                     "path_b_vs_archive_coordinate_diagnostics":describe_diagonal_deviations(
                         mat_b.diagonal(),hist["diagonal_by_band"][m["band_index"]],tol,hist["bins"]),
                     "comparison_passed":max(frobenius,diagonal)<=tol})
    result=left["all_seven_band_metrics_pass"] and right["all_seven_band_metrics_pass"] and all(
        x["comparison_passed"] for x in rows)
    return {"schema":"tdcii-v193-step065a-rebuilt-band-pair-v1","protocol_sha256":digest(protocol),
            "left_receipt_sha256":digest(left_receipt),"right_receipt_sha256":digest(right_receipt),
            "all_seven_rebuilt_band_pairs_pass":result,"tolerance":tol,"bands":rows,
            "relative_covariance_comparison_alone_certifies_white_endpoints":False,
            "original_source_sha_gate_changed":False,"new_observation_draws":0,
            "sealed_streams":cfg["sealed_streams"],"legacy_sampling":cfg["legacy_sampling"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank",type=Path)
    p.add_argument("--compare-banks",type=Path,nargs=2,
                   metavar=("LEFT_PLANES","RIGHT_PLANES"))
    p.add_argument("--bank-receipts",type=Path,nargs=2,metavar=("LEFT_RECEIPT","RIGHT_RECEIPT"))
    p.add_argument("--recovered",type=Path,default=RECOVERED)
    p.add_argument("--protocol",type=Path,default=PROTOCOL)
    p.add_argument("--coefficient-manifest",type=Path)
    p.add_argument("--planes-out",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    require(not args.out.exists(),"Choose a new covariance receipt")
    if args.compare_banks:
        require(args.bank is None and args.bank_receipts and not args.planes_out,
                "Pair verification requires two receipts and no new plane outputs")
        receipt = compare_rebuilt_banks(*args.compare_banks,*args.bank_receipts,args.protocol)
    else:
        require(args.bank is not None,"Supply a complete coefficient bank")
        receipt = verify(args)
    with args.out.open("x") as handle:
        json.dump(receipt,handle,indent=2,allow_nan=False)
        handle.write("\n")
    if args.compare_banks:
        print("All seven rebuilt band pairs pass:",receipt["all_seven_rebuilt_band_pairs_pass"],flush=True)
    else:
        print(f"{args.bank.name}: {sum(x['passed'] for x in receipt['bands'])}/7 bands pass",flush=True)


if __name__=="__main__":
    main()
