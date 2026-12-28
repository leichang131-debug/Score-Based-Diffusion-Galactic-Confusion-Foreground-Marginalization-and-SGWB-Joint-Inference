#!/usr/bin/env python3
"""Replay the frozen 06.5a numerical repair on the authenticated source bank."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tdcii_v193_step065_direct import direct_tensor
from tdcii_v193_step065_physical import prepare_center, prepare_context, walk_sources
from tdcii_v193_step065_reference import NativeReference
from verify_tdcii_065a_numerical_repair import (
    BASELINE, ROOT_A, digest, frozen_setup, original_receipts, pinned_repair,
    read, replay_source_manifest, require, static_grams, verify_core_tensor, verify_native_reference,
)


def emit(path, value):
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def check_difference(actual, reference, tolerance, label, *, scale=None):
    denominator = abs(reference) if scale is None else scale
    error = abs(actual-reference)
    require(error <= tolerance*max(denominator, np.finfo(float).tiny),
            f"{label}: {error:.6g} on positive scale {denominator:.6g}")
    return error/max(denominator, np.finfo(float).tiny)


def guarded_coordinates(tensor, reference, tolerance):
    candidates = {}
    largest = 0.
    for name, result in tensor["candidates"].items():
        terms = {}
        for endpoint in ("diagonal", "mixed"):
            candidate = result[endpoint]
            comparison = reference["candidate"][name][endpoint]
            q = candidate["model_norm_squared"]
            c = candidate["physical_contraction"][0]
            q_ref = comparison["model_norm_squared"]
            c_ref = comparison["physical_contraction"]
            label = f"{name}/{endpoint}"
            largest = max(largest, check_difference(q, q_ref, tolerance, label+" q"),
                          check_difference(c, c_ref, tolerance, label+" cross"))
            c_scale = max(c, c_ref, candidate.get("cross_positive_cancellation_scale", 0.))
            scale = max(q, q_ref) + 2.*c_scale
            residual = abs(q-q_ref) + 2.*abs(c-c_ref)
            guard = tolerance*scale + residual
            contrast = q - 2.*c
            interval = [float(np.nextafter(contrast-guard,-np.inf)),
                        float(np.nextafter(contrast+guard,np.inf))]
            sign = ("positive" if interval[0]>0. else
                    "negative" if interval[1]<0. else "unresolved")
            retained_bound = result["mixed_retention_history"]["4096"]["guarded_delta"] if endpoint=="mixed" else None
            fallback = retained_bound is not None and retained_bound[0]<=0.<=retained_bound[1]
            terms[endpoint] = {"model_norm_squared":q,"physical_contraction":c,
                               "independent_model_norm_squared":q_ref,
                               "independent_physical_contraction":c_ref,
                               "delta":contrast,"positive_scale":scale,
                               "algorithm_disagreement_bound":residual,
                               "guarded_interval":interval,"sign":sign,
                               "tightened_retained_interval":retained_bound,
                               "fallback_used":fallback}
        candidates[name] = terms
    return candidates, largest


def center_repair(context, row, old, lock, axes, heads):
    which = "f395-0"
    center = prepare_center(context, row)
    factor = center.factors[which]
    arms = center.arms[which]
    names = list(arms)
    masses = np.stack([-arms[name].fourth_atoms()[1] for name in names])
    require(all(np.array_equal(arm.fourth_atoms()[0],axes) for arm in arms.values()),
            "Frozen model directions changed")
    reference = NativeReference(center.dense, factor, coordinates=True)

    def batches():
        for _, _, col, _, c, s in walk_sources(context,center.foreground_weights):
            reference.add(col,c,s)
            yield col,c,s

    result = direct_tensor(factor,batches,axes,masses,context.independent[which],
                           candidate_names=names)
    tensor, arrays = (result[key] for key in ("tensor","certificate"))
    positive_coordinates = reference.coordinate_summary(axes,masses,names)
    second = reference.finish()
    h = tensor["physical"]["total_atom_mass"]
    old_h = old["tensor"]["physical"]["total_atom_mass"]
    tol = lock["tolerance"]
    native_h = second["all_source_independent_H"]
    denominator = lock["coordinate_counts"]
    require(second["triangular_reference_source_count"]==lock["source_count"]
            and second["source_blocks"]==len(arrays["batch_H"])
            and denominator["diagonal"]==positive_coordinates["diagonal_coordinate_count"]
            and denominator["mixed"]==positive_coordinates["mixed_coordinate_count"],
            "Independent source or coordinate denominator changed")
    check_difference(h,native_h,tol,"Independent all-source H")
    check_difference(h,old_h,tol,"Archived all-source H")
    check_difference(native_h,positive_coordinates["physical_fourth_double_trace_coordinate"],
                     tol,"Trace of all triangular coordinate entries")
    contracts, _, _ = verify_core_tensor(result,arrays,old,lock,names,axes,static_grams(axes),heads)
    verify_native_reference({"reference":second,"reference_coordinates":positive_coordinates},tensor,contracts,lock)
    coordinate, greatest = guarded_coordinates(tensor,positive_coordinates,tol)
    # Check the independent diagonal vector itself before reducing it to the six model contractions.
    diagonal = arrays["physical_diagonal"]
    reference_diagonal = reference.coordinate_upper.diagonal()
    diagonal_error = np.abs(diagonal-reference_diagonal)
    scale = np.maximum(np.maximum(diagonal,reference_diagonal),np.finfo(float).tiny)
    require(np.all(diagonal_error<=tol*scale), "A native diagonal coordinate exceeds the numeric gate")
    receipt = {"center":row,"tensor":tensor,"reference":second,
               "reference_coordinates":positive_coordinates,
               "guarded_coordinates":coordinate,"largest_positive_term_relative_error":greatest,
               "legacy_tensor_h":old_h,"legacy_H_relative_error":abs(h-old_h)/old_h,
               "independent_H_relative_error":abs(h-native_h)/native_h,
               "protocol_sha256":digest(BASELINE.with_name("numerical-repair.json")),
               "registry_sha256":digest(ROOT_A/"development-a-registry.json"),
               "source_bank_sha256":digest(context.source_dir/"source-bank.json"),
               "new_observation_draws":0,"scientific_gate_evaluated":False,
               "sealed_streams":lock["sealed_streams"],"legacy_sampling":lock["legacy_sampling"]}
    arrays["reference_physical_diagonal"] = reference_diagonal.copy()
    return receipt, arrays


@contextmanager
def canonical_source_view(directory, expected_sha):
    """Present the immutable metadata only after caller verifies all local bytes."""
    directory = directory.resolve()
    source_manifest = directory/"source-bank.json"
    if digest(source_manifest)==expected_sha:
        yield directory
        return
    archived = ROOT_A.parent/"v193-step063/source-bank.json"
    require(digest(archived)==expected_sha, "Archived source manifest changed")
    manifest = read(archived)
    records = [manifest["source_ids_file"], *manifest["moments"], *manifest["coefficient_files"]]
    with TemporaryDirectory(prefix="tdcii-065a-verified-input-") as temporary:
        view = Path(temporary)
        (view/"source-bank.json").write_bytes(archived.read_bytes())
        for item in records:
            name = Path(item["file"])
            require(not name.is_absolute() and ".." not in name.parts, "Invalid archived source path")
            (view/name).parent.mkdir(parents=True,exist_ok=True)
            (view/name).symlink_to(directory/name)
        yield view


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source-bank",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--center",type=int,nargs="+")
    cli.add_argument("--coefficient-cache",type=Path)
    args = cli.parse_args()
    config, registry, _, axes, heads, _ = frozen_setup()
    old = original_receipts(registry)
    lock = pinned_repair(config,registry,old)
    custody = replay_source_manifest(lock,args.source_bank,authenticate_bytes=True)
    require(custody["bytewise_frozen_source_bank_eligible"],
            "Input refused: reconstructed assets differ from the pinned archive")
    ordinals = range(len(old)) if args.center is None else args.center
    if len(set(ordinals))!=len(ordinals) or any(i<0 or i>=len(old) for i in ordinals):
        cli.error("Center ordinals must be unique registered indices")
    with canonical_source_view(args.source_bank,custody["pinned_source_manifest_sha256"]) as source:
        context = prepare_context(BASELINE,source,"development_a",
                                  coefficient_cache=args.coefficient_cache)
        args.out.mkdir(parents=True,exist_ok=True)
        for ordinal in ordinals:
            row = registry["centers"][ordinal]
            receipt, arrays = center_repair(context,row,old[ordinal],lock,axes,heads)
            stem = f"center-{ordinal:03d}"
            array_path = args.out/f"{stem}.npz"
            with array_path.open("xb") as handle:
                np.savez_compressed(handle,**arrays)
            receipt["witness_sha256"] = digest(array_path)
            receipt["local_source_manifest_sha256"] = custody["generated_source_manifest_sha256"]
            emit(args.out/f"{stem}.json",receipt)
            print(row["id"],receipt["independent_H_relative_error"],flush=True)


if __name__=="__main__":
    main()
