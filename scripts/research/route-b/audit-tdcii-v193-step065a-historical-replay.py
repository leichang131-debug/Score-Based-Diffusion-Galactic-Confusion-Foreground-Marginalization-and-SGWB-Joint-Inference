#!/usr/bin/env python3
"""Recreate the legacy Triangle factors for the original band 00 and 01 roster."""

import argparse
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path
import platform
import runpy
import subprocess

import numpy as np


S = Path("scripts/research/route-b")
R = Path("results/research/route-b")
FROZEN = Path("configs/research/route-b/v193-step065a/historical-common-bias.json")
ARCHIVE = R/"v193-step063/source-bank.json"
ACTIONS = R/"v193-step0602/population-forward/streamed-actions.npz"
ACTIONS_RECEIPT = ACTIONS.with_suffix(".json")
EXACT = R/"v193-step065a-precise-delay/weak-and-band-pair.json"
RECOVERY = Path("data/processed/tdcii/v193-065a-original-source-recovery")
PRECISE = Path("data/processed/tdcii/v193-065a-precise-delay-reference/path-a")


def digest(path):
    with Path(path).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha_array(value, dtype):
    return sha256(np.ascontiguousarray(value, dtype=dtype)).hexdigest()


def guard_scope():
    plan = read(FROZEN)
    require(plan["schema"] == "tdcii-v193-step065a-historical-common-bias-v1"
            and plan["new_observation_draws"] == 0
            and not plan["held_out_physical_confirmation_opened"]
            and not plan["original_sha256_gate_passed"],
            "Wrong diagnostic scope")
    require(plan["validation"]["positive_scale_and_fallback"]["relative_gate"] == 1e-10,
            "Changed numerical guard")
    for name, signature in plan["pinned_files"].items():
        require(digest(name) == signature, "Changed pinned input: " + name)
    freeze = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", FROZEN.as_posix()], text=True
    ).strip()
    require(subprocess.check_output(["git", "show", f"{freeze}:{FROZEN}"]) == FROZEN.read_bytes(),
            "Protocol must be committed")
    for path in (ACTIONS_RECEIPT, S/"verify-tdcii-v19-step02.py",
                 S/"verify-tdcii-v19-step01.py",
                 Path("src/sgwb_diffusion/physics/tdcii_convergence.py"),
                 Path("external/triangle-simulator/Triangle/TDIFly.py"),
                 Path("external/triangle-simulator/Triangle/Orbit.py")):
        require(path.is_file(), f"Missing producer dependency {path}")
    return plan, freeze


def compare_phase_rows(a, b, c, d):
    diff = np.sum((a-c)**2+(b-d)**2, axis=1)
    scale = np.sum(c**2+d**2, axis=1)
    require(np.all(scale > 0), "Nonpositive coefficient norm")
    return np.sqrt(diff/scale)


def legacy_audit(out, replay_bands):
    plan, freeze = guard_scope()
    stage = runpy.run_path(str(S/"build-tdcii-v193-step0604-physical.py"))
    context, old, kernel, dim, bins, _, ids, _, _ = stage["layout_setup"]()
    original, precise = read(ARCHIVE), read(PRECISE/"source-bank.json")
    require(digest(PRECISE/"source-bank.json") == plan["frozen_bank_manifests"]["a"],
            "Wrong modern A manifest")
    require(original["phase_epoch_tcb_s"] == precise["phase_epoch_tcb_s"] == 0
            and sha_array(ids, "<i8") == original["source_ids_sha256"],
            "Source roster or epoch differs")
    missing = set(plan["frozen_replacement_files"])
    compare = read(EXACT)
    targets = {row["band_index"]: np.array(
        [item["packed_coordinate"] for item in row["rows"]], dtype=int)
        for row in compare["weak_coordinates"] if row["band_index"] in replay_bands}
    require(set(targets) == set(replay_bands)
            and [len(targets[b]) for b in replay_bands] == [112,108,2][:len(replay_bands)],
            "Changed fixed weak-coordinate denominator")
    historical = read(ACTIONS_RECEIPT)
    require(digest(ACTIONS) == historical["artifact_sha256"], "Altered 06.2 observation-free reference")
    with np.load(ACTIONS, allow_pickle=False) as prior:
        references = prior["diagonal_by_band"].copy()
        historical_counts = prior["source_count_per_band"].copy()
        require(np.array_equal(prior["bins"], bins), "Wrong historical Fourier labels")

    choices = {band: {int(i): j for j,i in enumerate(targets[band])} for band in replay_bands}
    half = {k: np.zeros(dim) for k in replay_bands}
    direct = {k: np.zeros(dim) for k in replay_bands}
    keys = ("replayed", "original_available", "replayed_missing", "precise_missing",
            "precise_full", "replay_available")
    totals = {k: {label: [0]*len(targets[k]) for label in keys} for k in replay_bands}
    fingerprints = {k: sha256() for k in replay_bands}
    records = {k: [] for k in replay_bands}
    largest = {k: [None]*len(targets[k]) for k in replay_bands}
    exact = runpy.run_path(str(S/"verify-tdcii-v193-step065a-weak-coordinate-exact.py"))
    exact["verify_bit_decoder"]()
    units = exact["variance_units"]
    unit_store = exact["stored_units"]
    generator = old["coefficient_batches"]
    generator.__globals__["DIM"] = dim
    names = original["coefficient_files"]
    touched = np.zeros(len(ids), dtype=np.uint8)
    last = 0

    for j, (band, selected, columns, pos, neg) in enumerate(generator(context,kernel,np.arange(len(bins)))):
        orig = names[j]
        require(orig["band_index"] == band and orig["count"] == len(selected),
                "Canonical source registry does not match archive order")
        if band not in replay_bands:
            if band > max(replay_bands):
                break
            continue
        name = orig["file"]
        last = j
        require(not touched[selected].any(), f"Duplicated source in canonical replay {name}")
        touched[selected] += 1
        # These are exactly the operations used by the 06.2 streaming producer.
        c,s = (old["pack"](y).reshape(len(selected),-1) for y in (pos+neg,1j*(pos-neg)))
        half[band][columns] += .5*(np.square(c).sum(axis=0) + np.square(s).sum(axis=0))
        direct[band][columns] += np.diag((c.T@c+s.T@s)/2)
        for v,t in ((ids[selected],"<i8"), (columns,"<i8"), (c,"<f8"), (s,"<f8")):
            fingerprints[band].update(np.ascontiguousarray(v,dtype=t))
        memo = BytesIO()
        np.savez(memo,columns=columns,source_rows=selected,source_ids=ids[selected],cosine=c,sine=s)
        replay_hash = sha256(memo.getbuffer()).hexdigest()
        present = name not in missing
        recent = precise["coefficient_files"][j]
        require(recent["file"]==name and recent["band_index"]==band
                and digest(PRECISE/name)==recent["sha256"], "Modern source asset changed")
        if present:
            require(digest(RECOVERY/name)==orig["sha256"], "Recovered original asset changed")
        else:
            require(not (RECOVERY/name).exists(), "Inventory changed, missing original is now available")
        with np.load(PRECISE/name,allow_pickle=False) as modern:
            require(np.array_equal(modern["columns"],columns)
                    and np.array_equal(modern["source_rows"],selected)
                    and np.array_equal(modern["source_ids"],ids[selected]), "Coordinates changed")
            m_c,m_s = modern["cosine"],modern["sine"]
            change = compare_phase_rows(c,s,m_c,m_s)
        require(not present or recent["sha256"]==orig["sha256"],"Original copied coefficients changed")
        record = {"file":name, "source_count":len(selected),"original_available":present,
                  "original_sha256":orig["sha256"],"canonical_replay_sha256":replay_hash,
                  "precise_A_sha256":recent["sha256"],"replay_sha256_matches_archive":replay_hash==orig["sha256"],
                  "max_source_coefficient_relative_legacy_to_precise":float(change.max()),
                  "maximum_delta_source_id":int(ids[selected[int(change.argmax())]])}
        records[band].append(record)
        q = choices[band]
        local = np.asarray([k for k,col in enumerate(columns) if int(col) in q], dtype=int)
        if not len(local):
            continue
        exact_vectors = [np.ascontiguousarray(x[:,local].T).view(np.uint64)
                         for x in (c,s,m_c,m_s)]
        for compact,k in enumerate(local):
            g = q[int(columns[k])]
            vr,vm = 0,0
            for i,(a,b,d,e) in enumerate(zip(*(v[compact] for v in exact_vectors),strict=True)):
                old_u,new_u = units(a,b),units(d,e)
                vr += old_u
                vm += new_u
                if not present:
                    shift = new_u-old_u
                    if largest[band][g] is None or abs(shift)>abs(largest[band][g]["raw"]):
                        largest[band][g] = {"raw":shift,"source_id":int(ids[selected[i]]),"file":name}
            total=totals[band]
            total["replayed"][g] += vr
            total["precise_full"][g] += vm
            if present:
                total["original_available"][g] += vm
                total["replay_available"][g] += vr
            else:
                total["replayed_missing"][g] += vr
                total["precise_missing"][g] += vm
        if (j+1)%40==0:
            print(f"Historical canonical replay batch {j+1}; bands {replay_bands}",flush=True)

    table = []
    for band in replay_bands:
        rows=[]
        counts=records[band]
        require(len(counts) == sum(x["band_index"]==band for x in names), "Incomplete band traversal")
        sources=sum(x["source_count"] for x in counts)
        require(sources==int(historical_counts[band]), "Incomplete source count")
        for k,coordinate in enumerate(targets[band]):
            goal=unit_store(references[band][coordinate])
            values={label: items[k] for label,items in totals[band].items()}
            require(values["original_available"]+values["precise_missing"]==values["precise_full"]
                    and values["replay_available"]+values["replayed_missing"]==values["replayed"],
                    "Inconsistent exact weak-coordinate decomposition")
            repaired_legacy=values["original_available"]+values["replayed_missing"]
            archived_residual=values["replayed"]-goal
            archived_residual_mixed=repaired_legacy-goal
            effects={name:float(diff/goal) for name,diff in (
                ("legacy_replay_vs_archive",archived_residual),
                ("orig_avail_plus_legacy_missing_vs_archive",archived_residual_mixed),
                ("modern_precise_vs_archive",values["precise_full"]-goal),
                ("modern_missing_vs_legacy_missing",values["precise_missing"]-values["replayed_missing"]),
                ("replayed_available_vs_original_available",values["replay_available"]-values["original_available"]))}
            max_shift=largest[band][k].copy()
            max_shift["signed_relative_archive_coordinate"]=float(max_shift.pop("raw")/goal)
            rows.append({"packed_coordinate":int(coordinate),
                         "day":int(coordinate)//(6*len(bins))+1,
                         "fft_bin":int(bins[(int(coordinate)//6)%len(bins)]),
                         "match_reference_06_2_bitwise_streamed":float(half[band][coordinate])==float(references[band][coordinate]),
                         "legacy_gram_diagonal_rounding_vs_direct_relative":float(
                             (direct[band][coordinate]-half[band][coordinate])/references[band][coordinate]),
                         "largest_missing_source_shift":max_shift, **effects})
        old_fingerprint=historical["unweighted_band_factor_fingerprints"][band]
        table.append({"band":band,"batch_count":len(counts),"source_count":sources,
                      "replayed_original_hash_matches":sum(x["replay_sha256_matches_archive"] for x in counts),
                      "available_original_count":sum(x["original_available"] for x in counts),
                      "replayed_missing_hash_matches":sum(x["replay_sha256_matches_archive"] and not x["original_available"] for x in counts),
                      "replayed_available_hash_matches":sum(x["replay_sha256_matches_archive"] and x["original_available"] for x in counts),
                      "historical_coefficient_stream_sha256":old_fingerprint,
                      "canonical_replay_coefficient_stream_sha256":fingerprints[band].hexdigest(),
                      "canonical_replay_fingerprint_matches_06_2":old_fingerprint==fingerprints[band].hexdigest(),
                      "coordinate_count":len(rows),
                      "legacy_replay_weak_failures":sum(abs(r["legacy_replay_vs_archive"])>1e-10 for r in rows),
                      "legacy_replay_mixed_with_available_payload_weak_failures":sum(abs(r["orig_avail_plus_legacy_missing_vs_archive"])>1e-10 for r in rows),
                      "precise_weak_failures":sum(abs(r["modern_precise_vs_archive"])>1e-10 for r in rows),
                      "coordinate_maxima":{k:max(abs(r[k]) for r in rows) for k in (
                          "legacy_replay_vs_archive","orig_avail_plus_legacy_missing_vs_archive",
                          "modern_precise_vs_archive","modern_missing_vs_legacy_missing",
                          "replayed_available_vs_original_available")},
                      "batch_records":counts,"weak_rows":rows})
    depend = (ACTIONS_RECEIPT, S/"verify-tdcii-v19-step02.py", S/"verify-tdcii-v19-step01.py",
              Path("src/sgwb_diffusion/physics/tdcii_convergence.py"),
              Path("external/triangle-simulator/Triangle/TDIFly.py"),
              Path("external/triangle-simulator/Triangle/Orbit.py"))
    result={"schema":"tdcii-v193-step065a-historical-canonical-replay-v1",
            "protocol_sha256":digest(FROZEN),"freeze_commit":freeze,"runner_sha256":digest(__file__),
            "original_manifest_sha256":digest(ARCHIVE),"reference_input_sha256":digest(ACTIONS),
            "referenced_code_and_metadata_sha256":{str(path):digest(path) for path in depend},
            "environment":{"python":platform.python_version(),"numpy":np.__version__,"platform":platform.platform()},
            "maximum_replayed_batch_index":last,"bands":table,
            "interpretation":"Current historical-producer replay and exact arithmetic on its decoded coefficients. A matching payload SHA proves stored bytes; aggregate closures without it do not authenticate missing per-source historical bytes.",
            "original_sha256_gate_passed":False,"new_observation_draws":0,
            "held_out_physical_confirmation_opened":False,"sealed_streams":plan["sealed_streams"],
            "legacy_sampling":plan["legacy_sampling"]}
    with out.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--with-band02-negative-control",action="store_true")
    args=parser.parse_args()
    legacy_audit(args.out, (0,1,2) if args.with_band02_negative_control else (0,1))
