#!/usr/bin/env python3
"""Bind the spatial rerender, carry immutable assets, and audit weak variances."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from hashlib import file_digest
import json
from pathlib import Path
import runpy
import subprocess
from types import SimpleNamespace

import numpy as np

RESULT = Path("results/research/route-b")
SCRIPT = Path("scripts/research/route-b")
CONFIG = Path("configs/research/route-b/v193-step065a")
PLAN = CONFIG / "spatial-whitening-recheck.json"
EQUIVALENCE = CONFIG / "rebuilt-equivalence.json"
ORIGINAL = RESULT / "v193-step063/source-bank.json"
PRIOR = RESULT / "v193-step065a-precise-delay"
CUSTODY = PRIOR / "custody-a.json"
HISTORY = RESULT / "v193-step065a-historical-common-bias"
WEAK = RESULT / "v193-step065a-high-precision/weak-coordinate-exact.json"
GRAM = SCRIPT / "verify-tdcii-v193-step065a-rebuilt-covariances.py"
SPATIAL_NODE_KEY = "spatial_node_sha256"
EXACT = SCRIPT / "verify-tdcii-v193-step065a-historical-weak-splits.py"
ARCHIVES = {
    label: RESULT / f"v193-step0602/population-{label}/streamed-actions.npz"
    for label in ("forward", "retarded", "reverse", "retarded-reverse")
}
COORDINATES = ("columns", "source_rows", "source_ids")
FACTORS = ("cosine", "sine")
SIDES = ("a", "b")


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(content, stream, indent=2, allow_nan=False)
        stream.write("\n")


def check_plan():
    data = read(PLAN)
    require(data["schema"] == "tdcii-v193-step065a-spatial-whitening-recheck-v1"
            and not data["new_observation_draws"]
            and not data["held_out_physical_confirmation_opened"]
            and not data["original_sha256_gate_passed"], "Incorrect spatial scope")
    require(data["validation"]["positive_scale_and_fallback"]["relative_gate"] == 1e-10,
            "Weak acceptance threshold changed")
    for name, pin in data["pinned_files"].items():
        require(digest(name) == pin, f"Changed frozen artifact {name}")
    for path in (EXACT, *ARCHIVES.values()):
        if str(path) not in data["pinned_files"]:
            archived = subprocess.check_output(["git", "show", f'{data["parent_commit"]}:{path}'])
            require(path.read_bytes() == archived, f"Supplemental historical input changed: {path}")
    freeze = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", str(PLAN)], text=True,
    ).strip()
    require(subprocess.check_output(["git", "show", f"{freeze}:{PLAN}"]) == PLAN.read_bytes(),
            "Commit the protocol before using inputs")
    return data, freeze


def split_plan(plan, original):
    spec = plan["spatial_render"]
    archive = original["coefficient_files"]
    targets = spec["replacement_rows"]
    controls = [row for rows in spec["matched_control_rows_by_band"].values() for row in rows]
    keep = spec["prior_spatial_unmodified_replacement_rows"]
    for row in targets + controls + keep:
        require({k: v for k, v in row.items() if k != "ordinal"} == archive[row["ordinal"]],
                "Replacement or matched-control metadata changed")
    retained = {row["file"]: row for row in read(CUSTODY)["restored_original_asset_pins"]
                if row["file"].startswith("coefficients/")}
    require(len(retained) == 606 and all(x == y for x, y in
            ((row, retained[row["file"]]) for row in archive if row["file"] in retained)),
            "Changed historical file custody")
    independently = []
    for band in (0, 1):
        rows = [i for i, row in enumerate(archive) if row["band_index"] == band
                and row["file"] in retained]
        independently.extend([rows[0], rows[(len(rows)-1)//2], rows[-1]])
    require(independently == spec["matched_control_ordinals"]
            == sorted(row["ordinal"] for row in controls), "Metadata-only selection changed")
    missing = {row["file"] for row in archive} - set(retained)
    require(missing == set(plan["frozen_replacement_files"])
            == {row["file"] for row in targets + keep}
            and len(missing) == 114 and len(targets) == 111 and len(keep) == 3
            and sum(row["count"] for row in targets) == spec["expected_replacement_sources"] == 56832
            and sum(row["count"] for row in controls) == spec["expected_matched_control_sources"] == 2456,
            "Changed replay denominator")
    return retained, {row["file"]: archive[row["ordinal"]] for row in targets}, {
        row["file"]: archive[row["ordinal"]] for row in controls
    }


def bind_rendered(partitions, targets, controls, runner):
    runner_pin = digest(runner)
    payloads = {}
    part_pins = []
    common_node_hashes = set()
    for folder in partitions:
        result = folder / "partition-result.json"
        registration = folder / "partition-registration.json"
        rows = read(result)
        reg = read(registration)
        require(rows["protocol_sha256"] == reg["protocol_sha256"] == digest(PLAN)
                and rows["runner_sha256"] == reg["runner_sha256"] == runner_pin
                and rows["registration_sha256"] == digest(registration),
                f"Unbound producer: {folder}")
        node_hash = reg[SPATIAL_NODE_KEY]
        require(len(node_hash) == 64 and rows[SPATIAL_NODE_KEY] == node_hash,
                "Partition node field changed")
        common_node_hashes.add(node_hash)
        part_pins.append({"folder": folder.name, "result": digest(result),
                          "registration": digest(registration)})
        for category, registered in (("rows", targets), ("control_rows", controls)):
            for row in rows[category]:
                name = row["file"]
                require(name not in payloads and registered.get(name) ==
                        {key: row[key] for key in ("file", "count", "band_index", "sha256")},
                        f"Wrong or repeated payload {name}")
                pair = {}
                for side in SIDES:
                    path = folder / f"producer-{side}" / name
                    new_hash = row[f"stable_{side}_sha256"]
                    require(digest(path) == new_hash, f"Unbound source payload: {path}")
                    pair[side] = path, new_hash
                payloads[name] = pair
    require(set(payloads) == set(targets) | set(controls) and len(common_node_hashes) == 1,
            "Incomplete or geometrically inconsistent render partitions")
    source_audit = []
    gate = 1e-10
    for name, pair in payloads.items():
        record = (targets if name in targets else controls)[name]
        left, right = (load_factors(pair[side][0]) for side in SIDES)
        check_topology(left, right, record["count"])
        change = norm_compare(left, right)
        source_audit.append({
            "role": "spatial_replacement" if name in targets else "sha_matched_control_only",
            **record,
            "spatial_AB_source_rows": len(change),
            "spatial_AB_max_joint_relative": float(change.max()),
            "spatial_AB_sources_over_gate": int(np.count_nonzero(change > gate)),
        })
    return payloads, part_pins, common_node_hashes.pop(), runner_pin, source_audit


def check_prior(original, side, directory, plan):
    manifest = directory / "source-bank.json"
    parked = PRIOR / "producers" / f"{side}-source-bank.json"
    require(digest(manifest) == digest(parked) == plan["frozen_bank_manifests"][side],
            f"Original prior path {side.upper()} changed")
    data = read(manifest)
    for key in ("source_count", "matrix_dimension", "source_ids_sha256", "source_ids_file",
                "phase_epoch_tcb_s", "frequency_bins"):
        require(data[key] == original[key], f"Source identity changed: {key}")
    require(data["stable_response_copy"] == side.upper()
            and data["equivalence_protocol_sha256"] == digest(EQUIVALENCE),
            "Prior path label or physical protocol changed")
    return data


def load_factors(path):
    with np.load(path, allow_pickle=False) as bundle:
        return {key: bundle[key] for key in COORDINATES + FACTORS}


def check_topology(a, b, n):
    require(all(np.array_equal(a[key], b[key]) for key in COORDINATES)
            and all(a[key].shape == b[key].shape == (n, len(a["columns"]))
                    and a[key].dtype == b[key].dtype == np.float64
                    and np.all(np.isfinite(a[key])) and np.all(np.isfinite(b[key]))
                    for key in FACTORS), "Changed native packed geometry or invalid quadratures")


def link(source, target, sha):
    require(digest(source) == sha, f"Payload differs from pin: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(source.resolve(strict=True))


def build_bank(side, base, out, receipts, original, prior, retained, targets, payloads, plan):
    bank = out / f"bank-{side}"
    bank.mkdir(parents=True, exist_ok=False)
    fid = original["source_ids_file"]
    link(base / fid["file"], bank / fid["file"], fid["sha256"])
    records = []
    for historic, earlier in zip(original["coefficient_files"], prior["coefficient_files"], strict=True):
        name = historic["file"]
        require({k: v for k, v in earlier.items() if k != "sha256"}
                == {k: v for k, v in historic.items() if k != "sha256"}, "Prior batch geometry changed")
        if name in retained:
            require(earlier == historic, f"Retained original payload changed: {name}")
        if name in targets:
            path, sha = payloads[name][side]
            require(digest(base / name) == earlier["sha256"], f"Previous coefficient payload changed: {name}")
            check_topology(load_factors(path), load_factors(base / name), historic["count"])
        else:
            path, sha = base / name, earlier["sha256"]
        link(path, bank / name, sha)
        records.append({**historic, "sha256": sha})
    metadata = {k: v for k, v in prior.items() if k != "moments"}
    metadata.update({
        "schema": "tdcii-v193-step065a-spatial-diagnostic-candidate-bank-v1",
        "protocol_sha256": digest(EQUIVALENCE),
        "equivalence_protocol_sha256": digest(EQUIVALENCE),
        "stable_response_protocol_sha256": digest(PLAN),
        "spatial_response_protocol_sha256": digest(PLAN),
        "retained_original_coefficients": 606, "spatially_replayed_batches": 111,
        "previous_delay_only_batches": 3, "total_coefficient_files": len(records),
        "coefficient_files": records, "original_custody_gate_passed": False,
        "original_sha256_gate_passed": False, "new_observation_draws": 0,
        "held_out_physical_confirmation_opened": False, "stable_response_copy": side.upper(),
        "sealed_streams": plan["sealed_streams"], "legacy_sampling": plan["legacy_sampling"],
        "diagnostic_only": True, "matched_control_substitution_into_bank": False,
        "prior_bank_manifest_sha256": digest(base / "source-bank.json"),
    })
    coeff = bank / "coefficient-manifest.json"
    write(coeff, metadata)
    check = runpy.run_path(str(GRAM))
    temporary_planes = bank / "verified-planes"
    verify = check["verify"](SimpleNamespace(
        protocol=EQUIVALENCE, coefficient_manifest=coeff, planes_out=temporary_planes,
        recovered=Path("data/processed/tdcii/v193-065a-original-source-recovery"), bank=bank,
    ))
    planes, carry = [], []
    for historical, earlier, checked in zip(original["moments"], prior["moments"], verify["bands"],
                                              strict=True):
        band, name = historical["band_index"], historical["file"]
        require(checked["band_index"] == earlier["band_index"] == band and checked["file"] == name,
                "Wrong covariance band")
        regenerated = temporary_planes / name
        if band in (0, 1):
            path, sha = regenerated, checked["output_sha256"]
        else:
            path, sha = base / name, earlier["sha256"]
            require(digest(path) == sha, f"Changed prior band {band:02}")
            identical = sha == checked["output_sha256"]
            shift = 0.0 if identical else check["rel"](
                np.load(path, mmap_mode="r"), np.load(regenerated, mmap_mode="r"),
            )
            require(shift <= 1e-10, f"Revalidated and carried band differ: {band:02}")
            carry.append({"band_index": band, "bitwise_identical": identical,
                          "relative_frobenius_recomputed_to_carried": shift,
                          "recomputed_sha256": checked["output_sha256"], "carried_sha256": sha})
            if not identical:
                # Report the carried object against the same prior archive evidence;
                # a nearby fresh recomputation is not its historical acceptance proof.
                earlier_receipt = read(PRIOR / f"covariance-{side}.json")["bands"][band]
                require(earlier_receipt["output_sha256"] == sha, "Carried band proof changed")
                verify["bands"][band] = earlier_receipt
        link(path, bank / name, sha)
        planes.append({**historical, "sha256": sha})
    verify["all_seven_band_metrics_pass"] = all(row["passed"] for row in verify["bands"])
    verify["spatial_response_protocol_sha256"] = digest(PLAN)
    verify["spatial_response_builder_sha256"] = digest(__file__)
    verify["carried_band_checks"] = carry
    receipt = receipts / f"spatial-covariance-{side}.json"
    write(receipt, verify)
    metadata["moments"] = planes
    metadata["covariance_receipt_sha256"] = digest(receipt)
    metadata["covariance_subgate_passed"] = verify["all_seven_band_metrics_pass"]
    metadata["complete_for_diagnostic_replay"] = True
    write(bank / "source-bank.json", metadata)
    write(receipts / f"spatial-source-bank-{side}.json", metadata)
    print(f"Made {bank}: {sum(row['passed'] for row in verify['bands'])}/7 historical covariance bands pass",
          flush=True)
    return bank, receipt


def norm_compare(new, ref):
    diff = np.concatenate([new[key] - ref[key] for key in FACTORS], axis=1)
    frozen = np.concatenate([ref[key] for key in FACTORS], axis=1)
    scale = np.max(np.abs(frozen), axis=1, initial=0.0)
    require(np.all(scale > 0), "Unexpected zero archived source norm")
    return np.linalg.norm(diff / scale[:, None], axis=1) / np.linalg.norm(
        frozen / scale[:, None], axis=1,
    )


def exact_phase(data, column, decode):
    q = [np.ascontiguousarray(data[key][:, column]).view(np.uint64).tolist()
         for key in FACTORS]
    return sum(decode(bits) for col in q for bits in col)


def exact_selected(coefs, positions, decode):
    source_pos = {int(k): i for i, k in enumerate(coefs["columns"])}
    return {i: exact_phase(coefs, source_pos[i], decode)
            for i in positions if i in source_pos}


def update_units(totals, values, weight=1):
    for k, v in values.items():
        totals[k] += weight * v


def diag_file_archives():
    all_values = {}
    for label, path in ARCHIVES.items():
        with np.load(path, allow_pickle=False) as data:
            all_values[label] = data["diagonal_by_band"].copy()
    return all_values


def weak_and_controls(banks, bases, old, kept, targets, controls, payloads, plan, registrar):
    exact = runpy.run_path(str(EXACT))
    exact["exact_self_test"]()
    decode, input_units, ratio = (exact[key] for key in
                                  ("square_power_units", "input_units", "numeric"))
    weak = {row["band"]: [entry["packed_coordinate"] for entry in row["rows"]]
            for row in read(WEAK)["bands"]}
    require({str(k): len(v) for k, v in weak.items()}
            == plan["spatial_render"]["weak_coordinates_by_band"], "Weak selector changed")
    historic = diag_file_archives()
    refs = read(HISTORY / "historical-weak-splits.json")
    known = {b["band_index"]: {r["packed_coordinate"]: r for r in b["rows"]}
             for b in refs["bands"]}
    gate = Fraction(1, 10**10)
    stats = ("retained", "delay_only_replacement_a", "delay_only_replacement_b",
             "spatial_replacement_a", "spatial_replacement_b",
             "matched_probe_possible_change_a", "matched_probe_possible_change_b")
    totals = {band: {label: dict.fromkeys(indices, 0) for label in stats}
              for band, indices in weak.items()}
    probe_reports, replacements, band_reports = [], [], []
    for source in old["coefficient_files"]:
        name, band = source["file"], source["band_index"]
        if band not in weak:
            continue
        positions = weak[band]
        if name in kept:
            original = load_factors(bases[0] / name)
            archived = exact_selected(original, positions, decode)
            update_units(totals[band]["retained"], archived)
            if name in controls:
                metrics = {}
                for side in SIDES:
                    resolved, sha = payloads[name][side]
                    renewed = load_factors(resolved)
                    check_topology(renewed, original, source["count"])
                    raw_change = norm_compare(renewed, original)
                    probe = exact_selected(renewed, positions, decode)
                    require(set(probe) == set(archived), "Matched replay support changed")
                    update_units(totals[band][f"matched_probe_possible_change_{side}"], archived, -1)
                    update_units(totals[band][f"matched_probe_possible_change_{side}"], probe)
                    full = [int(i) for i in original["columns"]]
                    archive_full = exact_selected(original, full, decode)
                    replay_full = exact_selected(renewed, full, decode)
                    common = [k for k in full if archive_full[k] > 0]
                    frac = [Fraction(abs(replay_full[k] - archive_full[k]), archive_full[k])
                            for k in common]
                    structural = [k for k in full if archive_full[k] == 0 and replay_full[k] != 0]
                    metrics[side] = {
                        "rendered_sha256": sha,
                        "max_source_joint_relative": float(raw_change.max()),
                        "sources_over_gate": int(np.count_nonzero(raw_change > float(gate))),
                        "source_rows": len(raw_change),
                        "legacy_positive_active_coordinates": len(common),
                        "positive_active_coordinate_failures": sum(v > gate for v in frac),
                        "new_nonzero_on_archive_zero_coordinates": structural,
                        "maximum_positive_active_coordinate_relative": float(max(frac, default=0)),
                        "registered_weak_coordinates_covered": sorted(archived),
                        "registered_weak_dyadic_power_change": {
                            str(k): exact["dyad"](probe[k] - archived[k]) for k in archived
                        },
                    }
                probe_reports.append({**source, "archive_original_payload_bound": True,
                                      "promoted_into_bank": False, "paths": metrics})
            continue
        for side, older, newer in zip(SIDES, bases, banks, strict=True):
            d = load_factors(older / name)
            n = load_factors(newer / name) if name in targets else d
            check_topology(n, d, source["count"])
            previous = exact_selected(d, positions, decode)
            spatial = previous if n is d else exact_selected(n, positions, decode)
            require(set(previous) == set(spatial), "Spatial and delay-only support differs")
            update_units(totals[band][f"delay_only_replacement_{side}"], previous)
            update_units(totals[band][f"spatial_replacement_{side}"], spatial)
            if name in targets:
                replacements.append({"file": name, "band_index": band, "side": side,
                                     "count": source["count"],
                                     "max_joint_source_change_from_delay_only": float(norm_compare(n, d).max())})
    for band, coords in weak.items():
        summaries = []
        for k in coords:
            f = input_units(historic["forward"][band, k])
            require(f > 0 and k in known[band], "Same historical positive weak coordinate required")
            r = {label: value[k] for label, value in totals[band].items()}
            spatial = {p: r["retained"] + r[f"spatial_replacement_{p}"] for p in SIDES}
            delay = {p: r["retained"] + r[f"delay_only_replacement_{p}"] for p in SIDES}
            shift = {p: spatial[p] - delay[p] for p in SIDES}
            require(all(spatial[p] > 0 and
                        shift[p] == r[f"spatial_replacement_{p}"] - r[f"delay_only_replacement_{p}"]
                        for p in SIDES), "Replacement exact dyad decomposition failed")
            legacy = {key: input_units(value[band, k]) for key, value in historic.items()}
            for old_label, side in zip(("precise_A", "precise_B"), SIDES, strict=True):
                number, exp = known[band][k]["exact_total_and_subgroup_power_dyads"][old_label]["total"]
                require((int(number, 16) << (exp + exact["SCALE_EXP"])) == delay[side],
                        "Recomputed delay-only baseline differs from prior exact certificate")
            matched_hypothetical = {p: spatial[p] + r[f"matched_probe_possible_change_{p}"]
                                    for p in SIDES}
            maximum_relative = {label: {
                p: ratio(spatial[p] - target, target) for p in SIDES
            } for label, target in legacy.items()}
            history_fail = {label: {
                p: abs(spatial[p] - target) * gate.denominator > target for p in SIDES
            } for label, target in legacy.items()}
            pair = Fraction(abs(spatial["a"] - spatial["b"]), spatial["b"])
            summaries.append({
                "packed_coordinate": k,
                "historical_forward_absolute_variance": ratio(f),
                "new_signed_relative_to_history": maximum_relative,
                "new_fail_gate_by_history": history_fail,
                "new_A_B_relative_to_B": float(pair),
                "new_A_B_pass": pair <= gate,
                "old_delay_only_signed_relative_to_forward": {p: ratio(delay[p] - f, f) for p in SIDES},
                "exact_new_minus_delay_only_due_solely_to_replacement": {
                    p: exact["dyad"](shift[p]) for p in SIDES
                },
                "new_replacement_shift_relative_to_forward": {p: ratio(shift[p], f) for p in SIDES},
                "retained_original_fraction_of_historical_forward": ratio(r["retained"], f),
                "matched_probe_only_hypothetical_relative_to_forward": {
                    p: ratio(matched_hypothetical[p] - f, f) for p in SIDES
                },
                "matched_probe_shift_relative_to_forward": {
                    p: ratio(r[f"matched_probe_possible_change_{p}"], f) for p in SIDES
                },
                "exact_phase_subgroup_dyads": {k: exact["dyad"](v) for k, v in r.items()},
            })
        failure = {label: {side: sum(row["new_fail_gate_by_history"][label][side]
                                    for row in summaries) for side in SIDES} for label in historic}
        band_reports.append({
            "band_index": band, "weak_coordinate_count": len(summaries),
            "new_historical_failure_counts": failure,
            "new_A_B_failures": sum(not row["new_A_B_pass"] for row in summaries),
            "new_A_B_maximum_relative": max(row["new_A_B_relative_to_B"] for row in summaries),
            "new_maximum_absolute_relative_to_forward": {
                p: max(abs(row["new_signed_relative_to_history"]["forward"][p])
                       for row in summaries) for p in SIDES
            },
            "rows": summaries,
        })
    require(len(replacements) == 222 and len(probe_reports) == 6
            and sum(row["count"] for row in probe_reports) == 2456,
            "Wrong replacement or SHA-control denominator")
    return {
        "schema": "tdcii-v193-step065a-matched-spatial-weak-coordinate-recheck-v1",
        "protocol_sha256": digest(PLAN), "runner_sha256": digest(__file__),
        "merged_diagnostic_bank_manifest_sha256": {
            side: digest(bank / "source-bank.json") for side, bank in zip(SIDES, banks, strict=True)
        },
        "registrar_sha256": digest(registrar),
        "historical_exact_weak_receipt_sha256": digest(HISTORY / "historical-weak-splits.json"),
        "archive_diagonal_sha256": {label: digest(file) for label, file in ARCHIVES.items()},
        "original_sha256_gate_passed": False, "held_out_physical_confirmation_opened": False,
        "new_observation_draws": 0, "sealed_streams": plan["sealed_streams"],
        "legacy_sampling": plan["legacy_sampling"],
        "matched_control_scope": "Whole original SHA payload. Rendered versions diagnose separately; never promoted.",
        "weak_power_convention": "Exact dyadic sum of half the cosine/sine squares in original packed coordinates.",
        "missing_coefficient_original_comparison_claimed": False,
        "benchmark_batches": probe_reports,
        "missing_replacement_batch_magnitude_diagnostics": replacements,
        "weak_bands": band_reports,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partitions", type=Path, nargs="+", required=True)
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--renderer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--receipts", type=Path, required=True)
    args = parser.parse_args()
    plan, commit = check_plan()
    original = read(ORIGINAL)
    retained, targets, controls = split_plan(plan, original)
    payloads, partitions, common_hash, runner_pin, source_audit = bind_rendered(
        args.partitions, targets, controls, args.renderer,
    )
    bases = (args.left, args.right)
    prior = [check_prior(original, side, bank, plan) for side, bank in zip(SIDES, bases, strict=True)]
    registration = args.receipts / "spatial-bank-registration.json"
    write(registration, {
        "protocol_sha256": digest(PLAN), "preregistered_commit": commit,
        "builder_sha256": digest(__file__), "renderer_sha256": runner_pin,
        "common_spatial_node_sha256": common_hash,
        "partition_pins": partitions, "matched_original_batch_ordinals": plan["spatial_render"]["matched_control_ordinals"],
        "immutable_original_batch_count": len(retained), "replacement_batch_count": len(targets),
        "prior_bank_manifest_sha256": {k: digest(b / "source-bank.json")
                                      for k, b in zip(SIDES, bases, strict=True)},
    })
    write(args.receipts / "spatial-independent-rendered-coefficients.json", {
        "schema": "tdcii-v193-step065a-spatial-source-independent-comparison-v1",
        "protocol_sha256": digest(PLAN), "builder_sha256": digest(__file__),
        "registration_sha256": digest(registration), "new_observation_draws": 0,
        "held_out_physical_confirmation_opened": False, "original_sha256_gate_passed": False,
        "sources": source_audit, "could_open_formal_52": False,
    })
    with ThreadPoolExecutor(max_workers=2) as workers:
        futures = [workers.submit(build_bank, side, base, args.out, args.receipts, original,
                                  previous, retained, targets, payloads, plan)
                   for side, base, previous in zip(SIDES, bases, prior, strict=True)]
        banks, covariance = tuple(zip(*(f.result() for f in futures), strict=True))
    check = runpy.run_path(str(GRAM))
    pairs = check["compare_rebuilt_banks"](*banks, *covariance, EQUIVALENCE)
    pairs["spatial_response_protocol_sha256"] = digest(PLAN)
    pairs["spatial_response_builder_sha256"] = digest(__file__)
    write(args.receipts / "spatial-seven-band-pair.json", pairs)
    write(args.receipts / "spatial-matched-weak.json",
          weak_and_controls(banks, bases, original, retained, targets, controls, payloads, plan, registration))


if __name__ == "__main__":
    main()
