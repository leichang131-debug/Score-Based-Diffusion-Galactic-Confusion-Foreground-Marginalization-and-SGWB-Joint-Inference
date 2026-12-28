#!/usr/bin/env python3
"""Audit frozen weak variances and trace their dyadic coefficient provenance."""

import argparse
from fractions import Fraction
from hashlib import file_digest
import json
import math
from pathlib import Path
import runpy
import subprocess

import numpy as np


RESULTS = Path("results/research/route-b")
CONFIG = Path("configs/research/route-b/v193-step065a/historical-common-bias.json")
PARENT_CONTEXT = Path("scripts/research/route-b/audit-tdcii-v193-step0602-population.py")
POPULATION_PROTOCOL = Path("configs/research/route-b/v193-step0602/protocol.json")
ORIGINAL = RESULTS/"v193-step063/source-bank.json"
SELECTOR = RESULTS/"v193-step065a-high-precision/weak-coordinate-exact.json"
PRECISE = RESULTS/"v193-step065a-precise-delay"
EARLIER = RESULTS/"v193-step065a-rebuilt-equivalence"
BANK = Path("data/processed/tdcii")
ARCHIVES = {
    name: RESULTS/f"v193-step0602/population-{folder}/streamed-actions.npz"
    for name, folder in (
        ("archive_forward", "forward"), ("archive_forward_reverse_order", "reverse"),
        ("archive_retarded", "retarded"), ("archive_retarded_reverse_order", "retarded-reverse"),
    )
}
VIEWS = {
    "precise_A": (BANK/"v193-065a-precise-delay-reference/path-a", PRECISE/"producers/a-source-bank.json"),
    "precise_B": (BANK/"v193-065a-precise-delay-reference/path-b", PRECISE/"producers/b-source-bank.json"),
    "legacy_forward_reproduction": (BANK/"v193-065a-rebuilt-reference/path-a", EARLIER/"path-a-source-bank.json"),
    "legacy_retarded_reproduction": (BANK/"v193-065a-rebuilt-reference/path-b", EARLIER/"path-b-source-bank.json"),
}
SCALE_EXP = 2149
SCALE = 1 << SCALE_EXP
FRACTION_MASK = (1 << 52) - 1
POWER_GROUPS = ("at_most_one_bin", "over_one_at_most_four_bins", "over_four_bins")
COORDINATES = (
    "Re(X-Y)", "Re(X+Y-2Z)", "Re(X+Y+Z)",
    "-Im(X-Y)", "-Im(X+Y-2Z)", "-Im(X+Y+Z)",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, output):
    with path.open("x") as f:
        json.dump(output, f, indent=2, allow_nan=False)
        f.write("\n")


def square_power_units(bits):
    exponent = (bits >> 52) & 2047
    mantissa = bits & FRACTION_MASK
    if exponent == 0:
        return mantissa**2
    if exponent == 2047:
        raise ValueError("Non-finite decoded strain")
    return ((1 << 52) + mantissa)**2 << (2 * (exponent - 1))


def input_units(value):
    integer, divisor = float(value).as_integer_ratio()
    return integer * (SCALE // divisor)


def dyad(units):
    if not units:
        return ["0x0", 0]
    trailing = (abs(units) & -abs(units)).bit_length() - 1
    return [hex(units >> trailing), trailing - SCALE_EXP]


def numeric(numerator, denominator=SCALE):
    return float(Fraction(numerator, denominator))


def exact_self_test():
    numbers = [0., -0., 1., -2., -1e-150, 3.1e-70, 1e150, float.fromhex("0x0.0000000000001p-1022")]
    for value in numbers:
        bits = int(np.float64(value).view(np.uint64))
        decoded = Fraction(square_power_units(bits), 1 << (SCALE_EXP - 1))
        require(decoded == Fraction.from_float(value)**2, "Exact binary64 square control failed")
        compact, exponent = dyad(input_units(value))
        require(Fraction(int(compact, 16)) * Fraction(2)**exponent == Fraction.from_float(value),
                "Exact dyadic serialization control failed")


def registration(args):
    plan = read(CONFIG)
    require(plan["schema"] == "tdcii-v193-step065a-historical-common-bias-v1", "Wrong replay scope")
    require(plan["validation"]["positive_scale_and_fallback"]["relative_gate"] == 1e-10
            and plan["new_observation_draws"] == 0
            and not plan["held_out_physical_confirmation_opened"], "Changed gate or flow")
    for text, expected in plan["pinned_files"].items():
        require(digest(Path(text)) == expected, f"Changed pinned file {text}")
    freeze = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", CONFIG.as_posix()], text=True).strip()
    require(subprocess.check_output(["git", "show", f"{freeze}:{CONFIG}"]) == CONFIG.read_bytes(),
            "Require protocol committed before consumption of inputs")
    supplemental_files = [*ARCHIVES.values(), *(path.with_suffix(".json") for path in ARCHIVES.values()),
                          POPULATION_PROTOCOL, *[v[1] for v in VIEWS.values()]]
    supplemental = {}
    for path in supplemental_files:
        measured = digest(path)
        registered = file_digest_from_git(plan["parent_commit"], path)
        require(registered == measured, f"Unchanged historical bytes required: {path}")
        supplemental[path.as_posix()] = measured
    result = {
        "schema": "tdcii-v193-step065a-historical-weak-split-registration-v1",
        "protocol_sha256": digest(CONFIG),
        "protocol_commit": freeze,
        "binding_commit_for_additional_historical_inputs": plan["parent_commit"],
        "implementation_sha256": digest(Path(__file__)),
        "parents_sha256": supplemental,
        "coordinate_counts": plan["implementation"]["historical_weak_audit"]["admitted_coordinates_by_band"],
        "source_groups": ["retained_original_sha_match", "replacement_historical_bytes_missing"],
        "carrier_distance_bins": list(POWER_GROUPS),
        "distance_rule": "Absolute distance from continuous catalogue f0 times frozen duration to the coordinate's FFT bin; <=1, 1<d<=4, d>4.",
        "arithmetic": "Exact decoded binary64 powers in integer units of 2^-2149. Encoded signed summaries use odd integer mantissa and base-2 exponent.",
        "legacy_provenance": "First rebuilt-coefficient A and B variants are reproductions. When original bytes are absent these variants are separate hypotheses for historical coefficients.",
        "new_observation_draws": 0,
        "held_out_physical_confirmation_opened": False,
        "original_sha256_gate_passed": False,
        "legacy_sampling": plan["legacy_sampling"],
        "sealed_streams": plan["sealed_streams"],
    }
    write(args.registration, result)
    return plan, result


def file_digest_from_git(commit, path):
    import hashlib
    return hashlib.sha256(subprocess.check_output(["git", "show", f"{commit}:{path}"])).hexdigest()


def reference_arrays(ids):
    result = {}
    bins = counts = None
    roster_digest = ids_digest(ids)
    for name, path in ARCHIVES.items():
        metadata = read(path.with_suffix(".json"))
        require(metadata["artifact_sha256"] == digest(path) and metadata["source_ids_sha256"] == roster_digest
                and metadata["source_count"] == len(ids) and metadata["observation_dimensions"] == 4740,
                f"Archive identity changed: {path}")
        with np.load(path, allow_pickle=False) as data:
            diagonal = data["diagonal_by_band"]
            shape_bins = data["bins"]
            shape_counts = data["source_count_per_band"]
        require(diagonal.shape == (7, 4740), "Wrong variance array shape")
        if counts is None:
            bins, counts = shape_bins, shape_counts
        require(np.array_equal(bins, shape_bins) and np.array_equal(counts, shape_counts),
                "Historical coordinate and band charts must match")
        result[name] = diagonal
    return result, bins, counts


def ids_digest(ids):
    from hashlib import sha256
    return sha256(np.ascontiguousarray(ids, dtype="<i8").tobytes()).hexdigest()


def context():
    population = runpy.run_path(str(PARENT_CONTEXT))
    ctx, _, _, dimension, _, bins, _, ids = population["build_context"](read(POPULATION_PROTOCOL))
    require(dimension == 4740 and len(ids) == 218547, "Unexpected source or observation denominator")
    rows = ctx[7]
    d = ctx[2]
    carrier = rows[:, 1]
    return ids, carrier, d["fft_samples"] * d["cadence_s"], bins


def strongest(candidate, values, ids, path):
    location = max(range(len(values)), key=values.__getitem__)
    winner = (values[location], int(ids[location]), path)
    return winner if candidate is None or winner[0] > candidate[0] else candidate


def row_state():
    return {
        "counts": [0, 0],
        "groups": [[0, 0, 0], [0, 0, 0]],
        "power": {name: [[0, 0, 0], [0, 0, 0]] for name in VIEWS},
        "largest_power": [None, None],
        "absolute_current_minus_legacy_forward": [0, 0],
        "largest_current_minus_legacy_forward": [None, None],
        "absolute_precise_A_minus_B": [0, 0],
    }


def variance_vector(data, location):
    cosine, sine = [np.ascontiguousarray(data[key][:, location]).view(np.uint64).tolist()
                    for key in ("cosine", "sine")]
    return [square_power_units(c) + square_power_units(s) for c, s in zip(cosine, sine, strict=True)]


def summarize_one(row, coord, diagonal, band, bins, state, gate):
    archive = {key: input_units(value[band, coord]) for key, value in diagonal.items()}
    require(all(x > 0 for x in archive.values()), "Frozen positive variance became zero")
    hist = archive["archive_forward"]
    splits = {name: [sum(values[0]), sum(values[1])] for name, values in state["power"].items()}
    sums = {name: sum(values) for name, values in splits.items()}
    require(len({x[0] for x in splits.values()}) == 1, "Retained coefficients changed")
    retained = splits["precise_A"][0]
    a = sums["precise_A"]
    b = sums["precise_B"]
    replay = sums["legacy_forward_reproduction"]
    f_reverse = archive["archive_forward_reverse_order"]
    r_base = archive["archive_retarded"]
    r_reverse = archive["archive_retarded_reverse_order"]
    step = splits["precise_A"][1] - splits["legacy_forward_reproduction"][1]
    require(a-hist == step + replay-hist, "Exact replacement decomposition did not close")
    require(float(diagonal["archive_forward"][band, coord]) == row["historical_archived_variance"],
            "Coordinate no longer binds historical forward archive")
    max_id = [None if v is None else {"source_id":v[1], "coefficient_file":v[2],
                                     "variance_relative_to_historical_forward":numeric(v[0], hist)}
              for v in state["largest_power"]]
    max_delta = [None if v is None else {"source_id":v[1], "coefficient_file":v[2],
                                        "absolute_precise_minus_legacy_replay_difference_over_archive_forward":numeric(v[0], hist)}
                 for v in state["largest_current_minus_legacy_forward"]]
    day, native = divmod(coord, len(bins) * 6)
    relative = {left: {archive_name: numeric(total - original, original)
                       for archive_name, original in archive.items()}
                for left, total in sums.items()}
    return {
        "packed_coordinate": coord, "day_zero_based": day, "fft_bin": int(bins[native // 6]),
        "component": COORDINATES[native % 6],
        "source_count_by_custody": state["counts"],
        "source_count_by_custody_and_carrier_distance": state["groups"],
        "known_source_power_by_custody_and_carrier_distance_over_archive_forward": {
            name: [[numeric(n, hist) for n in line] for line in terms]
            for name, terms in state["power"].items()
        },
        "exact_total_and_subgroup_power_dyads": {
            name: {"total": dyad(sums[name]), "retained": dyad(values[0]), "replacement": dyad(values[1])}
            for name, values in splits.items()
        },
        "reference_variance": {key: numeric(value) for key, value in archive.items()},
        "signed_relative_comparison": relative,
        "within_gate": {key: {name: abs(sums[key]-value)*gate.denominator <= value
                              for name, value in archive.items()} for key in sums},
        "precise_A_B_symmetric_required_relative": numeric(abs(a-b), a+b),
        "precise_A_B_full_relative_using_B": numeric(abs(a-b), b),
        "original_forward_reverse_order_signed_relative_to_forward": numeric(f_reverse-hist, hist),
        "original_retarded_reverse_order_signed_relative_to_retarded": numeric(r_reverse-r_base, r_base),
        "historical_retarded_vs_forward_signed_relative": numeric(r_base-hist, hist),
        "precise_A_minus_forward_exact_decomposition": {
            "old_forward_reconstruction_residual_over_archive": numeric(replay-hist, hist),
            "replacement_step_over_archive": numeric(step, hist),
            "exact_signed_absolute_decomposition": [dyad(a-hist), dyad(step), dyad(replay-hist)],
            "archive_minus_retained_aggregate_dyad": dyad(hist-retained),
            "archive_minus_retained_is_inferred_source_sum": False,
            "replacement_step_by_carrier_distance_over_archive": [
                numeric(x-y, hist) for x, y in zip(state["power"]["precise_A"][1],
                                                   state["power"]["legacy_forward_reproduction"][1], strict=True)
            ],
            "sourcewise_absolute_current_minus_legacy_forward_over_archive": [
                numeric(n, hist) for n in state["absolute_current_minus_legacy_forward"]
            ],
            "sourcewise_absolute_precise_A_minus_B_over_archive": [
                numeric(n, hist) for n in state["absolute_precise_A_minus_B"]
            ],
        },
        "largest_precise_A_contributors_by_custody": max_id,
        "largest_precise_A_minus_legacy_forward_changes_by_custody": max_delta,
    }


def walk_bank(plan):
    ids, carrier, duration, frozen_bins = context()
    diagonal, bins, counts = reference_arrays(ids)
    require(np.array_equal(frozen_bins, bins), "Catalogue, FFT chart and archive differ")
    archive = read(ORIGINAL)
    require(ids_digest(ids) == archive["source_ids_sha256"], "Official catalogue/source bank roster mismatch")
    books = {}
    roster_path = archive["source_ids_file"]
    for name, (root, parent) in VIEWS.items():
        require(digest(root/"source-bank.json") == digest(parent), f"Wrong persisted {name} manifest")
        require(digest(root/roster_path["file"]) == roster_path["sha256"], "Roster file changed")
        books[name] = read(parent)["coefficient_files"]
    selected = read(SELECTOR)["bands"]
    denominator = plan["implementation"]["historical_weak_audit"]["admitted_coordinates_by_band"]
    require({str(x["band"]):len(x["rows"]) for x in selected} == denominator, "Coordinate counts drift")
    frozen = {group["band"]:{row["packed_coordinate"]:row for row in group["rows"]} for group in selected}
    require(sum(map(len, frozen.values())) == 222, "Missing registered coordinates or duplicated entries")
    recovered = BANK/"v193-065a-original-source-recovery"
    missing = set(plan["frozen_replacement_files"])
    stat = {band:{coord:row_state() for coord in coords} for band, coords in frozen.items()}
    physical = {band:{ "sha_matching_batches":0, "replacement_batches":0,
                       "sha_matching_sources":0, "replacement_sources":0 } for band in frozen}
    band_records = {band:[] for band in frozen}
    seen = set()
    for n, original in enumerate(archive["coefficient_files"]):
        band = original["band_index"]
        if band not in stat:
            continue
        name = original["file"]
        new = int(name in missing)
        key = ("sha_matching", "replacement")[new]
        physical[band][key+"_batches"] += 1
        physical[band][key+"_sources"] += original["count"]
        entries = {view:book[n] for view,book in books.items()}
        hashes = {view:item["sha256"] for view,item in entries.items()}
        require(all({k:v for k,v in item.items() if k!="sha256"} ==
                    {k:v for k,v in original.items() if k!="sha256"} for item in entries.values()),
                f"Changed band record {name}")
        paths = {view:VIEWS[view][0]/name for view in VIEWS}
        if not new:
            require(set(hashes.values()) == {original["sha256"]}
                    and digest(recovered/name) == original["sha256"],
                    f"Recovered raw coefficients differ from the historical digest {name}")
        require(all(digest(paths[view]) == hashes[view] for view in VIEWS),
                f"Bad local source file hash {name}")
        # Load each unique payload once. Other views can share original data.
        copies = {}
        for view, path in paths.items():
            if hashes[view] not in copies:
                with np.load(path, allow_pickle=False) as f:
                    copies[hashes[view]] = {k:f[k] for k in ("columns", "source_rows", "source_ids", "cosine", "sine")}
        canonical = copies[hashes["precise_A"]]
        for part in copies.values():
            require(all(np.array_equal(part[k], canonical[k]) for k in ("columns", "source_rows", "source_ids")),
                    f"Changed row geometry {name}")
            require(all(part[k].dtype==np.float64 and part[k].shape==(original["count"],len(part["columns"]))
                        for k in ("cosine","sine")), "Unexpected coefficients")
        rs, cs = canonical["source_rows"], canonical["source_ids"]
        require(len(rs)==original["count"] and np.array_equal(ids[rs],cs) and not seen.intersection(cs),
                "Changed source roster or duplicate rows")
        seen.update(cs.tolist())
        band_records[band].append({"coefficient_file":name, "custody":key, "original_sha":original["sha256"],
                                   "audit_payload_sha256":hashes, "sources":int(len(rs)), "active_columns":int(len(canonical["columns"]))})
        coords = stat[band]
        for col, packed in enumerate(canonical["columns"]):
            coord = int(packed)
            if coord not in coords:
                continue
            row = coords[coord]
            rbin = bins[(coord % (len(bins)*6)) // 6]
            distance = abs(carrier[rs] * duration - rbin)
            strata = np.where(distance <= 1., 0, np.where(distance <= 4., 1, 2)).tolist()
            powers = {checksum:variance_vector(data, col) for checksum, data in copies.items()}
            for view, h in hashes.items():
                gains = row["power"][view][new]
                for idx, power in zip(strata, powers[h], strict=True):
                    gains[idx] += power
            row["counts"][new] += len(rs)
            for idx in strata:
                row["groups"][new][idx] += 1
            value_a = powers[hashes["precise_A"]]
            row["largest_power"][new] = strongest(row["largest_power"][new], value_a, cs, name)
            if new:
                forward = powers[hashes["legacy_forward_reproduction"]]
                retarded = powers[hashes["precise_B"]]
                diffs = [abs(x-y) for x,y in zip(value_a,forward,strict=True)]
                row["absolute_current_minus_legacy_forward"][new] += sum(diffs)
                row["largest_current_minus_legacy_forward"][new] = strongest(
                    row["largest_current_minus_legacy_forward"][new],diffs,cs,name)
                row["absolute_precise_A_minus_B"][new] += sum(abs(x-y) for x,y in zip(value_a,retarded,strict=True))
    result = []
    gate = Fraction(1, 10**10)
    for band, coords in frozen.items():
        require(sum(physical[band][k] for k in ("sha_matching_sources", "replacement_sources")) == counts[band],
                "Incomplete coefficient census inside audited band")
        replay = [summarize_one(row, coord, diagonal, band, bins, stat[band][coord], gate)
                  for coord, row in coords.items()]
        result.append({
            "band_index":band, "denominator":len(replay), "audit_band_sources":dict(physical[band]),
            "source_batch_bindings":band_records[band],
            "failure_counts": {view:{archive_name:sum(not x["within_gate"][view][archive_name] for x in replay)
                                     for archive_name in ARCHIVES} for view in VIEWS},
            "maximum_precise_A_B_full_relative_using_B":max(x["precise_A_B_full_relative_using_B"] for x in replay),
            "maximum_precise_AB_jointly_on_same_side_of_forward":sum(
                math.copysign(1., x["signed_relative_comparison"]["precise_A"]["archive_forward"])
                == math.copysign(1., x["signed_relative_comparison"]["precise_B"]["archive_forward"])
                for x in replay),
            "worst_by_comparison": {view:{ref:max(
                replay, key=lambda x:abs(x["signed_relative_comparison"][view][ref]))["packed_coordinate"]
                                         for ref in ARCHIVES} for view in VIEWS},
            "rows":replay,
        })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    require(not args.registration.exists() and not args.out.exists(), "Refusing to overwrite prior evidence")
    exact_self_test()
    plan, pre = registration(args)
    reports = walk_bank(plan)
    output = {
        "schema":"tdcii-v193-step065a-historical-weak-dyadic-splits-v1",
        "protocol_sha256":digest(CONFIG), "registration_sha256":digest(args.registration),
        "runner_sha256":digest(Path(__file__)),
        "phase_epoch_tcb_s":plan["phase_epoch_tcb_s"],
        "frozen_relative_gate":1e-10, "bands":reports,
        "source_failure_scope":"Comparisons are against registered variance aggregates. No old missing per-source values recovered or assumed.",
        "archival_forward_retarded_scope":"06.0.2 references are independent archived aggregate actions with forward and reverse source-order controls.",
        "legacy_canonical_scope":"Earlier 06.5a rebuilt-equivalence A is the canonical replay of missing batches and shares SHA-matching historical retained payloads. Its match to historical forward does not restore missing bytes.",
        "new_observation_draws":pre["new_observation_draws"],
        "held_out_physical_confirmation_opened":pre["held_out_physical_confirmation_opened"],
        "original_sha256_gate_passed":False,
        "sealed_streams":pre["sealed_streams"], "legacy_sampling":pre["legacy_sampling"],
    }
    write(args.out, output)


if __name__ == "__main__":
    main()
