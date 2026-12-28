#!/usr/bin/env python3
"""Replay Triangle in frozen order and compare exact source power before whitening."""

import argparse
from fractions import Fraction
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path
import platform
import runpy
from time import perf_counter

import numpy as np

ROOT = Path("results/research/route-b")
SCRIPTS = Path("scripts/research/route-b")
CONFIG = Path("configs/research/route-b/v193-step065a")
ARCHIVE = ROOT / "v193-step063/source-bank.json"
PREVIOUS = ROOT / "v193-step065a-spatial-whitening-recheck/spatial-matched-weak.json"
THRESHOLD = Fraction(1, 10**10)
RUNNER = Path(__file__)
POWER_GROUPS = (
    "triangle_retained", "triangle_missing", "original_retained",
    "spatial_missing_a", "spatial_missing_b",
)
REFERENCES = {
    k: ROOT / f"v193-step0602/population-{k}/streamed-actions.npz"
    for k in ("forward", "retarded")
}
CONTROL_FILES = tuple(f"coefficients/batch-{i:04}.npz" for i in (8, 20, 49, 53, 267, 400))
CUSTODY = ("development_b", "confirmation_a", "confirmation_b")


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def require(check, message):
    if not check:
        raise ValueError(message)


def write(path, result):
    with path.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


def frozen_registration(bank):
    actions = [*REFERENCES.values(), *(p.with_suffix(".json") for p in REFERENCES.values())]
    dependencies = [
        ARCHIVE, PREVIOUS, *actions,
        ROOT / "v193-step065a-historical-common-bias/historical-canonical-replay.json",
        ROOT / "v193-step065a-historical-common-bias/legacy-payload-persistence-rejection.json",
        ROOT / "v193-step065a-numerical-repair/input-rejection.json",
        CONFIG / "historical-common-bias.json", CONFIG / "spatial-whitening-recheck.json",
        CONFIG / "legacy-origin-fine-gram.json",
        SCRIPTS / "audit-tdcii-v193-step065a-historical-replay.py",
        SCRIPTS / "build-tdcii-v193-step0604-physical.py",
        SCRIPTS / "audit-tdcii-v193-step0602-population.py",
        SCRIPTS / "verify-tdcii-v19-step02.py", SCRIPTS / "verify-tdcii-v19-step01.py",
        SCRIPTS / "verify-tdcii-v193-step065a-weak-coordinate-exact.py",
        Path("src/sgwb_diffusion/physics/tdcii_convergence.py"),
        Path("external/triangle-simulator/Triangle/TDIFly.py"),
        Path("external/triangle-simulator/Triangle/Orbit.py"),
    ]
    for name in ("foreground.py", "tdcii_cw_response.py"):
        dependencies.append(Path("src/sgwb_diffusion/physics") / name)
    return {
        "schema": "tdcii-v193-065a-triangle-matched-replay-freeze-v1",
        "runner_sha256": digest(RUNNER),
        "inputs": {p.as_posix(): digest(p) for p in dependencies},
        "spatial_banks": {s: digest(bank / f"path-{s}/source-bank.json") for s in "ab"},
        "control_batches": list(CONTROL_FILES),
        "bands": {"0": {"batch_count": 50, "source_count": 24501, "weak_coordinates": 112},
                  "1": {"batch_count": 351, "source_count": 155935, "weak_coordinates": 108}},
        "total_relative_gate": float(THRESHOLD), "unchanged_cholesky_budget": 2e-11,
        "new_observation_draws": 0, "held_out_physical_confirmation_opened": False,
        "original_sha256_gate_passed": False, "formal_52_started": False,
        "sealed_streams": list(CUSTODY),
        "legacy_sampling": {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True},
    }


def dyad(n, exponent=-2149):
    if n:
        trailing = (n & -n).bit_length() - 1
        n >>= trailing
        exponent += trailing
    return [hex(n), exponent]


def load_coefficients(root, record, cols, rows, ids):
    path = root / record["file"]
    require(digest(path) == record["sha256"], f"Changed coefficient {path}")
    with np.load(path, allow_pickle=False) as data:
        arrays = data["cosine"], data["sine"]
        require(np.array_equal(data["columns"], cols) and np.array_equal(data["source_rows"], rows)
                and np.array_equal(data["source_ids"], ids)
                and all(x.dtype == np.float64 and x.shape == (len(rows), len(cols)) and
                        np.isfinite(x).all() for x in arrays),
                f"Changed coordinate packing {path}")
    return arrays


def norm_check(a, reference, ids):
    discrepancy = np.sum((a[0] - reference[0])**2 + (a[1] - reference[1])**2, axis=1)
    denominator = np.sum(reference[0]**2 + reference[1]**2, axis=1)
    require(np.all(denominator > 0), "Nonpositive full coefficient norm")
    ratio = np.sqrt(discrepancy / denominator)
    imax = int(ratio.argmax())
    return {"sources_over_gate": int(np.sum(ratio > float(THRESHOLD))),
            "source_norm_maximum_relative": float(ratio[imax]),
            "largest_difference_source_id": int(ids[imax]),
            "coefficient_element_differences": int(sum(
                np.count_nonzero(x.view(np.uint64) != y.view(np.uint64))
                for x, y in zip(a, reference, strict=True)))}


def powers(coef, compact, units):
    if not len(compact):
        return []
    c, s = [np.ascontiguousarray(x[:, compact].T).view(np.uint64) for x in coef]
    return [sum(units(a, b) for a, b in zip(cr, sr, strict=True))
            for cr, sr in zip(c, s, strict=True)]


def row_power_diagnostics(candidate, reference, cols, units):
    values, targets = (powers(x, np.arange(len(cols)), units) for x in (candidate, reference))
    pos = [i for i, q in enumerate(targets) if q > 0]
    relative = [Fraction(values[i]-targets[i], targets[i]) for i in pos]
    return {"positive_coordinate_count": len(pos),
            "failures": sum(abs(x) > THRESHOLD for x in relative),
            "max_relative": float(max(map(abs, relative))),
            "zeros_changed": [int(col) for col, x, y in zip(cols, values, targets, strict=True) if x and not y]}


def finish_band(band, records, recon, controls, totals, keys, vtargets, meta, rows_count):
    rows = []
    errors = {k: [] for k in (
        "triangle_full_vs_forward", "triangle_full_vs_retarded",
        "original_retained_plus_triangle_missing_vs_forward",
        "original_retained_plus_triangle_missing_vs_retarded",
        "spatial_a_vs_forward", "spatial_b_vs_forward",
        "spatial_a_vs_retarded", "spatial_b_vs_retarded",
        "triangle_missing_to_spatial_a_vs_forward", "triangle_missing_to_spatial_b_vs_forward",
        "triangle_retained_to_original_retained_vs_forward")}
    for k, coord in enumerate(keys):
        fwd = vtargets["forward"][band][k]
        rd = vtargets["retarded"][band][k]
        t = {g: totals[g][k] for g in POWER_GROUPS}
        require(fwd > 0 and rd > 0, "Zero reference at registered coordinate")
        l = t["triangle_retained"] + t["triangle_missing"]
        mixed = t["original_retained"] + t["triangle_missing"]
        a = t["original_retained"] + t["spatial_missing_a"]
        b = t["original_retained"] + t["spatial_missing_b"]
        rel = {
            "triangle_full_vs_forward": Fraction(l-fwd, fwd),
            "triangle_full_vs_retarded": Fraction(l-rd, rd),
            "original_retained_plus_triangle_missing_vs_forward": Fraction(mixed-fwd, fwd),
            "original_retained_plus_triangle_missing_vs_retarded": Fraction(mixed-rd, rd),
            "spatial_a_vs_forward": Fraction(a-fwd, fwd),
            "spatial_b_vs_forward": Fraction(b-fwd, fwd),
            "spatial_a_vs_retarded": Fraction(a-rd, rd),
            "spatial_b_vs_retarded": Fraction(b-rd, rd),
            "triangle_missing_to_spatial_a_vs_forward": Fraction(a-mixed, fwd),
            "triangle_missing_to_spatial_b_vs_forward": Fraction(b-mixed, fwd),
            "triangle_retained_to_original_retained_vs_forward": Fraction(mixed-l, fwd),
        }
        require(rel["triangle_full_vs_forward"] + rel["triangle_retained_to_original_retained_vs_forward"]
                == rel["original_retained_plus_triangle_missing_vs_forward"], "Invalid decomposition")
        for side in "ab":
            require(rel["original_retained_plus_triangle_missing_vs_forward"]
                    + rel[f"triangle_missing_to_spatial_{side}_vs_forward"]
                    == rel[f"spatial_{side}_vs_forward"], "Invalid source covariance attribution")
        require(recon[k]["retained"] == dyad(t["original_retained"])
                and recon[k]["spatial_replacement_a"] == dyad(t["spatial_missing_a"])
                and recon[k]["spatial_replacement_b"] == dyad(t["spatial_missing_b"]),
                f"Independent raw dyadic reconstruction disagrees at {band}/{coord}")
        for key, x in rel.items():
            errors[key].append(x)
        rows.append({
            "packed_coordinate": int(coord),
            "decomposition": {k: dyad(v) for k, v in
                              {"historical_forward": fwd, "historical_retarded": rd, **t}.items()},
            "signed_relative_discrepancies": {k: float(v) for k, v in rel.items()},
        })
    report = {k: {"failures": sum(abs(x) > THRESHOLD for x in v),
                  "maximum_absolute_relative": float(max(map(abs, v))),
                  "maximum_at_packed_coordinate": int(keys[max(range(len(v)), key=lambda j: abs(v[j]))])}
              for k, v in errors.items()}
    return {"band": band, "batch_count": len(records), "source_count": rows_count,
            "original_payloads_available": sum(x["archive_original_available"] for x in records),
            "replay_archive_matches_available": sum(x["archive_original_available"] and
                                                    x["triangle_sha256_matches_archive"] for x in records),
            "replay_archive_matches_missing": [x["file"] for x in records if not x["archive_original_available"]
                                                and x["triangle_sha256_matches_archive"]],
            "diagnostic_triangle_coefficient_stream_sha256": meta["hash"].hexdigest(),
            "historical_coefficient_stream_sha256": meta["historical_stream"],
            "historical_stream_hash_matches": meta["hash"].hexdigest() == meta["historical_stream"],
            "registered_weak_coordinates": len(keys), "control_batches": controls,
            "summary": report, "weak_rows": rows, "batch_rows": records}


def run(bank, registration_path, out, payload_dir):
    start = perf_counter()
    registration = read(registration_path)
    require(registration == frozen_registration(bank), "Frozen inputs or source scope changed")
    old_guard = runpy.run_path(str(SCRIPTS / "audit-tdcii-v193-step065a-historical-replay.py"))
    historical_plan, historical_freeze = old_guard["guard_scope"]()
    exact = runpy.run_path(str(SCRIPTS / "verify-tdcii-v193-step065a-weak-coordinate-exact.py"))
    exact["verify_bit_decoder"]()
    units, store = exact["variance_units"], exact["stored_units"]
    producer = runpy.run_path(str(SCRIPTS / "build-tdcii-v193-step0604-physical.py"))
    context, old, kernel, dim, bins, _, ids, *_ = producer["layout_setup"]()
    archived = read(ARCHIVE)
    plans = {s: read(bank / f"path-{s}/source-bank.json") for s in "ab"}
    require(archived["source_ids_sha256"] == sha256(np.ascontiguousarray(ids, dtype="<i8")).hexdigest()
            and all(plans[s]["source_ids_sha256"] == archived["source_ids_sha256"]
                    and plans[s]["phase_epoch_tcb_s"] == archived["phase_epoch_tcb_s"] == 0
                    for s in "ab"), "Frozen roster or phase epoch moved")
    prior = read(PREVIOUS)
    controls = {x["file"]: (i, x) for i, x in enumerate(prior["benchmark_batches"])}
    require(set(controls) == set(CONTROL_FILES), "Six SHA control registration changed")
    keys = {x["band_index"]: [r["packed_coordinate"] for r in x["rows"]] for x in prior["weak_bands"]
            if x["band_index"] in (0, 1)}
    old_dyads = {x["band_index"]: [r["exact_phase_subgroup_dyads"] for r in x["rows"]]
                 for x in prior["weak_bands"] if x["band_index"] in (0, 1)}
    expected = {}
    for role, path in REFERENCES.items():
        with np.load(path, allow_pickle=False) as ref:
            require(np.array_equal(ref["bins"], bins), "Unexpected historic frequency bins")
            expected[role] = {b: [store(x) for x in ref["diagonal_by_band"][b, keys[b]]] for b in (0, 1)}
    fwd_meta = read(REFERENCES["forward"].with_suffix(".json"))
    meta = {b: {"hash": sha256(), "historical_stream": fwd_meta["unweighted_band_factor_fingerprints"][b]}
            for b in (0, 1)}
    totals = {b: {g: [0] * len(keys[b]) for g in POWER_GROUPS} for b in (0, 1)}
    columns_by_band = {b: {col: i for i, col in enumerate(keys[b])} for b in (0, 1)}
    records, control_records = ({b: [] for b in (0, 1)} for _ in range(2))
    missing = set(historical_plan["frozen_replacement_files"])
    touched = np.zeros(len(ids), dtype=bool)
    generator = old["coefficient_batches"]
    generator.__globals__["DIM"] = dim
    payload_dir.mkdir(exist_ok=False, parents=True)
    for j, (b, selected, cols, pos, neg) in enumerate(generator(context, kernel, np.arange(len(bins)))):
        if b > 1:
            break
        original = archived["coefficient_files"][j]
        name = original["file"]
        require(original["band_index"] == b and original["count"] == len(selected)
                and not touched[selected].any(), f"Original producer batch order mismatch {name}")
        touched[selected] = True
        c, s = (old["pack"](y).reshape(len(selected), -1) for y in (pos + neg, 1j * (pos - neg)))
        tri = c, s
        src_ids = ids[selected]
        for v, dtype in ((src_ids, "<i8"), (cols, "<i8"), (c, "<f8"), (s, "<f8")):
            meta[b]["hash"].update(np.ascontiguousarray(v, dtype=dtype))
        memo = BytesIO()
        np.savez(memo, columns=cols, source_rows=selected, source_ids=src_ids, cosine=c, sine=s)
        payload_sha = sha256(memo.getbuffer()).hexdigest()
        present = name not in missing
        rec = {"file": name, "source_count": len(selected),
               "archive_original_available": present, "archive_original_sha256": original["sha256"],
               "triangle_payload_sha256": payload_sha,
               "triangle_sha256_matches_archive": payload_sha == original["sha256"]}
        row_a, row_b = (plans[s]["coefficient_files"][j] for s in "ab")
        require(all(r["file"] == name and r["band_index"] == b and r["count"] == len(selected)
                    for r in (row_a, row_b)), f"Current candidate row mismatch {name}")
        lookup = columns_by_band[b]
        compact = [i for i, col in enumerate(cols) if col in lookup]
        exact_tri = powers(tri, compact, units)
        scans = {"triangle_retained" if present else "triangle_missing": exact_tri}
        if present:
            require(row_a["sha256"] == row_b["sha256"] == original["sha256"], "Available original custody changed")
            frozen = load_coefficients(bank / "path-a", original, cols, selected, src_ids)
            require(digest(bank / "path-b" / name) == original["sha256"], "Retained B bits changed")
            exact_archive = exact_tri if payload_sha == original["sha256"] else powers(frozen, compact, units)
            scans["original_retained"] = exact_archive
            rec["triangle_to_original"] = norm_check(tri, frozen, src_ids)
            if name in controls:
                i, ctrl = controls[name]
                require(ctrl["sha256"] == original["sha256"] and ctrl["count"] == len(selected)
                        and ctrl["band_index"] == b, "Historical control manifest changed")
                ctl = {"file": name, "source_count": len(selected),
                       "triangle_payload_sha256": payload_sha, "archive_original_sha256": original["sha256"],
                       "analysis_only": True, "triangle_to_original": rec["triangle_to_original"],
                       "triangle_to_original_packed_power": row_power_diagnostics(tri, frozen, cols, units),
                       "spatial_controls": {}}
                for role in "ab":
                    ctrl_root = bank / "replay-provenance" / f"job-{i}" / f"producer-{role}"
                    spatial = load_coefficients(ctrl_root, {"file": name,
                                                "sha256": ctrl["paths"][role]["rendered_sha256"]},
                                                cols, selected, src_ids)
                    cvals = powers(spatial, compact, units)
                    control_weak = [dyad(a-f) for a, f in zip(cvals, exact_archive, strict=True)]
                    archived_weak = ctrl["paths"][role]["registered_weak_dyadic_power_change"]
                    require(all(change == archived_weak[str(int(cols[k]))]
                                for k, change in zip(compact, control_weak, strict=True)),
                            "Spatial control weak-power difference changed")
                    ctl["spatial_controls"][role] = {
                        "spatial_to_original": norm_check(spatial, frozen, src_ids),
                        "triangle_to_spatial": norm_check(tri, spatial, src_ids),
                        "spatial_to_original_packed_power": row_power_diagnostics(spatial, frozen, cols, units),
                        "triangle_to_spatial_packed_power": row_power_diagnostics(tri, spatial, cols, units),
                        "spatial_payload_sha256": ctrl["paths"][role]["rendered_sha256"],
                    }
                ctl["weak_rows"] = [{"packed_coordinate": int(cols[k]), "triangle": dyad(p),
                                      "archive_original": dyad(q)} for k, p, q in
                                     zip(compact, exact_tri, exact_archive, strict=True)]
                control_records[b].append(ctl)
                path = payload_dir / Path(name).name
                path.write_bytes(memo.getbuffer())
                require(digest(path) == payload_sha, f"Control write SHA mismatch {name}")
        else:
            for role, row in zip("ab", (row_a, row_b), strict=True):
                co = load_coefficients(bank / f"path-{role}", row, cols, selected, src_ids)
                scans[f"spatial_missing_{role}"] = powers(co, compact, units)
                rec[f"triangle_to_rebuilt_{role}"] = norm_check(tri, co, src_ids)
            if payload_sha == original["sha256"]:
                path = payload_dir / Path(name).name
                path.write_bytes(memo.getbuffer())
                require(digest(path) == payload_sha,
                        f"Fresh replay witness write changed {name}")
        for group, results in scans.items():
            for k, power in zip(compact, results, strict=True):
                totals[b][group][lookup[int(cols[k])]] += power
        records[b].append(rec)
        if (j+1) % 20 == 0:
            print(f"Triangle {j+1}/401 band {b}", flush=True)
    checks = []
    for b in (0, 1):
        rows = sum(x["source_count"] for x in records[b])
        require(registration["bands"][str(b)] == {"batch_count": len(records[b]), "source_count": rows,
                                                 "weak_coordinates": len(keys[b])}
                and len(control_records[b]) == 3, "Incomplete historic replay coverage")
        checks.append(finish_band(b, records[b], old_dyads[b], control_records[b],
                                  totals[b], keys[b], expected, meta[b], rows))
    custody_keys = ("held_out_physical_confirmation_opened", "original_sha256_gate_passed",
                    "new_observation_draws", "formal_52_started", "sealed_streams", "legacy_sampling")
    write(out, {
        "schema": "tdcii-v193-065a-triangle-matched-replay-v1",
        "protocol_sha256": digest(registration_path), "historical_original_protocol_commit": historical_freeze,
        "runner_sha256": digest(RUNNER),
        "total_relative_gate": registration["total_relative_gate"], "bands": checks,
        "original_source_manifest_sha256": digest(ARCHIVE),
        "scope_note": "Absent original batches are compared against candidate forwards, never treated as exact historical coefficients. Fresh matching payload witnesses remain diagnostics only.",
        "known_answer_binary64_decoder_verified": True,
        "platform": {"python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform()},
        "runtime_seconds": perf_counter() - start, **{k: registration[k] for k in custody_keys},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bank", "registration", "out", "payload-dir"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        write(args.registration, frozen_registration(args.bank))
    else:
        run(args.bank, args.registration, args.out, args.payload_dir)


if __name__ == "__main__":
    main()
