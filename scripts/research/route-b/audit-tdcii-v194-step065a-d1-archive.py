#!/usr/bin/env python3
"""Read-only D1 amplitude, direction and capacity audit of archived development A."""

import argparse
from collections import Counter
import csv
from decimal import Decimal, ROUND_FLOOR, localcontext
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path, PurePosixPath
import tarfile


PIN = "9b6545e01f80d06d103e5a4aac39a517b1e2b5885d90d68f41b2784a2e9c1802"
SNAPSHOT = Path("results/research/route-b/v194-step065a-joint-whitening-progress/20261230-1527")
ORIGINAL = Path("results/research/route-b/v193-step065a")
SCALAR = Path("docs/research-plan/route-ab/v1.9.4-audit/evidence/scalar_diagnostic.csv")
FAMILIES = ("full", "direction", "diagonal", "mixed")
ARMS = tuple(f"{family}-{seed}" for family in ("B", "B_noDSM", "E_group")
             for seed in ("2612930742", "2612930743"))
RETIRED = {"development_b", "confirmation_a", "confirmation_b"}


def need(test, detail):
    if not test:
        raise ValueError(detail)


def fingerprint(data):
    return sha256(data).hexdigest()


def load(path, pin=None):
    data = path.read_bytes()
    if pin is not None:
        need(fingerprint(data) == pin, f"Archived input changed: {path}")
    return json.loads(data)


def hashed_member(archive, roster, rel, pin=None):
    key = PurePosixPath(rel)
    need(not key.is_absolute() and ".." not in key.parts, "Unsafe archive member")
    member = archive.getmember("status/" + str(key))
    need(member.isfile(), f"Archive member is not a regular file: {rel}")
    with archive.extractfile(member) as stream:
        raw = stream.read()
    digest = fingerprint(raw)
    if roster is not None:
        need(digest == roster[str(key)], f"Compact text inventory changed: {rel}")
    if pin is not None:
        need(digest == pin, f"Checkpoint link changed: {rel}")
    return json.loads(raw), digest


def no_new_work(row):
    return (row["new_observation_draws"] == 0
            and row["held_out_physical_confirmation_opened"] is False
            and set(row["sealed_streams"]) == RETIRED
            and row["legacy_sampling"] == {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True})


def outward(value, upper):
    candidate = float(value)
    rounded_wrong = value > Fraction(candidate) if upper else value < Fraction(candidate)
    return math.nextafter(candidate, math.inf if upper else -math.inf) if rounded_wrong else candidate


def bracket(pair):
    return [outward(pair[0], False), outward(pair[1], True)]


def product_ratio(a, b):
    need(0 < b[0] <= b[1], "Nonpositive scalar norm denominator")
    terms = [x / y for x in a for y in b]
    return min(terms), max(terms)


def sign(pair):
    if pair[0] > 0:
        return "positive"
    if pair[1] < 0:
        return "negative"
    return "crosses_zero"


def disjoint(left, right):
    return left[1] < right[0] or right[1] < left[0]


def mid(pair):
    return (pair[0] + pair[1]) / 2


def row_metrics(center, arm, family, model_norm, row, witness):
    q = Fraction(model_norm["low"]), Fraction(model_norm["high"])
    q_lower = Fraction(model_norm["q_lower"])
    need(0 < q_lower <= q[0] <= q[1] and row["q_lower"] == model_norm["q_lower"],
         f"Unbound original Q {center}/{arm}/{family}")
    radius = q_lower * (Fraction(row["white_relative_upper"]) +
                        Fraction(row["arithmetic_relative_upper"]))
    minus2c = Fraction(row["minus_2c"])
    c = -(minus2c + radius) / 2, -(minus2c - radius) / 2
    delta = q[0] - 2 * c[1], q[1] - 2 * c[0]
    supplied = tuple(map(Fraction, row["signed_loss"]["interval"]))
    need(supplied[0] <= delta[0] <= delta[1] <= supplied[1]
         and witness["old_interval"] == row["signed_loss"]["interval"]
         and witness["old_passed"] is row["passed"],
         f"Frozen signed enclosure changed {center}/{arm}/{family}")
    scale = product_ratio(c, q)
    # The nonnegative ray is feasible as a mathematical comparison. The actual
    # normalized density may have a stricter capacity or coefficient bound.
    c_min, c_max = max(Fraction(0), c[0]), max(Fraction(0), c[1])
    best = -c_max**2 / q[0], -c_min**2 / q[1]
    return {"q": q, "c": c, "delta": supplied, "scale": scale, "best": best,
            "c_mid": -minus2c / 2, "q_mid": mid(q)}


def serialize_metric(item):
    return {"q_interval": bracket(item["q"]), "physical_inner_interval": bracket(item["c"]),
            "original_delta_interval": bracket(item["delta"]), "original_delta_sign": sign(item["delta"]),
            "scalar_optimum_interval": bracket(item["scale"]),
            "best_nonnegative_ray_loss_interval": bracket(item["best"]),
            "q_mid": float(item["q_mid"]), "physical_inner_mid": float(item["c_mid"]),
            "tensor_change_mid": float(item["q_mid"] - 2 * item["c_mid"]),
            "unconstrained_tensor_scale_mid": float(item["c_mid"] / item["q_mid"]),
            "unconstrained_best_diagnostic_mid": -float(item["c_mid"]**2 / item["q_mid"])}


def archived_law_scopes(index, registry):
    """Inspect published receipts for the older chart without using its values as rebuilt results."""
    lines = (ORIGINAL / "SHA256SUMS").read_text().splitlines()
    sources = {}
    for line in lines:
        sha, name = line.split(maxsplit=1)
        need(name not in sources, "Duplicate original archive manifest path")
        sources[name] = sha
    old_geometry_rows = 0
    for entry in registry:
        ordinal = entry["ordinal"]
        name = f"development-a/center-{ordinal:03}.json"
        row = load(ORIGINAL / name, sources[name])
        need(row["center"] == entry and row["custody"]["stream"] == "development_a"
             and row["custody"]["held_out_physical_confirmation_opened"] is False,
             f"Older development archive registry mismatch: {entry['id']}")
        if entry["id"] in index and "f395-0" in row["windows"]:
            physical = row["windows"]["f395-0"].get("tensor", {}).get("physical", {})
            lo, hi = physical["full_norm"]
            need(0 <= lo <= hi and len(physical["axis_k4"]) == 256,
                 "Older chart direction diagnostic denominator changed")
            old_geometry_rows += 1
    return {
        "older_full_window_geometry_receipts": old_geometry_rows,
        "older_chart_has_256_axis_b_and_physical_norm_bounds": True,
        "older_chart_geometry_imported_as_rebuilt": False,
        "rebuilt_compact_has_certified_double_trace_and_24_probe_signed_contraction": True,
        "rebuilt_compact_releases_full_256_axis_physical_target_or_whole_tensor_norm": False,
        "interpretation": ("Disjoint certified full-tensor and 24-probe scalar optima establish "
                           "non-proportionality to the fixed candidate tensor. They do not distinguish "
                           "per-axis amplitude changes in the current span from a required basis rotation."),
    }


def terminal_stage(archive, text, ledger, registration):
    center = ledger["center"]
    root = f"production/worker-{registration['ordinal'] % 2}/{center}"
    terminal, terminal_pin = hashed_member(archive, text, f"{root}/receipt.json", ledger["receipt_sha256"])
    need(terminal["center"] == center and terminal["passed"] is ledger["passed"]
         and terminal["theta_sha256"] == registration["theta_sha256"] and no_new_work(terminal),
         f"Original terminal identity differs: {center}")
    blocks, checkpoint_shas, science = {}, {}, {}
    prior = ""
    ordered = ("chart", "contraction", "coordinates")
    observed_prior = set()
    for stage in ordered:
        base = f"{root}/{stage}"
        checkpoint, pin = hashed_member(archive, text, f"{base}/checkpoint.json",
                                        terminal["stage_checkpoint_sha256"][stage])
        need(checkpoint["center"] == center and checkpoint["stage"] == stage
             and checkpoint["theta_sha256"] == terminal["theta_sha256"]
             and checkpoint["raw_pair_sha256"] == terminal["raw_pair_sha256"]
             and checkpoint["bank_manifest_sha256"] == terminal["bank_manifest_sha256"]
             and no_new_work(checkpoint), f"Unbound chart lineage: {center}/{stage}")
        if prior:
            observed_prior.add(checkpoint["prior_checkpoint_sha256"])
            need(prior == checkpoint["prior_checkpoint_sha256"], f"Changed checkpoint prefix: {center}/{stage}")
        else:
            need(checkpoint["prior_checkpoint_sha256"] is None, f"Unexpected chart predecessor: {center}")
        checkpoint_shas[stage] = pin
        prior = pin
        names = {"chart": "science.json", "contraction": "model-geometry.json",
                 "coordinates": "coordinates.json"}
        name = names[stage]
        payload, _ = hashed_member(archive, text, f"{base}/{name}", checkpoint["artifacts_sha256"][name])
        witness, _ = hashed_member(archive, text, f"{base}/science.json",
                                   checkpoint["artifacts_sha256"]["science.json"])
        need(witness["center"] == center and no_new_work(witness),
             f"Changed numerical witness: {center}/{stage}")
        blocks[stage] = payload
        science[stage] = witness
    need(len(observed_prior) == 2, f"Incomplete checkpoint chain: {center}")
    science_pin = fingerprint(json.dumps(science, sort_keys=True, separators=(",", ":"),
                                         allow_nan=False).encode())
    need(science_pin == terminal["scientific_payload_sha256"]
         and blocks["coordinates"]["model_rows"] == science["coordinates"]["model_rows"]
         and blocks["contraction"]["rows"] == science["contraction"]["model_geometry"]["rows"],
         f"Terminal scientific payload does not match stage summary: {center}")
    return terminal_pin, checkpoint_shas, blocks


def trace_capacity(row, frozen):
    two = row["all_source_double_trace"]
    need(two["passed"] is True, "Original double-trace gate was not qualified")
    require = ("positive_minus_fourth_double_trace_coordinates_interval",
               "positive_minus_fourth_double_trace_direct_interval")
    first, second = (tuple(map(Fraction, two[key])) for key in require)
    combined = max(first[0], second[0]), min(first[1], second[1])
    need(0 < combined[0] <= combined[1], "Independent H intervals do not intersect")
    # Pi sums to one, so duplicating groups does not double the maximum.
    unit = 2 * Fraction(str(frozen["lambda"])) * Fraction(str(frozen["delta_cap"]))**4
    cap = unit * frozen["capacity_rank"]
    if combined[0] >= cap:
        verdict = "trace_capacity_strictly_insufficient"
    elif combined[1] < cap:
        verdict = "trace_cap_not_binding_at_observed_H"
    else:
        verdict = "trace_capacity_boundary_unresolved"
    minimum_rank = [int(bound // unit) + 1 for bound in combined]
    return {"physical_H_intersection": bracket(combined), "direct_H_interval": bracket(second),
            "coordinate_H_interval": bracket(first), "capacity_upper": float(cap),
            "capacity_classification": verdict, "minimum_rank_for_trace_interval": minimum_rank}


def classify(items):
    full, direction = items["full"], items["direction"]
    old = sign(full["delta"])
    if old == "positive" and full["scale"][0] > 0 and full["scale"][1] < Fraction(1, 2):
        evidence = "fixed_ray_overcorrected_and_can_improve_by_scalar_shrinkage"
    elif old == "negative" and full["scale"][0] > 1:
        evidence = "current_improvement_and_further_fixed_ray_amplification_possible"
    elif old == "negative" and 0 < full["scale"][0] <= full["scale"][1] < 1:
        evidence = "current_improvement_and_further_fixed_ray_shrinkage_possible"
    else:
        evidence = "no_strict_scalar_amplitude_classification"
    return evidence, disjoint(full["scale"], direction["scale"])


def prior_audit(rows):
    with SCALAR.open(newline="") as handle:
        previous = list(csv.DictReader(handle))
    found = 0
    maximum = 0.0
    for old in previous:
        center, model = old["center"], old["model"]
        if center not in rows or not rows[center].get("arms"):
            continue
        current = rows[center]
        full = current["arms"][model]["metrics"]["full"]
        need(str(current["original_pass"]) == old["original_numeric_pass"],
             f"Original published verdict changed: {center}")
        pairs = (("q_mid", "Q_mid"), ("physical_inner_mid", "physical_inner_mid"),
                 ("tensor_change_mid", "tensor_change_mid"),
                 ("unconstrained_tensor_scale_mid", "unconstrained_tensor_scale"),
                 ("unconstrained_best_diagnostic_mid", "unconstrained_best_diagnostic"))
        comparisons = [(float(old[old_key]), full[new_key]) for new_key, old_key in pairs]
        comparisons.append((float(old["H_P_lower"]), current["physical_H"]["direct_H_interval"][0]))
        for previous_number, current_number in comparisons:
            ratio = abs(previous_number - current_number) / max(abs(previous_number), abs(current_number), 1e-300)
            maximum = max(maximum, ratio)
            need(ratio <= 2e-13, f"Earlier scalar diagnostic not reproduced: {center}/{model}")
        found += 1
    need(found == len(previous) == 120, "Unexpected overlap with earlier fixed-ray scalar archive")
    return {"matched_center_arm_records": found, "compared_numbers": found * 6, "max_relative_difference": maximum}


def aggregate_checks(rows, ledger, layers, frozen):
    """Reconcile the stratified denominator and check strict capacity with decimal arithmetic."""
    ledger_counts = Counter((entry["layer"], entry["passed"]) for entry in ledger.values())
    capacity = []
    with localcontext() as ctx:
        ctx.prec = 80
        unit = 2 * Decimal(str(frozen["lambda"])) * Decimal(str(frozen["delta_cap"]))**4
        cap = unit * frozen["capacity_rank"]
        for layer_name, layer in layers.items():
            accepted = ledger_counts[(layer_name, True)]
            rejected = ledger_counts[(layer_name, False)]
            pending = ledger_counts[(layer_name, None)]
            need(len(layer["terminal_centers"]) == accepted + rejected
                 and len(layer["pending_centers"]) == pending
                 and len(layer["registered_centers"]) == accepted + rejected + pending,
                 f"Disagreement with independently counted ledger layer {layer_name}")
            layer["original_pass_count"] = accepted
            layer["original_fail_count"] = rejected
            layer["pending_count"] = pending
            for center in layer["terminal_centers"]:
                witness = rows[center]["physical_H"]
                low, high = map(Decimal.from_float, witness["physical_H_intersection"])
                need(float(cap) == witness["capacity_upper"], "Separate capacity calculation differs")
                expected = [int((x / unit).to_integral_value(rounding=ROUND_FLOOR)) + 1
                            for x in (low, high)]
                need(expected == witness["minimum_rank_for_trace_interval"],
                     f"Separate strict-rank floor differs: {center}")
                insufficient = low >= cap
                need(insufficient == (center in layer["trace_cap_insufficient"]),
                     f"Separate lower-bound trace comparison differs: {center}")
                capacity.extend([center] if insufficient else [])
    return {"capacity_exact_decimal": str(cap), "capacity_obstruction_centers": capacity,
            "independently_reconciled_layer_count": len(layers),
            "terminal_trace_recalculations": sum(len(x["terminal_centers"]) for x in layers.values())}


def compare_dsm(rows):
    """Same-center, same-seed comparison with separation of archived score enclosures."""
    report = {}
    for seed in ("2612930742", "2612930743"):
        comparisons = {name: {"B_lower_full_loss": 0, "B_noDSM_lower_full_loss": 0,
                              "intervals_overlap": 0}
                       for name in ("all_terminal", "original_pass_only")}
        for row in rows.values():
            if "arms" not in row:
                continue
            dsm, control = (row["arms"][f"{name}-{seed}"]["metrics"]["full"]["original_delta_interval"]
                            for name in ("B", "B_noDSM"))
            label = ("B_lower_full_loss" if dsm[1] < control[0]
                     else "B_noDSM_lower_full_loss" if control[1] < dsm[0]
                     else "intervals_overlap")
            comparisons["all_terminal"][label] += 1
            if row["original_pass"]:
                comparisons["original_pass_only"][label] += 1
        report[seed] = comparisons
    return report


def run(args):
    protocol = load(args.protocol, PIN)
    pins = protocol["input_sha256"]
    for relative, pin in pins.items():
        need(fingerprint(Path(relative).read_bytes()) == pin, f"Changed registered input: {relative}")
    cfg = protocol["d1"]
    registry = load(ORIGINAL / "development-a-registry.json")["centers"]
    status = load(SNAPSHOT / "latest-status.json")
    joint = load(SNAPSHOT / "latest-joint.json")
    ledger = {item["center"]: item for item in status["ledger"]}
    strata = Counter(row["layer"] for row in registry)
    need(len(registry) == len(ledger) == cfg["centers"]
         and len(strata) == cfg["layers"] and set(strata.values()) == {cfg["centers_per_layer"]}
         and set(ledger) == set(joint["centers"]) == {row["id"] for row in registry},
         "Changed complete roster or strata")
    rows = {}
    associations = Counter()
    with tarfile.open(SNAPSHOT / "status.tar.gz") as archive:
        capture, pin = hashed_member(archive, None, "status-capture.json", status["capture_sha256"])
        need(pin == joint["snapshot_capture_sha256"] and no_new_work(capture),
             "Wrong committed status or scope")
        text = capture["text_sha256"]
        for registration in registry:
            center = registration["id"]
            old = ledger[center]
            joint_row = joint["centers"][center]
            need(old["layer"] == registration["layer"] and old["passed"] is joint_row["original_pass"],
                 "Original snapshot and supplemental roster mismatch")
            status_value = "original_pass" if old["passed"] is True else (
                "original_fail" if old["passed"] is False else (
                    "in_progress_at_capture" if old["completed_stages"] else "not_started_at_capture"))
            associations[status_value] += 1
            row = {"center": center, "layer": old["layer"], "status": status_value,
                   "original_pass": old["passed"], "completed_stages": old["completed_stages"]}
            rows[center] = row
            if old["passed"] is None:
                continue
            terminal_pin, stage_pins, blocks = terminal_stage(archive, text, old, registration)
            coordinates = blocks["coordinates"]
            need(coordinates["source_count"] == 218547 and coordinates["coefficient_batches"] == 720
                 and coordinates["distinct_directions"] == 24 and coordinates["model_count"] == len(ARMS)
                 and coordinates["cells_passed"] is True, f"Frozen original dimensions differ for {center}")
            row.update({"terminal_sha256": terminal_pin, "checkpoint_sha256": stage_pins,
                        "physical_H": trace_capacity(coordinates, cfg), "arms": {}})
            for arm in ARMS:
                original = coordinates["model_rows"][arm]
                geo = blocks["contraction"]["rows"][arm]
                witnessed = joint_row["original_model_witness_rows"][arm]
                measurements = {family: row_metrics(center, arm, family, geo[family],
                                                   original[family], witnessed[family]) for family in FAMILIES}
                amplitude, nonprop = classify(measurements)
                row["arms"][arm] = {"amplitude_diagnosis": amplitude,
                                    "full_and_probe_scalar_optima_disjoint": nonprop,
                                    "metrics": {family: serialize_metric(m) for family, m in measurements.items()}}
    need(associations["original_pass"] == cfg["original_pass"] and
         associations["original_pass"] + associations["original_fail"] == cfg["full_terminal_snapshot"]
         and [k for k, item in rows.items() if item["original_pass"] is False] == cfg["original_failures"],
         "Original numerical status counts changed")
    diagnostics = Counter()
    layers = {}
    for row in rows.values():
        layer = layers.setdefault(row["layer"], {"registered_centers": [], "terminal_centers": [],
                                                "pending_centers": [], "trace_cap_insufficient": []})
        layer["registered_centers"].append(row["center"])
        if "arms" not in row:
            layer["pending_centers"].append(row["center"])
            continue
        layer["terminal_centers"].append(row["center"])
        if row["physical_H"]["capacity_classification"] == "trace_capacity_strictly_insufficient":
            layer["trace_cap_insufficient"].append(row["center"])
        for arm, details in row["arms"].items():
            diagnostics[(arm, "terminal")] += 1
            diagnostics[(arm, details["amplitude_diagnosis"])] += 1
            diagnostics[(arm, "original_full_worse")] += details["metrics"]["full"]["original_delta_sign"] == "positive"
            diagnostics[(arm, "full_and_probe_scalar_optima_disjoint")] += details["full_and_probe_scalar_optima_disjoint"]
            diagnostics[(arm, "original_full_better")] += details["metrics"]["full"]["original_delta_sign"] == "negative"
            if row["original_pass"]:
                diagnostics[(arm, "original_pass_full_worse")] += details["metrics"]["full"]["original_delta_sign"] == "positive"
                diagnostics[(arm, "original_pass_full_better")] += details["metrics"]["full"]["original_delta_sign"] == "negative"
    independently_reconciled = aggregate_checks(rows, ledger, layers, cfg)
    report = {
        "schema": protocol["schema"], "protocol_sha256": PIN, "scope": "rebuilt_chart_archive_diagnostic_only",
        "implementation_sha256": fingerprint(Path(__file__).read_bytes()),
        "snapshot_cutoff_utc": status["capture_cutoff_utc"], "snapshot_capture_sha256": pin,
        "status_counts": dict(associations), "full_endpoint_count": cfg["full_terminal_snapshot"] * len(ARMS),
        "original_failures_retained": cfg["original_failures"], "registered_strata": layers,
        "aggregate_check": independently_reconciled,
        "same_center_dsm_comparison": compare_dsm(rows),
        "armed_summary": {arm: {k: n for (name, k), n in diagnostics.items() if name == arm} for arm in ARMS},
        "prior_published_scalar_reconciliation": prior_audit(rows),
        "archive_direction_evidence": archived_law_scopes(rows, registry), "centers": rows,
        "held": protocol["held"],
    }
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("52 registered / 28 terminal centers; prior 120 fitted-ray published scalars reconciled.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
