#!/usr/bin/env python3
"""Reconcile CPU scenarios and signed A800 wall timers without new observations."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import runpy
from statistics import median
import tarfile

PIN = "96682c80b036a428efb0a7e82107760a76edc3a586b9f581f1b0ed9421888590"
PREFIX = Path("results/research/route-b")
FINAL = PREFIX / "v195-step065a-a800-handoff/final"
LEDGER = PREFIX / "v195-step065a-e-cost/cost-ledger.json"
STAGES = ("chart", "contraction", "coordinates")
# Read-only dependencies at the frozen Git revision.
TAIL_DEPENDENCIES = {
    "results/research/route-b/v194-step065a-tail-engineering/cost-frontier.json":
        "d7365444b530172c7252fe77d71e135ee033720fc1a5a8139bd115a4350f1330",
    "results/research/route-b/v194-step065a-bc-readiness/c-a012-candidate-receipt.json":
        "faa55df9a131af8f9251a549df1f1d382204a84affbf6ea0917dec7f4f631beb",
    "scripts/research/route-b/audit-tdcii-v194-step065a-tail-feasibility.py":
        "ccdf2f9b3ae32ec62e8454d2937bff63d73b8efe33885bf5a2edf9a770a43622",
    "results/research/route-b/v194-step065a-tail-engineering/projection-receipt.json":
        "1181285801cefbec6002d0be4761a2331c669a11ca8b54d5507c6d4349fc7c04",
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def verify_protocol(repo, plan):
    raw = plan.read_bytes()
    require(digest(raw) == PIN, "Changed umbrella protocol")
    protocol = json.loads(raw)
    for path, expected in (protocol["pinned_sha256"] | TAIL_DEPENDENCIES).items():
        require(digest((repo / path).read_bytes()) == expected, f"Changed pinned input {path}")
    return protocol


def archived_walls(repo):
    handoff = load(repo / FINAL / "numerical-handoff.json")
    require(handoff["numerical_handoff_issued"] and not handoff["formal_streams_opened"], "Missing approved numeric handoff")

    source_receipt = (repo / FINAL / "origin-rehash.json").read_bytes()
    require(digest(source_receipt) == handoff["independent_origin_rehash_sha256"],
            "Source-side rehash does not match the signed handoff")
    source = json.loads(source_receipt)
    require(source["snapshot_capture_sha256"] == handoff["snapshot_capture_sha256"],
            "Source-side rehash scope")
    signed = {row["center"]: row for row in handoff["original_byte_audit"]["rows"]}
    require(set(signed) == {f"a-{i:03d}" for i in range(52)}, "Missing centre")
    members = {}
    with tarfile.open(repo / FINAL / "evidence.tar.gz", "r|gz") as stream:
        for item in stream:
            parts = item.name.split("/")
            if not item.isfile() or parts[:2] != ["status", "production"]:
                continue
            if len(parts) == 6 and parts[4] in STAGES and parts[5] in {"timing.json", "checkpoint.json"}:
                require(item.name not in members, "Duplicate stage file")
                members[item.name] = stream.extractfile(item).read()
    require(len(members) == 52 * len(STAGES) * 2, "Incomplete stage artifacts")

    centers = []
    for center in sorted(signed):
        row = signed[center]
        worker = int(center[-1]) % 2
        wall = {}
        for stage in STAGES:
            folder = f"status/production/worker-{worker}/{center}/{stage}"
            checkpoint = members[f"{folder}/checkpoint.json"]
            metadata = json.loads(checkpoint)
            raw = members[f"{folder}/timing.json"]
            require(
                metadata["center"] == center and metadata["stage"] == stage
                and digest(checkpoint) == source["centers"][center][stage]["checkpoint_sha256"]
                and digest(raw) == metadata["artifacts_sha256"]["timing.json"],
                f"Bad stage timer at {center}/{stage}",
            )
            elapsed = json.loads(raw)["wall_seconds"]
            require(math.isfinite(elapsed) and elapsed > 0, "Invalid elapsed time")
            wall[stage] = elapsed
        require(row["completed_stages"] == list(STAGES), f"Bad stage roster {center}: {row['completed_stages']}")
        centers.append(dict(center=center, layer=row["layer"], original_pass=row["passed"],
                            stage_wall_seconds=wall, stage_total_wall_seconds=sum(wall.values()),
                            journal_compute_wall_seconds=row["compute_wall_seconds"],
                            journal_interrupted_wall_seconds=row["interrupted_wall_seconds"],
                            journal_reuse_validation_wall_seconds=row["reuse_validation_wall_seconds"]))

    def distribution(rows):
        return {key: {"minimum": min(values), "median": median(values), "maximum": max(values)}
                for key, values in rows.items()}

    by_layer = defaultdict(list)
    for row in centers:
        by_layer[row["layer"]].append(row["stage_total_wall_seconds"])
    require(len(by_layer) == 13 and all(len(rows) == 4 for rows in by_layer.values()), "Incorrect strata")
    by_stage = {s: [item["stage_wall_seconds"][s] for item in centers] for s in STAGES}
    totals = [item["stage_total_wall_seconds"] for item in centers]
    return dict(centers=centers, timer_hashes_checked=len(members) // 2,
                wall_seconds_by_stage=distribution(by_stage), wall_seconds_total=distribution({"sum": totals})["sum"],
                wall_seconds_by_layer=distribution(by_layer), formal_cpu_seconds_per_center=None)


def without_cpu(value):
    if isinstance(value, dict):
        return {k: without_cpu(v) for k, v in value.items() if not k.startswith("cpu_")}
    if isinstance(value, list):
        return [without_cpu(v) for v in value]
    return value


def accounting(repo, inputs, protocol):
    ledger = load(repo / LEDGER)
    require((inputs / "ledger-replay.json").read_bytes() == (repo / LEDGER).read_bytes(), "Ledger replay mismatch")
    fresh_tail = load(inputs / "tail-stream.json")
    archived_tail = load(repo / "docs/research-plan/route-ab/v1.9.6-audit/tail_stream.json")
    require(without_cpu(fresh_tail) == without_cpu(archived_tail), "Tail verifier changed an endpoint")
    archived_projection = load(repo / PREFIX / "v194-step065a-tail-engineering/projection-receipt.json")
    projection = load(inputs / "projection-repeat.json")
    replay = load(inputs / "archive-repeat.json")
    require(projection["fixture"] == archived_projection["fixture"]
            and projection["forced_complete_observation_fallback"] == archived_projection["forced_complete_observation_fallback"]
            and all(projection["checkpoint"]["rejected"].values()), "Projection replay scope or guard mismatch")
    for field in ("pairs", "marginal_indicators", "joint_indicators", "marginal_mismatches", "joint_mismatches"):
        require(projection["same_key_oracle"][field] == archived_projection["same_key_oracle"][field], field)
    require(replay["passed"] and replay["paired_g_p_observations_checked"] == 64
            and not replay["same_chart_raw_vs_projected_recomputed"], "Archived projection status")
    gate = protocol["unchanged_gates"]["tail"]
    tail_width = gate["family_alpha"] / (2 * gate["probability_endpoints"])
    min_draws = math.ceil(gate["minimum_expected_draws_per_adjusted_tail"] / tail_width)
    require(gate["draws_per_layer"] >= min_draws, "Bootstrap depth too small")
    timing = projection["timings"]
    cpu = lambda row: row["cpu_seconds"]["median"]
    setup = cpu(timing["factor_or_chart_setup"]) + cpu(timing["source_projection_cache"])
    fallback = cpu(timing["full_reference_or_fallback"]["forced_single_draw"])
    archived_bootstrap = repo / PREFIX / "v194-step065a-tail-engineering/cost-frontier.json"
    frontier = load(archived_bootstrap)
    rate = frontier["analytic_matched_gaussian_reference"]["f395-0"]["joint_probability"]
    helper_path = repo / "scripts/research/route-b/audit-tdcii-v194-step065a-tail-feasibility.py"
    count = runpy.run_path(str(helper_path))["clustered_count_sensitivity"]
    budget = gate["cpu_core_hours"] * 3600
    history = load(repo / PREFIX / "v194-step065a-bc-readiness/c-a012-candidate-receipt.json")
    physical_proxy = history["timing"]["candidate_cpu_seconds"]
    rows = []
    for row in ledger["sensitivity_proposals"]:
        n, r = row["centers_per_layer"], row["pairs_per_center"]
        centers = n * gate["layers"]
        pairs = centers * r
        require(centers == row["centers_all_layers"] and pairs == row["pairs_all_layers"], "Kept registration counts changed")
        batch = min(r, 128)
        hot = cpu(timing["draws"][str(batch)]["combined_fast_path"]) / batch
        partial = centers * setup + pairs * hot
        measured = row["measured_bootstrap_six_endpoint_cpu_seconds_per_layer"]
        if measured is not None:
            partial += gate["layers"] * measured
        allowances = []
        for f in protocol["worklines"]["tail"]["sensitivity_fallback"]:
            residual = budget - partial - pairs * f * fallback
            allowances.append(dict(fallback_assumption=f, remaining_cpu_hours=residual/3600,
                                   additional_cpu_seconds_per_center=residual/centers))
        powers = []
        for rho in protocol["worklines"]["tail"]["sensitivity_icc"]:
            val = count(n, r, rate, rho, gate["min_events"], gate["min_event_centers"])
            p = val["probability_of_both_count_gates"]
            powers.append(dict(icc=rho, marginal_both_count_gates=p,
                               joint_if_independent_layers=p**gate["layers"],
                               log10_joint_if_independent_layers=gate["layers"]*math.log10(p) if p else None,
                               effective_pairs=n*r/(1+(r-1)*rho)))
        rows.append(dict(centers_per_layer=n, repeats=r, centers_all_layers=centers, pairs_all_layers=pairs,
                         original_partial_cpu_hours=row["synthetic_cost_components_cpu_core_hours"]["median"],
                         replayed_partial_cpu_hours=partial/3600,
                         archived_six_endpoint_cpu_s_per_layer=measured, fallback_and_cost=allowances,
                         count_conditions=powers, physical_total_cpu_hours_upper=None,
                         historical_coordinate_only_proxy_cpu_hours=centers*physical_proxy/3600,
                         admitted=False))
    expected_roster = {tuple(t) for t in protocol["worklines"]["tail"]["candidate_center_repeat"]}
    require({(r["centers_per_layer"], r["repeats"]) for r in rows} == expected_roster, "Grid roster")
    return dict(scope="read-only archive and synthetic controls",
                prior_ledger_byte_identical=True, synthetic_family_endpoint_replay=fresh_tail["exact_match"],
                supporting_sha256=TAIL_DEPENDENCIES,
                fresh_receipts_sha256={name:digest((inputs/name).read_bytes()) for name in
                    ("ledger-replay.json","projection-repeat.json","archive-repeat.json","tail-stream.json")},
                observed_cpu=dict(setup_and_projection_cache=setup, forced_fallback=fallback,
                                  synthetic_fixture_generation=cpu(timing["one_time_fixture_generation_including_seven_half_grams"]),
                                  checkpoint_fixture_cycle=cpu(timing["checkpoint_io_or_archive_read"]),
                                  reference_timing_excluded_from_physical_budget=True),
                full_resample=dict(draws_per_layer=gate["draws_per_layer"], min_draws_for_probability_tail=min_draws,
                                   expected_probability_tail_draws=gate["draws_per_layer"]*tail_width,
                                   expected_amplitude_tail_draws=gate["draws_per_layer"]*gate["family_alpha"]/(2*gate["amplitude_endpoints"]),
                                   eligible_full_family_cpu_measurement=None),
                synthetic_budget_scope="Medians from repeated synthetic projection. Adds archived six-endpoint timings where available. No extrapolation of a six-endpoint cost to full-family timing.",
                gaussian_joint_rate_used_in_sensitivity=rate, conditional_13_layer_grid=rows,
                historic_cpu_proxy_coordinate_only_s=physical_proxy,
                missing_physical_components=[r["component"] for r in ledger["full_cost_components"]
                                             if r["physical_cpu_seconds_bound"] is None],
                all_cost_upper_certified=False, process_complete_for_synthetic_and_archive=True,
                signed_physical_design=None, may_open_development_b=False,
                held=protocol["held"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    protocol = verify_protocol(args.root, args.protocol)
    result = accounting(args.root, args.inputs, protocol)
    result["historical_wall_reconciliation"] = archived_walls(args.root)
    with args.out.open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
