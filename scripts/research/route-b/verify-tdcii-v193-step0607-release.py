#!/usr/bin/env python3
"""Audit the 06.0.7 release with independently reconstructed checkpoint prefixes."""

import argparse
from hashlib import file_digest
from importlib import import_module
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from tdcii_item05_confirm_stats import compare


PROTOCOL = Path("configs/research/route-b/v193-step0607/protocol.json")
ROOT = Path("results/research/route-b/v193-step0607")
TRACK = import_module("verify-tdcii-v193-step0607-chain")
FIN = import_module("verify-tdcii-item05-formal")
LAWS = ("G", "P")
METHODS = ("direct", "delayed")


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_registered_sources(identity):
    scripts = Path("scripts/research/route-b")
    references = {
        "engine_sha256": Path("src/sgwb_diffusion/inference/fixed_delayed_acceptance.py"),
        "full_evaluator_source_sha256": scripts / "tdcii_item05_target.py",
        "proposal_code_sha256": scripts / "tdcii_item05_acc_sampler.py",
    }
    if identity["method"] == "delayed":
        references["surrogate_code_sha256"] = scripts / "tdcii_v193_step0607_proxy.py"
    require(all(digest(path) == identity[field] for field, path in references.items()),
            "Current sources do not match the recorded engine, proposal, target or surrogate")


def write(path, record):
    with path.open("x") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


def receipt(directory, stem, record):
    path = directory / f"{stem}.npz"
    require(record == load(directory / f"{stem}.json"),
            f"Checkpoint receipts disagree at {directory}/{stem}")
    require(digest(path) == record["sha256"], f"Checkpoint archive mismatch for {path}")
    return path


def compact(directory, record):
    """Keep every prefix's original metadata and represent its history by the terminal prefix."""
    index = record["checkpoint_index"]
    terminal = f"step-{record['saved_steps']:05d}"
    final = receipt(directory, terminal, index[terminal])
    entries = []
    previous = None
    for name, row in sorted(index.items()):
        require(row["prefix_sha256"] == previous, f"Checkpoint hash chain changed at {name}")
        previous = row["sha256"]
        if name != terminal:
            entries.append((name, receipt(directory, name, row)))
    checked = TRACK.verify_trace(final, [path for _, path in entries])
    arrays = {}
    for name, path in entries:
        for key, value in TRACK.read_trace(path).items():
            if key not in TRACK.HISTORY:
                arrays[f"{name}__{key}"] = value
    with (directory / "prefix-metadata.npz").open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    return checked


def prefixes_from_metadata(directory, info, terminal, trace):
    metadata = TRACK.read_trace(directory / "prefix-metadata.npz")
    index = info["checkpoint_index"]
    previous = None
    prefixes = []
    consumed = set()
    for step, record in sorted(index.items()):
        require(record == load(directory / f"{step}.json") and record["prefix_sha256"] == previous,
                f"Broken checkpoint receipt hash chain at {step}")
        previous = record["sha256"]
        if step == terminal:
            continue
        marker = f"{step}__"
        selected = [key for key in metadata if key.startswith(marker)]
        consumed.update(selected)
        frame = {key.removeprefix(marker): metadata[key] for key in selected}
        require(int(frame["next_step"]) == record["step"], f"Checkpoint {step} moved")
        frame.update((key, trace[key][:, :record["step"]]) for key in TRACK.HISTORY)
        prefixes.append(frame)
    require(consumed == set(metadata), "Unregistered intermediate checkpoint metadata")
    return prefixes


def audit_finite(root, frozen, protocol_hash):
    result = load(root / "finite-oracle.json")
    require(result["passed"] and result["protocol_sha256"] == protocol_hash,
            "Finite prerequisite not accepted")
    q = np.asarray(frozen["proposal"])
    density = np.asarray(frozen["target"])
    proxy = np.asarray(frozen["proxy"])
    diagonal = np.diag_indices(len(q))
    ratio = (q.T * proxy[None, :]) / (q * proxy[:, None])
    alpha1 = np.minimum(1, ratio)
    alpha2 = np.minimum(1, density[None, :] * proxy[:, None] /
                        (density[:, None] * proxy[None, :]))
    expected = q * alpha1 * alpha2
    expected[diagonal] = 0.
    expected[diagonal] = 1. - np.sum(expected, axis=1)
    flux = density[:, None] * expected
    error = float(np.max(np.abs(flux - flux.T)))
    rows = float(np.max(np.abs(expected.sum(axis=-1) - 1)))
    np.testing.assert_allclose(expected, result["transition_matrix"],
                               rtol=0, atol=frozen["probability_flow_max_abs"])
    bad = result["negative_controls"]
    require(error <= frozen["probability_flow_max_abs"] and rows <= frozen["row_sum_max_abs"]
            and bool(bad["support_hole_refusal"])
            and all(bad[key]["detailed_balance_max_abs"] > frozen["probability_flow_max_abs"]
                    for key in ("missing_hastings", "swapped_stage2_proxy_weights"))
            and result["sampler_engine"]["identity_proxy_stage_two_rejections"] == 0
            and result["sampler_engine"]["exact_checkpoint_replay"],
            "Finite control or an intentionally invalid test did not discriminate the kernel")
    return {"row_sum_max_abs": rows, "flow_max_abs": error}


def audit_continuous(root, protocol_hash):
    result = load(root / "continuous-oracles.json")
    traces = load(root / "independent-analytic-trace.json")
    compact_path = root / "continuous-oracles.npz"
    metadata_path = root / "continuous-trace-metadata.npz"
    require(result["passed"] and result["comparison_count"] == 42 and traces["passed"]
            and result["protocol_sha256"] == traces["protocol_sha256"] == protocol_hash
            and result["arrays_sha256"] == traces["compact_trace_sha256"] == digest(compact_path)
            and traces["trace_metadata_sha256"] == digest(metadata_path)
            and result["finite_oracle_sha256"] == digest(root / "finite-oracle.json"),
            "Analytic case count, metadata or custody changed")
    raw = TRACK.read_trace(compact_path)
    metadata = TRACK.read_trace(metadata_path)
    require(not raw.keys() & metadata.keys(), "Conflicting independent trace fields")
    all_fields = raw | metadata
    for name, stored in traces["checks"].items():
        marker = name + "__"
        frame = {key.removeprefix(marker): value for key, value in all_fields.items()
                 if key.startswith(marker) and key.removeprefix(marker) in TRACK.CHECKPOINT}
        require(TRACK.verify_trace(frame) == stored, f"Analytic transition replay changed for {name}")
    return {"endpoint_pairs": result["comparison_count"],
            "accepted_analytic_oracles": len(result["synthetic_exact_controls"]),
            "replayed_transitions": sum(row["all_transitions"] for row in traces["checks"].values())}


def audit_short(root, protocol, protocol_hash, cfg):
    configurations = protocol["physical"]
    limits = configurations["short"]
    bounds = np.asarray(cfg["prior_bounds"], dtype=float)
    result = {}
    for law in LAWS:
        for method in METHODS:
            path = root / "physical" / "short" / law / method
            row = load(path / "short-verification.json")
            require(row["passed"] and row["exact_checkpoint_recovery"] and row["replay"]["passed"]
                    and row["protocol_sha256"] == protocol_hash
                    and row["registration_sha256"] == digest(path / "registration.json"),
                    f"Short-chain evidence incomplete for {law}/{method}")
            index = row["checkpoint_index"]
            uninterrupted = TRACK.read_trace(receipt(path, "continuous", index["continuous"]))
            checkpoint = receipt(path, "step-00137", index["step-00137"])
            resumed = TRACK.read_trace(receipt(path, "resumed", index["resumed"]))
            for key in TRACK.CHECKPOINT - {"timing_json"}:
                TRACK.assert_equal(uninterrupted[key], resumed[key], key)
            binding = json.loads(resumed["identity_json"].item())
            check_registered_sources(binding["inputs"])
            keys = binding["seed_keys"]
            require(keys == configurations["streams"]["short"][law][method],
                    f"Short stream is not the registered one for {law}/{method}")
            summary = TRACK.verify_trace(resumed, [checkpoint])
            require(summary["steps"] == limits["steps"] and summary["prefixes"] == [limits["split"]],
                    "Short-chain length or prescribed interruption changed")
            chart = bounds[:, 0] + np.ptp(bounds, axis=1) * expit(resumed["eta"])
            theta = chart[:, limits["discard"]:]
            move = resumed["accepted"][:, limits["discard"]:]
            globally = resumed["branch"][:, limits["discard"]:] == 0
            global_rate = float(np.sum(move & globally) / np.sum(globally))
            local_rate = float(np.sum(move & ~globally) / np.sum(~globally))
            side = theta[..., 9, None] < np.asarray(limits["cuts"])
            jumps = np.sum(side[:, :-1] != side[:, 1:], axis=1)
            posterior = (globally & move).reshape(4, 2, -1)
            require(np.min(jumps) >= limits["min_crossings"]
                    and local_rate >= limits["local_acceptance_min"]
                    and global_rate >= limits["global_acceptance_min"]
                    and np.min(posterior.sum(axis=-1)) >= limits["per_chain_each_half_global_accepts_min"],
                    f"Short-chain acceptance and traversal discrepancy {law}/{method}")
            focus = row["stress"]
            regions = [focus["historical_focus"]["ast"]["-13.9"],
                       focus["acc_regions"]["low_acc_high_ast"],
                       focus["historical_focus"]["alpha2"]]
            require(all(min(region["entered"], region["exited"]) > 0 for region in regions),
                    f"Short-chain stress region lacked two-way traversal at {law}/{method}")
            result[f"{law}/{method}"] = {"first_stage_rate": row["calls"]["stage_one_rate_given_inside"],
                                        "second_stage_given_first": row["calls"]["stage_two_rate_given_stage_one"],
                                        "local_acceptance": local_rate, "global_acceptance": global_rate,
                                        "smallest_crossing_count": int(np.min(jumps)),
                                        "replayed_transitions": summary["all_transitions"],
                                        "restart_at": limits["split"]}
    return result


def audit_formal(root, protocol, protocol_hash, cfg, gate_records):
    settings = protocol["physical"]
    limits = settings["formal_gates"]
    prior = np.asarray(cfg["prior_bounds"], dtype=float)
    selected = {}
    summary = {}
    comparison = load(root / "physical/comparisons.json")
    require(comparison["protocol_sha256"] == protocol_hash and comparison["paired_endpoints_required"] == 76,
            "Missing fixed-target comparison receipt")
    for law in LAWS:
        candidate_theta = {}
        for method in METHODS:
            folder = root / "physical" / "formal" / law / method
            first = load(folder / "first-budget-verification.json")
            extended = folder / "extended-verification.json"
            did_extend = extended.exists()
            end = limits["limit_steps"] if did_extend else limits["first_steps"]
            record = load(extended) if did_extend else first
            require(record["saved_steps"] == end and record["protocol_sha256"] == protocol_hash
                    and record["replay"]["passed"]
                    and record["identity"]["analytic_receipts_sha256"] == gate_records
                    and record["registration_sha256"] == digest(folder / "registration.json"),
                    f"Unsupported, incomplete or changed formal fit {law}/{method}")
            terminal = f"step-{end:05d}"
            source = receipt(folder, terminal, record["checkpoint_index"][terminal])
            archive = TRACK.read_trace(source)
            prefixes = prefixes_from_metadata(folder, record, terminal, archive)
            independently = TRACK.verify_trace(archive, prefixes)
            steps = int(archive["next_step"])
            require(steps == end and independently["prefixes"] ==
                    list(range(settings["formal_checkpoint_interval"], end,
                               settings["formal_checkpoint_interval"])),
                    f"Missing formal checkpoints for {law}/{method}")
            identity = json.loads(archive["identity_json"].item())
            require(identity["sampler"] == method and identity["inputs"] == record["identity"]
                    and identity["seed_keys"] == settings["streams"]["formal"][law][method],
                    f"Sampler's immutable input identity changed for {law}/{method}")
            check_registered_sources(identity["inputs"])
            require(record["legacy_sampling"] == protocol["legacy_sampling"]
                    and record["identity"]["observation_sha256"] == cfg["observation_sha256"][law],
                    f"Legacy custody or frozen observation changed for {law}/{method}")
            if method == "delayed":
                known_proxy = load(root / "proxy-support.json")["checked"][law]["proxy_table_metadata"]
                require(record["identity"]["surrogate"] == known_proxy,
                        f"Proxy table differs from the support audit for {law}")
            theta = prior[:, 0] + np.ptp(prior, axis=1) * expit(archive["eta"])
            elapsed = float(record["timing_seconds"]["algorithm_total_including_setup_and_io"])
            require(np.isfinite(elapsed) and elapsed > 0, "Missing same-hardware wall time")
            times = json.loads(archive["timing_json"].item())
            wall_expected = times["wall_seconds"] + times["restart_read_seconds"]
            wall_expected += load(folder / "setup.json")["setup_seconds"]
            wall_expected += sum(row["write_seconds"] for row in record["checkpoint_index"].values())
            require(abs(wall_expected - elapsed) < 1e-8, "Sampling wall time ledger differs")
            diagnostics = FIN.formal_diagnostics({**archive, "theta": theta,
                                                  "wall_seconds": np.array(elapsed)}, cfg, cfg)
            if did_extend:
                at_first = next(row for row in prefixes if int(row["next_step"]) == limits["first_steps"])
                original = FIN.formal_diagnostics({**at_first, "theta": theta[:, :limits["first_steps"]],
                                                   "wall_seconds": np.array(elapsed)}, cfg, cfg)
                require(original["extend_eligible"] and first["extend_eligible"] and not first["passed"],
                        "The first budget did not admit the recorded extension")
            require(diagnostics["gates"] == record["formal"]["gates"],
                    f"Original formal diagnostics changed for {law}/{method}")
            for kind, metric in diagnostics["extrema"].items():
                np.testing.assert_allclose(metric["value"], record["formal"]["extrema"][kind]["value"],
                                           atol=1e-10, rtol=1e-9)
            retained = theta[:, limits["discard"]:]
            import arviz as az
            acc = retained[..., 0]
            f = float(az.ess(acc, method="quantile", prob=.05)
                      if law == "G" else az.mcse(acc, method="quantile", prob=.025))
            precise_acc = bool(np.isfinite(f) and (f >= limits["ess_tail_min"] if law == "G"
                                                  else 0 < f <= settings["acc_focus"]["p_mcse_cap"]))
            passed = diagnostics["passed"] and diagnostics["finite_parameter_mean_mcse"] and precise_acc
            require(passed == record["passed"] and precise_acc == record["acc_precision_passed"],
                    f"ACC-tail gate changed for {law}/{method}")
            tail_rate = diagnostics["extrema"]["tail"]["value"] / elapsed * 3600.
            guard_values = 0
            if method == "delayed":
                valid = archive["inside"]
                eta = archive["proposal_eta"][valid]
                log_prior = -(np.logaddexp(0., -eta) + np.logaddexp(0., eta)).sum(axis=-1)
                guard = log_prior + settings["proxy"]["fallback_log_likelihood"]
                guard_values = int(np.count_nonzero(archive["proposal_proxy"][valid] == guard))
                start = archive["starts"]
                start_prior = -(np.logaddexp(0., -start) + np.logaddexp(0., start)).sum(axis=-1)
                guard_values += int(np.count_nonzero(
                    archive["start_proxy"] == start_prior + settings["proxy"]["fallback_log_likelihood"]))
            require(np.isclose(tail_rate, record["worst_tail_ess_per_hour"], rtol=1e-9),
                    f"ESS/hour accounting changed for {law}/{method}")
            candidate_theta[method] = retained
            summary[f"{law}/{method}"] = {
                "passed": passed, "dimensionality": archive["eta"].shape[-1],
                "steps_per_chain": steps, "diagnostics_original": diagnostics["gates"],
                "formal_extrema": diagnostics["extrema"], "acc_focus_value": f,
                "acc_focus_metric": "lower_5pct_ESS" if law == "G" else "q025_MCSE",
                "cumulative_wall_seconds": elapsed, "worst_tail_ess_per_hour": tail_rate,
                "likelihood_calls": independently["counts"]["full_initial_calls"]
                                    + independently["counts"]["full_proposal_calls"],
                "proxy_calls": independently["counts"]["proxy_initial_calls"]
                               + independently["counts"]["proxy_proposal_calls"],
                "proxy_values_equal_to_finite_guard": guard_values,
                "timing_seconds_full": times["full_seconds"], "timing_seconds_proxy": times["proxy_seconds"],
                "timing_seconds_checkpoint_write": record["timing_seconds"]["checkpoint_write_total"],
                "stage_one_rate": record["calls"]["stage_one_rate_given_inside"],
                "stage_two_rate_given_first": record["calls"]["stage_two_rate_given_stage_one"],
                "trace": independently,
            }
        left, right = [load(root / "physical" / "formal" / law / method / "registration.json")
                       for method in METHODS]
        equal_keys = ("observation_sha256", "prior_bounds_sha256", "target_prior_configuration_sha256",
                      "seed", "full_evaluator_source_sha256", "proposal_sha256",
                      "absolute_normalization", "environment")
        require(all(left[key] == right[key] for key in equal_keys),
                "Methods did not use the same target, proposal and hardware")
        pair = compare(candidate_theta["direct"], candidate_theta["delayed"], settings["comparison"])
        stored = comparison["laws"][law]["compared_38_coordinates"]
        require(pair["count"] == settings["comparisons_per_law"]
                and stored["failed_metrics"] == pair["failed_metrics"],
                f"Fixed-target agreement gates changed for {law}")
        for name, endpoint in pair["metrics"].items():
            history = stored["metrics"][name]
            require(endpoint["gates"] == history["gates"], f"Endpoint precision changed for {name}")
            for method in ("first", "second"):
                for measure in ("estimate", "mcse"):
                    actual, archived = endpoint[method][measure], history[method][measure]
                    if actual is None or archived is None:
                        require(actual is archived, f"Undefined {name} estimate changed")
                    else:
                        require(np.isclose(actual, archived, atol=1e-12, rtol=1e-9),
                                f"Archived {name} value changed")
        a, b = (summary[f"{law}/{method}"] for method in METHODS)
        ratio = b["worst_tail_ess_per_hour"] / a["worst_tail_ess_per_hour"]
        delayed = a["passed"] and b["passed"] and pair["passed"] and ratio > 1
        require(bool(delayed) == comparison["laws"][law]["choose_delayed"],
                f"Wrong method selection for {law}")
        selected[law] = {"delayed_admitted": bool(delayed), "checked_endpoints": pair["count"],
                         "passed_endpoints": pair["count"] - len(pair["failed_metrics"]),
                         "failed_endpoints": pair["failed_metrics"], "tail_ess_hour_ratio": ratio}
    return summary, selected


def checksums(root):
    totals = (root / "SHA256SUMS").read_text().splitlines()
    expected = {path.relative_to(root).as_posix() for path in root.rglob("*")
                if path.is_file() and path.name != "SHA256SUMS"}
    actual = set()
    for row in totals:
        checksum, name = row.split("  ", 1)
        require(name in expected and name not in actual and digest(root / name) == checksum,
                f"Repeated, absent or corrupted release artifact {name}")
        actual.add(name)
    require(actual == expected, "Checksum manifest and archive contents differ")


def verify(protocol_path, root):
    protocol = load(protocol_path)
    protocol_hash = digest(protocol_path)
    require(all(digest(path) == ref for path, ref in protocol["pinned_sha256"].items())
            and load(Path(protocol["parent_decision"]))["eligible_for_06_0_7"],
            "06.0.6 handoff or a registered input changed")
    finite = audit_finite(root, protocol["finite"], protocol_hash)
    continuous = audit_continuous(root, protocol_hash)
    cfg = load(Path(protocol["physical"]["target_config"]))
    gate_names = ("finite-oracle.json", "continuous-oracles.json", "proxy-support.json")
    gates = {name: digest(root / name) for name in gate_names}
    support = load(root / gate_names[-1])
    require(support["passed"] and support["protocol_sha256"] == protocol_hash
            and all(support["checked"][law]["supported_finite"] == 54
                    and support["checked"][law]["guard_probes"] == 3
                    and support["checked"][law]["observation_sha256"] == cfg["observation_sha256"][law]
                    for law in LAWS),
            "Physical proxy support, guard or observation audit changed")

    stream_keys = [seed for phase in protocol["physical"]["streams"].values()
                   for law in phase.values() for method in law.values()
                   for keys in method.values() for seed in keys]
    require(len(stream_keys) == len(set(stream_keys)) == 96, "Physical streams are not mutually distinct")
    short = audit_short(root, protocol, protocol_hash, cfg)
    chains, decisions = audit_formal(root, protocol, protocol_hash, cfg, gates)
    delayed = all(row["delayed_admitted"] for row in decisions.values())
    # The plan requires direct MH as the fallback when DA fails timing or
    # equivalence. Admission still requires an independently usable direct path.
    direct = all(chains[f"{law}/direct"]["passed"] for law in LAWS)
    follow_on = "delayed_acceptance" if delayed else "direct_MH" if direct else None
    return {"stage": protocol["stage"], "protocol_sha256": protocol_hash,
            "fixed_target_kernel_independently_verified": True,
            "finite_control": finite, "continuous_controls": continuous,
            "proxy_support_passed": True, "physical_restarts": short,
            "physical_formal": chains, "physical_equivalence_and_efficiency": decisions,
            "sampler_selected": follow_on, "eligible_for_06_0_8": follow_on is not None,
            "scope": "Two-day equal-arm 60D B1 sampling. Advance only to A800 development timing, with independent physical and long-window production gates still required.",
            "item_06_0_8_started": False,
            "full_4740D_learned_model_accepted": False, "production_90_day_accepted": False,
            "held_out_physical_confirmation_opened": False, "legacy_sampling": protocol["legacy_sampling"]}


def main():
    # Initialize the Matplotlib styles namespace before ArviZ 0.21.
    from matplotlib.style import core  # noqa: F401

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--compact-prefixes", action="store_true")
    parser.add_argument("--short-only", action="store_true")
    parser.add_argument("--manifest", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.manifest:
        checksums(args.root)
    if args.compact_prefixes:
        for law in LAWS:
            for method in METHODS:
                path = args.root / "physical/formal" / law / method
                last = path / "extended-verification.json"
                record = load(last if last.exists() else path / "first-budget-verification.json")
                print(law, method, compact(path, record)["prefixes"])
        return
    if args.short_only:
        protocol = load(args.protocol)
        report = audit_short(args.root, protocol, digest(args.protocol),
                             load(Path(protocol["physical"]["target_config"])))
    else:
        report = verify(args.protocol, args.root)
    if args.manifest and not args.short_only:
        saved = load(args.root / "decision.json")
        for label in ("stage", "protocol_sha256", "fixed_target_kernel_independently_verified",
                      "sampler_selected", "eligible_for_06_0_8", "legacy_sampling"):
            require(saved[label] == report[label], f"Published decision changed at {label}")
    if args.out:
        write(args.out, report)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
