#!/usr/bin/env python3
"""Audit the frozen 02.9 release for v1.9.1 item 02.10."""

import argparse
from hashlib import file_digest, sha256
from itertools import combinations
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
from scipy.stats import beta

from tdcii_handoff_0210_statistics import arrays, read, replay, require

REPO = Path.cwd()
RESULTS = Path("results/research/route-b")
FORMAL = RESULTS / "v191-step029-formal"
CONFIG = Path("configs/research/route-b/tdcii-v191-step029-formal.json")
FORMAL_COMMIT = "907ceb098b5ec883b7304b56aba45e2b7229e371"
SCRIPTS = Path("scripts/research/route-b")


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def array_sha(array, dtype):
    return sha256(np.ascontiguousarray(array, dtype=dtype)).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args])


def ancestor(first, second):
    require(subprocess.run(["git", "merge-base", "--is-ancestor", first, second],
                           check=False).returncode == 0, f"Invalid Git ancestry: {first} -> {second}")


def match_files(paths):
    for path, expected in paths.items():
        require(sha(path) == expected, f"SHA-256 mismatch: {path}")
    return {str(path): checksum for path, checksum in sorted(paths.items())}


def parse_sums(root):
    pairs = [line.split("  ", 1) for line in (root / "SHA256SUMS").read_text().splitlines()]
    require(all(len(checksum) == 64 and Path(name).name == name for checksum, name in pairs),
            f"Invalid manifest path under {root}")
    require(len({name for _, name in pairs}) == len(pairs), f"Duplicate checksum entry: {root}")
    return {root / name: checksum for checksum, name in pairs}


def manifest(config, remote_head):
    reg = read(FORMAL / "registration.json")
    decision = read(FORMAL / "decision.json")
    published_replay = read(FORMAL / "independent-verification.json")
    b = Path(config["development_b"])
    lock_path = b / "formal-029-sample-lock.json"
    lock = read(lock_path)
    b_decision = read(b / "decision.json")
    require(lock == config["sample_lock"] == b_decision["formal_sample_size_lock"],
            "Sample-size lock differs across receipts")
    require(not lock["executed"] and b_decision["eligible_for_formal_02_9"], "Sample-size issuance")
    prereg = reg["protocol_commit"]
    require(reg["remote_registration_ancestor"] == prereg, "Origin recorded at preregistration")
    ancestor(config["base_revision"], prereg)
    ancestor(prereg, FORMAL_COMMIT)
    ancestor(FORMAL_COMMIT, remote_head)
    require(git("show", f"{prereg}:{CONFIG}") == CONFIG.read_bytes() and
            sha(CONFIG) == reg["protocol_sha256"] == decision["protocol_sha256"],
            "Remote preregistration and current configuration")
    require(sha(lock_path) == config["sample_lock_sha256"], "Issued sample lock digest")

    groups = [
        ({CONFIG: reg["protocol_sha256"], lock_path: config["sample_lock_sha256"]}),
        {Path(name): checksum for name, checksum in config["pinned_sha256"].items()},
        {Path(name): checksum for name, checksum in lock["pinned_inputs_sha256"].items()},
        {b / name: checksum for name, checksum in lock["prerequisite_file_sha256"].items()},
        {FORMAL / name: checksum for name, checksum in decision["evidence_sha256"].items()},
        {FORMAL / name: checksum for name, checksum in published_replay["verified_file_sha256"].items()},
        {SCRIPTS / name: checksum for name, checksum in decision["code_sha256"].items()},
        parse_sums(FORMAL),
    ]
    pins = {}
    for group in groups:
        for path, checksum in group.items():
            require(pins.get(path, checksum) == checksum, f"Conflicting input manifests: {path}")
        pins.update(group)
    require(set(parse_sums(FORMAL)) == set(FORMAL.iterdir()) - {FORMAL / "SHA256SUMS"},
            "Incomplete formal public archive manifest")
    tracked = [CONFIG, *parse_sums(FORMAL), FORMAL / "SHA256SUMS",
               *(SCRIPTS / name for name in decision["code_sha256"])]
    require(not git("diff", "--name-only", FORMAL_COMMIT, "--", *(str(p) for p in tracked)),
            "Formal release files differ from the published commit")
    return dict(preregistered_commit=prereg, archived_commit=FORMAL_COMMIT, reviewed_remote_commit=remote_head,
                formal_protocol_sha256=sha(CONFIG), sample_lock_sha256=sha(lock_path),
                verified_sha256=match_files(pins), count=len(pins))


def coordinates(config):
    prior = read(Path(config["previous_config"]))
    conf = read(Path("configs/research/route-b/tdcii-v19-step01.json"))
    item01 = RESULTS / "v19-step01"
    verification = read(item01 / "verification.json")
    provenance = verification["source_and_phase"]
    o = conf["observation"]
    p = arrays(FORMAL / "physical.npz", "source_ids", "scale", "coordinate_scale", "basis",
               "direction", "projection_directions")
    old = arrays(Path(config["previous_redo"]) / "physical.npz", "source_ids", "scale", "basis", "directions")
    domain = arrays(RESULTS / "v191-step027/panel.npz", "source_ids", "fixed_scale")
    for key in ("source_ids", "scale", "basis"):
        np.testing.assert_array_equal(p[key], old[key])
    np.testing.assert_array_equal(p["source_ids"], domain["source_ids"])
    np.testing.assert_array_equal(p["scale"], domain["fixed_scale"])
    np.testing.assert_array_equal(p["scale"], p["coordinate_scale"])
    np.testing.assert_array_equal(p["direction"], old["directions"][1:2])
    require(p["source_ids"].size == np.unique(p["source_ids"]).size == config["physical"]["source_count"],
            "Source ordering or uniqueness")
    physical_receipt = read(FORMAL / "physical-receipt.json")
    ordered = array_sha(p["source_ids"], "<i8")
    require(ordered == physical_receipt["ordered_source_sha256"] and
            array_sha(np.sort(p["source_ids"]), "<i8") == provenance["projected_support_ordered_ids_sha256"],
            "Source ID linkage to the official catalogue selection")
    require(conf["parameter_support"]["prior"]["bounds_code"] == prior["design"]["bounds"] and
            conf["parameter_support"]["prior"]["parameter_order"] == prior["design"]["parameter_order"],
            "Different ten-parameter inference prior")
    indices = (6 * (395 * np.arange(2)[:, None, None] + np.asarray(o["positions"])[None, :, None])
               + np.arange(6)[None, None, :]).ravel()
    require(indices.tolist() == verification["real_projection_indices"] and
            array_sha(indices, "<i8") == verification["index_sha256"],
            "4,740 to 60 projection identity")
    fixture = arrays(item01 / "observations.npz", "full", "canonical_projection", "frequencies_hz")
    require(sha(item01 / "observations.npz") == verification["observations_npz_sha256"],
            "Item 01 observation fixture changed")
    np.testing.assert_array_equal(fixture["full"][..., indices], fixture["canonical_projection"])
    freq = fixture["frequencies_hz"][o["positions"]]
    np.testing.assert_allclose(freq, np.asarray(o["projection_fft_bins"]) / (o["fft_samples"]*o["cadence_s"]),
                               rtol=0., atol=2e-18)
    require(provenance["phase_epoch_tcb_s"] == conf["source"]["phase_epoch_tcb_s"] == 0,
            "Phase epoch changed")
    source_config = Path("configs/research/route-b/tdcii-p6-oms-verification.json")
    response = read(source_config)
    triangle = Path("external/triangle-simulator")
    orbit = triangle / "OrbitData/TaijiEqualArmOrbit"
    pins = {triangle / name: d for name, d in response["triangle_sha256"].items()}
    pins.update({orbit / name: d for name, d in response["orbit_sha256"].items()})
    kernel = RESULTS / "p66-tdcii-lc57/kernel"
    kernel_record = read(kernel / "kernel.json")
    pins[kernel / "kernel.npz"] = kernel_record["archive_sha256"]
    pins[Path("results/research/route-a/p3-tdcii-correlated/finite-window-cache.npz")] = (
        kernel_record["finite_window_cache_sha256"])
    driver = git("-C", str(triangle), "rev-parse", "HEAD").decode().strip()
    expected = git("ls-tree", FORMAL_COMMIT, str(triangle)).decode().split()[2]
    require(driver == expected, "Triangle revision differs from the release")
    return dict(
        geometry=conf["geometry"], observation=o, projection_hz=freq.tolist(), projection_real_indices=indices.tolist(),
        projection_index_sha256=verification["index_sha256"], parameter_order=prior["design"]["parameter_order"],
        full_inference_prior=prior["design"]["bounds"], broad_quantile_box=config["physical"]["prior_fraction_interval"],
        source_count=len(p["source_ids"]), ordered_id_sha256=ordered,
        sorted_id_sha256=provenance["projected_support_ordered_ids_sha256"],
        catalogue_expected_sha256=provenance["official_catalogue_file_sha256"], phase_epoch_tcb_s=0,
        phase_law="Independent uniform phase for each P source per pair, consistent over days, channels and bins",
        shared_pair_draws=["ACC", "OMS", "SGWB"], triangle_commit=driver, physical_input_sha256=match_files(pins),
        whitening="Fixed development coordinate scale, conditional dense Cholesky whitening and orthonormal DCT-II basis",
        coordinate_scale_sha256=array_sha(p["scale"], "<f8"), basis_sha256=array_sha(p["basis"], "<f8"),
        acc_ast_direction=p["direction"].reshape(-1).tolist(),
        independent_projection_sha256=array_sha(p["projection_directions"], "<f8"),
    )


def isolation(config, source_replay):
    contract = read(Path("configs/research/route-b/tdcii-v191-step028-risk-calibration.json"))
    groups = {name: set(group.values()) for name, group in contract["streams"].items()}
    groups["item_03_and_later"] = set(config["sealed_streams"]["item_03_and_later"])
    require(config["streams"] == contract["streams"]["formal_02_9"] and
            groups["item_03_and_later"] == set(contract["phase_policy"]["reserved_item_03_and_later"]),
            "Changed random namespace")
    require(all(first.isdisjoint(second) for first, second in combinations(groups.values(), 2)),
            "Random namespace collision")
    decision = read(FORMAL / "decision.json")
    reg = read(FORMAL / "registration.json")
    p = read(FORMAL / "physical-receipt.json")
    m = read(FORMAL / "mixture-receipt.json")
    require(not any((decision["reserved_item_03_opened"], decision["formal_stress_stream_opened"],
                     source_replay["item_03_generated"], reg["reserved_item_03_opened"],
                     reg["formal_stress_stream_opened"], p["step03_generated"], p["reserved_streams_opened"],
                     m["reserves_opened"], m["reserved_item_03_opened"])),
            "Reserved data stage was opened")
    pause = config["phase_policy"]["sampling"]
    require(pause == decision["sampling"] == source_replay["sampling"] and all(pause.values()),
            "Sampling pause evidence differs")
    hashes = arrays(FORMAL / "physical.npz", "draw_hashes", "draw_hash_columns", "observation_hashes",
                    "observation_scaled_hashes", "foreground_hashes", "stationary_hashes")
    draws = hashes["draw_hashes"]
    n, r = config["sample_lock"]["physical_centers"], config["sample_lock"]["physical_pairs_per_center"]
    require(draws.shape == (n, r, 6), "Physical latent hash denominators")
    for key in ("observation_hashes", "observation_scaled_hashes", "foreground_hashes", "stationary_hashes"):
        expected = n*r if key == "stationary_hashes" else 2*n*r
        require(hashes[key].size == np.unique(hashes[key]).size == expected, f"Duplicate or missing hash: {key}")
    count = {}
    for name in ("development_a", "development_b", "previous_redo"):
        root = Path(config[name])
        panels = [root / "physical.npz"]
        if name == "development_a":
            panels.extend(root / f"special-{kind}.npz" for kind in ("target", "neighbors"))
        count[name] = 0
        for panel in panels:
            history = arrays(panel, "draw_hashes", "observation_hashes", "observation_scaled_hashes")
            old = history["draw_hashes"]
            old = old.T if old.ndim == 2 and old.shape[0] == 6 else old.reshape(-1, 6)
            count[name] += len(old)
            for i, label in enumerate(hashes["draw_hash_columns"]):
                new = draws[..., i]
                require(np.unique(new).size == n*r and not set(new.ravel()) & set(old[:, i]),
                        f"Draw overlap: {name}/{label}")
            for key in ("observation_hashes", "observation_scaled_hashes"):
                require(not set(hashes[key].ravel()) & set(history[key].ravel()), f"Observation overlap: {name}/{key}")
    require(all(entry["overlap"] == 0 for entry in p["duplicate_checks"].values()) and
            m["parent_observation_duplicates"] == m["development_b_duplicate_observations"] == 0,
            "Overlap with registered history")
    return dict(namespaces={name: sorted(numbers) for name, numbers in groups.items()},
                pairwise_intersections=0, replayed_formal_streams=sorted(
                    value for key, value in config["streams"].items() if key != "stress"),
                stress_seed_unused=config["streams"]["stress"], item_03_opened=False, pauses=pause,
                no_new_cohort_generated=True, physical_duplicate_checks=p["duplicate_checks"],
                compared_physical_pairs_by_parent=count, physical_history=p["parameter_history"],
                mixture_comparable_history=m["legacy_generator"], mixture_B_overlap=0)


def development_coverage(config):
    b = Path(config["development_b"])
    result = read(b / "calibration.json")
    trials = arrays(b / "calibration-trials.npz", "null_events", "joint_power", "global_trial_index")
    draws = result["finite_registered_trials"]
    require(trials["null_events"].shape == (draws, 4, 3) and
            trials["joint_power"].shape == (draws, 2), "Development B calibration denominator")
    np.testing.assert_array_equal(trials["global_trial_index"], np.arange(draws))
    n_null = trials["null_events"].sum(axis=0)
    n_pass = trials["joint_power"].sum(axis=0)
    alpha = .05 / (n_null.size + n_pass.size)
    upper = beta.ppf(1-alpha, n_null+1, draws-n_null)
    lower = beta.ppf(alpha, n_pass, draws-n_pass+1)
    np.testing.assert_array_equal(n_null, result["null_counts"])
    np.testing.assert_array_equal(n_pass, result["joint_counts"])
    np.testing.assert_allclose(upper, result["null_upper"], atol=1e-12, rtol=0.)
    np.testing.assert_allclose(lower, result["joint_lower"], atol=1e-12, rtol=0.)
    require(np.isfinite(upper).all() and np.isfinite(lower).all() and
            (upper <= .05).all() and (lower >= .8).all(), "Issued sample size failed calibration")
    return dict(trials=draws, per_trial_resamples=result["bootstrap_repeats"], null_upper=upper.tolist(),
                joint_power_lower=lower.tolist(), max_error_pass_upper=float(upper.max()))


def pressure_holdouts(config):
    root = Path(config["previous_redo"])
    decision = read(root / "decision.json")
    training = read(root / "training.json")
    paths = ("physical.npz", "predictions.npz", "training.json", "training-replay.json", "summary.json")
    pins = {root / name: decision["archives_sha256"][name] for name in paths}
    seeds = config["physical"]["seed_order"]
    for seed in seeds:
        key = f"weights/physical-B-{seed}.npz"
        weight = str(root / key)
        checksum = config["sample_lock"]["pinned_inputs_sha256"][weight]
        require(checksum == decision["archives_sha256"][key] == training["physical"]["B"][str(seed)]["weights_sha256"],
                "Development pressure estimates use another physical model")
        pins[root / key] = checksum
    match_files(pins)

    p = arrays(root / "physical.npz", "partition", "pair_counts", "valid", "layer", "teacher", "theta")
    m = arrays(root / "predictions.npz", "model_names", "loglike", "score", "seeds")
    np.testing.assert_array_equal(m["seeds"], seeds)
    labels = read(root / "summary.json")["layer_order"]
    d, b = (int(np.flatnonzero(m["model_names"] == name)[0]) for name in ("D", "B"))
    rows = np.flatnonzero(p["partition"] == 2)
    require(len(rows) == 48 and (p["pair_counts"][rows] == 16).all() and p["valid"][rows].all(),
            "Pressure development holdout denominator")
    truth = p["teacher"][rows, 1::2, 1]
    score = m["score"][:, :, :, 1::2, 1]
    risk = ((score[b][:, rows]-truth)**2 - (score[d][:, rows]-truth)**2).mean(axis=-1).T
    excess_nll = (m["loglike"][d][:, rows]-m["loglike"][b][:, rows])/60
    values = np.stack((risk, excess_nll[:, :, 1::2].mean(-1).T, excess_nll[:, :, ::2].mean(-1).T), axis=-1)
    thresholds = config["diagnostics"]["profile_thresholds"]
    points = p["theta"][rows]
    low = points[:, 0] <= thresholds["low_acc"]
    ast = (points[:, 6] >= thresholds["high_ast_log_amplitude"]) & (points[:, 7] <= thresholds["shallow_ast_slope"])

    def summarize(mask):
        v = values[mask]
        require(len(v) and np.isfinite(v).all(), "Empty or nonfinite development diagnostic")
        return dict(center_indices=rows[mask].tolist(), centers=len(v), pairs_per_center=16,
                    mid_by_seed=v.mean(axis=0).tolist(), max_by_seed=v.max(axis=0).tolist())

    names = ("low_acc", "high_ast_low_slope", "acc_ast_overlap", "P4_stall_neighborhood")
    layers = {name: summarize(p["layer"][rows] == labels.index(name)) for name in names}
    comparison = read(root / "summary.json")["methods"]["B"]
    for name, record in layers.items():
        expected = [comparison[str(seed)]["holdout_risk_by_layer"][labels.index(name)] for seed in seeds]
        np.testing.assert_allclose(record["mid_by_seed"], expected, atol=1e-12, rtol=0.)
    return dict(development_holdout_centers=len(rows), seeds=seeds, input_sha256=match_files(pins),
                scope="Frozen B on 02.8 development holdouts evaluated after fitting. Descriptive evidence.",
                declared_layers=layers,
                matching_thresholds=dict(low_acc_only=summarize(low & ~ast),
                                         high_shallow_ast_only=summarize(ast & ~low),
                                         overlap=summarize(low & ast)))


def checkpoints(path, config, source_replay):
    count = config["sample_lock"]["physical_centers"]
    pairs = config["sample_lock"]["physical_pairs_per_center"]
    rows = read(FORMAL / "physical-chunk-receipt.json")["chunks"]
    require([row["index"] for row in rows] == list(range(count)) and
            len({row["sha256"] for row in rows}) == count, "Incomplete physical checkpoint manifest")
    require(all(row["seed"] == config["streams"]["broad_pairs"] and row["pairs"] == pairs for row in rows),
            "Checkpoint pairing mismatch")
    if path is not None:
        require(path.is_dir(), "Checkpoint input path unavailable")
        for row in rows:
            file = path / f"broad-{row['index']:03d}.npz"
            require(sha(file) == row["sha256"] and read(file.with_suffix(".json")) == row,
                    f"Checkpoint differs at center {row['index']}")
    return dict(registered_rows=count, current_local_chunk_files_verified=count if path else 0,
                originally_verified_chunk_files=source_replay["physical"]["verified_physical_checkpoints"],
                tracked_manifest_sha256=sha(FORMAL / "physical-chunk-receipt.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal-replay", required=True, type=Path)
    parser.add_argument("--remote-main", required=True, help="Observed GitHub refs/heads/main commit")
    parser.add_argument("--local-checkpoints", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    begin = perf_counter()
    config = read(CONFIG)
    contract = manifest(config, args.remote_main)
    formal_replay = read(args.formal_replay)
    published = read(FORMAL / "independent-verification.json")
    require(formal_replay["passed"] and formal_replay["independent_admission"] and
            published["passed"] and published["independent_admission"] and
            formal_replay["verified_file_sha256"] == published["verified_file_sha256"] and
            formal_replay["verifier_sha256"] == published["verifier_sha256"] == sha(
                SCRIPTS / "verify-tdcii-formal-029.py"), "Fresh formal verifier receipt")
    verified = replay(REPO, FORMAL, config)
    require(all(verified["gates"].values()) and verified["gates"] == read(FORMAL/"decision.json")["statistical_gates"],
            "Archived and independent gates disagree")
    shape = config["sample_lock"]
    pairs = shape["physical_centers"]*shape["physical_pairs_per_center"]
    denom = dict(centers=shape["physical_centers"], pairs_per_center=shape["physical_pairs_per_center"],
                 G_and_P_each=pairs, total_observations=2*pairs,
                 mixture_centers=shape["mixture_centers"], mixture_repeats=shape["mixture_repeats"],
                 mixture_observations=shape["mixture_centers"]*shape["mixture_repeats"])
    limits = config["cost"]
    decision = read(FORMAL / "decision.json")
    require(pairs <= limits["physical_pairs_max"] and decision["resource_gate"] and
            decision["aggregate_wall_seconds"] <= limits["development_wall_seconds"] and
            decision["peak_rss_gib"] <= limits["peak_rss_gib"], "Frozen formal resource budget")
    profiles = verified["diagnostics"]["broad_pressure_profiles"]
    missing = [name for name in ("low_acc_only", "high_shallow_ast_only", "overlap")
               if profiles[name]["centers"] == 0]
    require(len(missing) == 3 and decision["formal_stress_stream_opened"] is False,
            "Pressure evidence scope differs from the reviewed cohort")
    stages = dict(audit_completed=True, published_029_admission_preserved=True, all_formal_029_gates_passed=True,
                  independent_physical_pressure_receipt=False, step_02_10_handoff_passed=False,
                  eligible_for_item_03_execution=False, item_03_opened=False, new_observations=0,
                  formal_pressure_layers_absent=missing, formal_pressure_layer_gate_defined=False,
                  reason=("Under the strict reading of Section 50, a risk receipt on independent physical stress "
                          "strata is required for release. The signed 02.9 broad design has zero such centers. "
                          "Same-model development holdouts provide descriptive pressure checks."),
                  sampling=config["phase_policy"]["sampling"])
    output = dict(
        stage="v1.9.1 02.10", decision=stages, registered_denominators=denom, frozen_manifest=contract,
        coordinate_and_source_fingerprint=coordinates(config), random_stream_isolation=isolation(config,formal_replay),
        development_B_calibration=development_coverage(config), formal_029_independent_statistics=verified,
        prior_development_pressure=pressure_holdouts(config), formal_checkpoints=checkpoints(
            args.local_checkpoints, config, published),
        formal_replay_sha256=sha(args.formal_replay),
        budget=dict(formal_limits=limits, formal_elapsed_seconds=decision["aggregate_wall_seconds"],
                    formal_peak_rss_gib=decision["peak_rss_gib"], physical_replay_elapsed_seconds=formal_replay["elapsed_seconds"]),
        handoff_script_sha256=sha(Path(__file__)), statistics_script_sha256=sha(
            Path(__file__).with_name("tdcii_handoff_0210_statistics.py")),
        handoff_reduction_seconds=perf_counter()-begin)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(output, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    tmp.replace(args.out)
    print("02.10 audit complete. Formal 02.9 gates reproduced. Item 03 remains sealed pending pressure evidence.")


if __name__ == "__main__":
    main()
