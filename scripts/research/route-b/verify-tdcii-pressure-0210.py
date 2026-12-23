#!/usr/bin/env python3
"""Independently verify the v1.9.1 02.10 supplement on the registered pressure strata."""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import runpy
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

SCRIPTS = Path("scripts/research/route-b")
CONFIG = Path("configs/research/route-b/tdcii-v191-step0210-pressure.json")
FORMAL_029_CONFIG = CONFIG.with_name("tdcii-v191-step029-formal.json")
CALIBRATION_CONFIG = CONFIG.with_name("tdcii-v191-step028-risk-calibration.json")
RESULTS = Path("results/research/route-b")
DIM = 60
RISK_LABELS = ("P_ACC_AST", "P_NLL_per_dim", "G_NLL_per_dim")
PAIR_LABELS = ("G", "P")
DRAW_LABELS = ("ACC_standard", "OMS_standard", "SGWB_standard", "phase", "G_source", "stationary_scaled")
DRAW_TAGS = ("acc", "oms", "sgwb", "P_phase", "G_coeff")
SEEDS = (2612692931, 2612692932)
STRATA = ("low_acc_only", "high_shallow_ast_only", "acc_ast_overlap")
PHASE = "step_02_10_pressure"
ORIGIN = "refs/remotes/origin/main"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def array(path, *keys):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in (keys or data.files)}


def require(test, message):
    if not np.all(test):
        raise ValueError(message)


def close(actual, expected, description, tolerance):
    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=0, err_msg=description)
    return float(np.max(np.abs(np.asarray(actual) - expected)))


def git(*args):
    return subprocess.check_output(["git", *args])


def ancestor(previous, current):
    require(subprocess.run(["git", "merge-base", "--is-ancestor", previous, current], check=False,
                           stdout=subprocess.DEVNULL).returncode == 0,
            f"Invalid protocol ancestry: {previous} -> {current}")


def float_hash(row):
    return hashlib.sha256(np.ascontiguousarray(row, dtype="<f8")).hexdigest()


def registration(root, path):
    cfg = read(path)
    prior_screen = read(FORMAL_029_CONFIG)
    frozen = read(CALIBRATION_CONFIG)
    commit = git("log", "-1", "--format=%H", "--", str(path)).decode().strip()
    require(commit and git("show", f"{commit}:{path}") == path.read_bytes(), "Protocol must be committed")
    record = read(root / "registration.json")
    notice = record["remote_registration_ancestor"]
    ancestor(commit, notice)
    ancestor(notice, ORIGIN)
    if "base_revision" in cfg:
        ancestor(cfg["base_revision"], commit)
    digest = sha(path)
    stage = cfg["phase_policy"]["stage"]
    require(record["protocol_commit"] == commit and record["protocol_sha256"] == digest
            and record["active_stream"] == PHASE and record["stage"] == stage and record["new_pressure_only"]
            and cfg["phase_policy"]["allow_generation"] == [PHASE]
            and not cfg["phase_policy"]["item_03_opened"], "Registration identity")
    pauses = {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True}
    require(cfg["phase_policy"]["sampling"] == record["sampling"] == pauses == prior_screen["phase_policy"]["sampling"],
            "Sampling pauses changed")
    original_phase_receipts = ("formal_02_9_stream_opened", "formal_stress_stream_opened", "reserved_item_03_opened", "item_03_opened")
    require(not any(record.get(field, False) for field in original_phase_receipts),
            "Reserved or historical generation flags changed")
    require(tuple(cfg["physical"]["seed_order"]) == SEEDS and cfg["physical"] == prior_screen["physical"],
            "Formal physical coordinates or numerical tolerance changed")
    keys = ("center_seed", "pair_seed", "inference_seed")
    if stage == "development":
        type_streams = [row[key] for row in cfg["strata"] for key in keys[:2]]
        type_streams.append(cfg["design_power"]["stream"])
    else:
        type_streams = [row[key] for row in cfg["strata"] for key in keys]
    require(len(type_streams) == len(set(type_streams)) == (7 if stage == "development" else 9),
            "Pressure RNG namespaces are not unique")
    prior_keys = {value for streams in frozen["streams"].values() for value in streams.values()}
    reserved = set(frozen["phase_policy"]["reserved_item_03_and_later"])
    require(not (set(type_streams) & (prior_keys | reserved)),
            "Pressure streams overlap Development A/B, 02.9 or reserved item 03.")
    if cfg["phase_policy"]["stage"] == "formal":
        old_path = CONFIG.with_name("tdcii-v191-step0210-pressure-development.json")
        dev = read(old_path)
        dev_keys = {row[key] for row in dev["strata"] for key in keys[:2]}
        dev_keys.add(dev["design_power"]["stream"])
        require(not set(type_streams) & dev_keys, "Formal and pressure development streams overlap")
        require([{key: entry[key] for key in ("name", *keys)} for entry in cfg["strata"]]
                == dev["formal_namespace_book"], "Formal streams differ from pre-pilot reservation")
        for spec, previous in zip(cfg["strata"], dev["strata"], strict=True):
            require(spec["physical_bounds"] == previous["physical_bounds"], "Formal stress population changed")
        dev_root = Path(cfg["pressure_development"])
        lock_path = dev_root / "sample-size-lock.json"
        lock = read(lock_path)
        require(lock == cfg["pressure_sample_lock"] and lock["passed"]
                and not lock["item_03_opened"] and not lock["prepared_formal_cohort"]
                and lock["pressure_development_protocol_sha256"] == sha(old_path)
                and lock["development_panel_sha256"] == sha(dev_root / "physical.npz")
                and lock["planning_sha256"] == sha(dev_root / "planning.json")
                and lock["planning_events_sha256"] == sha(dev_root / "planning-events.npz")
                and lock["pairs_per_center"] == cfg["design"]["repeats"]
                and all(row["centers"] == lock["selected_centers_per_stratum"] for row in cfg["strata"]),
                "Missing or changed independently issued pressure sample size")
    else:
        future = [row[key] for row in cfg["formal_namespace_book"] for key in keys]
        require(len(set(future)) == 9 and not set(future) & (set(type_streams) | prior_keys | reserved),
                "Development or historical roots overlap reserved formal pressure roots")
    for name, expected in cfg["pinned_sha256"].items():
        require(sha(Path(name)) == expected, f"Changed registered dependency: {name}")
    old = read(Path(cfg["previous_config"]))
    for name, expected in prior_screen["sample_lock"]["pinned_inputs_sha256"].items():
        require(sha(Path(name)) == expected, f"Changed frozen weights or numerical scales: {name}")
    names = tuple(item["name"] for item in cfg["strata"])
    require(names == STRATA, f"Unexpected pressure strata: {names}")
    return cfg, digest, commit, old


def audit_observations(data, cfg, prior):
    start = perf_counter()
    counts = [row["centers"] for row in cfg["strata"]]
    n, r = sum(counts), cfg["design"]["repeats"]
    shape = {
        "theta": (n, 10), "obs": (n, r, 2, DIM), "stationary": (n, r, DIM),
        "stratum_index": (n,), "center_index": (n,), "draw_hashes": (n, r, 6),
        "observation_hashes": (n, 2*r), "observation_scaled_hashes": (n, 2*r),
        "foreground_hashes": (n, 2*r), "stationary_hashes": (n, r),
        "teacher": (n, r, 2), "base_score": (n, r, 2), "base_loglike": (n, r, 2),
        "candidate_score": (n, r, 2, 2), "candidate_loglike": (n, r, 2, 2),
        "physical": (n, r, 2, 3), "fourth": (n, 2, 4), "covariance": (n, DIM, DIM),
        "foreground_covariance": (n, DIM, DIM), "covariance_tangent": (n, DIM, DIM),
    }
    for key, expected in shape.items():
        require(data[key].shape == expected, f"Missing or excess data in {key}")
    for key, values in data.items():
        if values.dtype.kind in "fc":
            require(np.isfinite(values).all(), f"Nonfinite physical evidence: {key}")
    np.testing.assert_array_equal(data["stratum_index"], np.repeat(np.arange(3), counts))
    np.testing.assert_array_equal(data["center_index"], np.concatenate([np.arange(k) for k in counts]))
    np.testing.assert_array_equal(data["stratum_names"], STRATA)
    np.testing.assert_array_equal(data["pair_labels"], PAIR_LABELS)
    np.testing.assert_array_equal(data["seeds"], SEEDS)
    np.testing.assert_array_equal(data["risk_labels"], RISK_LABELS)
    np.testing.assert_array_equal(data["draw_hash_columns"], DRAW_LABELS)

    parent = array(Path(cfg["previous_redo"]) / "physical.npz", "basis", "raw_basis", "scale", "directions", "source_ids")
    formal_panel = Path(cfg["formal_reference"]) / "physical.npz"
    fallback = array(formal_panel, "projection_directions", "source_ids", "direction")
    for name in ("scale", "basis", "source_ids"):
        np.testing.assert_array_equal(data[name], parent[name])
    for name in ("projection_directions", "source_ids", "direction"):
        np.testing.assert_array_equal(data[name], fallback[name])
    require(len(data["source_ids"]) == len(np.unique(data["source_ids"])) == cfg["physical"]["source_count"],
            "Physical source identity/count")
    np.testing.assert_array_equal(data["scale"], data["coordinate_scale"])

    prior_bounds = np.asarray(prior["design"]["bounds"])
    widths = np.ptp(prior_bounds, axis=1)
    stratum_details = []
    offsets = np.r_[0, np.cumsum(counts)]
    for j, row in enumerate(cfg["strata"]):
        box = np.asarray(row["physical_bounds"])
        require(box.shape == (10, 2) and np.all(box[:, 0] < box[:, 1])
                and np.all(box[:, 0] >= prior_bounds[:, 0]) and np.all(box[:, 1] <= prior_bounds[:, 1]),
                f"Pressure strata alter prior: {row['name']}")
        for other in cfg["strata"][:j]:
            other_box = np.asarray(other["physical_bounds"])
            require(np.any(np.minimum(box[:, 1], other_box[:, 1]) <= np.maximum(box[:, 0], other_box[:, 0])),
                    "Pressure stratum interiors overlap")
        rng = np.random.Generator(np.random.PCG64(row["center_seed"]))
        centers = box[:, 0] + (box[:, 1] - box[:, 0]) * rng.random((counts[j], 10))
        np.testing.assert_array_equal(data["theta"][offsets[j]:offsets[j+1]], centers)
        threshold = cfg["pressure_layers"]["profile_thresholds"]
        low = centers[:, 0] <= threshold["low_acc"]
        shallow = ((centers[:, 6] >= threshold["high_ast_log_amplitude"])
                   & (centers[:, 7] <= threshold["shallow_ast_slope"]))
        require(np.all((low & ~shallow, ~low & shallow, low & shallow)[j]),
                f"Pressure predicate mismatch: {row['name']}")
        stratum_details.append(dict(name=row["name"], centers=counts[j], pairs_per_center=r,
                                    minima=centers.min(axis=0).tolist(), maxima=centers.max(axis=0).tolist()))
    checks = cfg["physical"]
    require(np.all(data["covariance_closure"] <= checks["covariance_tolerance"])
            and np.all(data["teacher_replay_error"] <= checks["numerical_replay_tolerance"])
            and np.all(data["minimum_conditional_eigenvalue"] > 0)
            and np.all(data["tensor_closure"] <= prior["numeric"]["normalized_moment_abs"]),
            "Physical covariance, teacher or fourth-order closure")
    dscore = data["base_score"][:, :, 1, None]
    score = data["candidate_score"][:, :, 1]
    teacher = data["teacher"][:, :, 1, None]
    nll = (data["base_loglike"][..., None] - data["candidate_loglike"])/DIM
    rms = ((score-teacher)**2 - (dscore-teacher)**2)
    risks = np.stack((rms, nll[:, :, 1], nll[:, :, 0]), axis=-1)
    risk_replay = close(risks, data["physical"], "Reconstructed paired physical endpoints", 2e-11)
    info = dict(strata=stratum_details, n_centers=n, pairs=n*r, observations=2*n*r,
                ordered_source_ids_sha256=hashlib.sha256(
                    np.ascontiguousarray(data["source_ids"], dtype="<i8")).hexdigest(),
                risk_replay_max_abs=risk_replay, max_covariance_closure=float(data["covariance_closure"].max()),
                max_teacher_closure=float(data["teacher_replay_error"].max()),
                min_P_conditional_eigenvalue=float(data["minimum_conditional_eigenvalue"].min()),
                audit_seconds=perf_counter()-start)
    return risks, parent, offsets, info


def compare_unique(keys, previous, label):
    samples = set(keys.ravel())
    require(len(samples) == keys.size and not (samples & previous), f"Repeated archived signature: {label}")
    return dict(samples=len(samples), historical=len(previous), repeated=0)


def audit_dedup(data, cfg, prior):
    histories = [
        Path(cfg["development_a"]) / name
        for name in ("physical.npz", "special-target.npz", "special-neighbors.npz")
    ]
    histories.extend((
        Path(cfg["development_b"]) / "physical.npz",
        Path(cfg["previous_redo"]) / "physical.npz",
        RESULTS / "v191-step028/physical.npz",
        RESULTS / "v191-step027/panel.npz",
        RESULTS / "v191-step024/pilot.npz",
        Path(cfg["formal_reference"]) / "physical.npz",
    ))
    if cfg["phase_policy"]["stage"] == "formal":
        histories.append(Path(cfg["pressure_development"]) / "physical.npz")
    observation_fields = ("observation_hashes", "observation_scaled_hashes", "stationary_hashes", "foreground_hashes")
    old_draws = [set() for _ in DRAW_LABELS]
    old_obs = {key: set() for key in observation_fields}
    old_theta = []
    old_timing = array(Path(cfg["previous_redo"]) / "screen-data.npz", "timing_hashes")["timing_hashes"]
    for c, syn in enumerate(old_draws):
        syn.update(old_timing[:, c])
    for path in histories:
        with np.load(path, allow_pickle=False) as p:
            old_theta.append(p["theta"])
            if "draw_hashes" in p:
                latent = p["draw_hashes"]
                if latent.ndim == 2 and latent.shape[0] == 6:
                    latent = latent.T
                for c in range(min(latent.shape[-1], 6)):
                    old_draws[c].update(latent[..., c].ravel())
            for key in observation_fields:
                if key in p:
                    old_obs[key].update(p[key].ravel())
            if "foreground_hashes" not in p and "observation_hashes" in p:
                obs = p["observation_hashes"]
                if obs.ndim == 2 and obs.shape[0] == 2:
                    old_obs["foreground_hashes"].update(obs[1])
    widths = np.ptp(prior["design"]["bounds"], axis=1)
    normalized = data["theta"]/widths
    nearest_prior = float(cKDTree(np.concatenate(old_theta)/widths).query(normalized, p=np.inf)[0].min())
    nearest_internal = float(cKDTree(normalized).query(normalized, k=2, p=np.inf)[0][:, 1].min())
    require(min(nearest_prior, nearest_internal) > cfg["physical"]["near_duplicate_prior_fraction"],
            "Pressure center reused from new/historical cohort")
    scaled = data["obs"]
    raw = scaled*data["scale"]
    stationary = data["stationary"]
    stationary_check = np.array([[float_hash(y) for y in row] for row in stationary])
    np.testing.assert_array_equal(stationary_check, data["draw_hashes"][..., 5])
    products = {
        "observation_scaled_hashes": scaled.reshape(scaled.shape[0], -1, DIM),
        "observation_hashes": raw.reshape(raw.shape[0], -1, DIM),
        "stationary_hashes": stationary * data["scale"],
    }
    for key, product in products.items():
        reconstructed = np.array([[float_hash(y) for y in block] for block in product])
        np.testing.assert_array_equal(reconstructed, data[key])
    hashes = data["draw_hashes"]
    draw_audit = {label: compare_unique(hashes[..., c], previous, label)
                  for c, (label, previous) in enumerate(zip(DRAW_LABELS, old_draws, strict=True))}
    draw_audit["cross_component_normals"] = compare_unique(hashes[..., :3], set.union(*old_draws[:3]),
                                                           "Gaussian cross-component")
    observation_audit = {key: compare_unique(data[key], old, key) for key, old in old_obs.items()}
    return dict(minimum_previous_scaled_Linf=nearest_prior, minimum_internal_scaled_Linf=nearest_internal,
                latent_hashes=draw_audit, observation_hashes=observation_audit,
                historical_panel_count=len(histories))


def audit_latent_draws(data, offsets, cfg):
    hashes = data["draw_hashes"]
    tags = cfg["physical"]["source_and_component_tags"]
    r = cfg["design"]["repeats"]
    nsource = len(data["source_ids"])
    checked = [0] * 5
    for first, last, stratum in zip(offsets[:-1], offsets[1:], cfg["strata"], strict=True):
        for i in range(first, last):
            center = i - first
            stream = stratum["pair_seed"]
            for rep in range(r):
                for k, tag in enumerate(DRAW_TAGS):
                    if k >= 3 and rep not in (0, r-1):
                        continue
                    rng = np.random.Generator(np.random.PCG64([stream, center, rep, tags[tag]]))
                    if k < 3:
                        value = rng.standard_normal(DIM)
                    elif k == 3:
                        value = rng.uniform(0, 2*np.pi, nsource)
                    else:
                        value = rng.standard_normal((nsource, 2))/np.sqrt(2)
                    require(float_hash(value) == hashes[i, rep, k],
                            f"Draw hash mismatch: {stratum['name']} center {center}, pair {rep}, {tag}")
                    checked[k] += 1
    return dict(hash_counts=dict(zip(DRAW_TAGS, checked, strict=True)),
                stage="Read-only replay of original pressure streams")


def audit_model(data, parent, prior, cfg, offsets):
    verifier_development = runpy.run_path(str(SCRIPTS / "verify-tdcii-risk-development.py"))
    basic = verifier_development["model_replay"](data, parent, prior, cfg)
    formal = runpy.run_path(str(SCRIPTS / "verify-tdcii-formal-029.py"))
    count = cfg["physical"]["fd_audit_centers"]
    expected = np.concatenate([np.linspace(a, b-1, count, dtype=int)
                               for a, b in zip(offsets[:-1], offsets[1:], strict=True)])
    np.testing.assert_array_equal(data["fd_center_index"], expected)
    np.testing.assert_array_equal(data["fd_steps"], prior["numeric"]["fd_steps"])
    observed = data["fd_score"]
    checks = cfg["physical"]
    analytic = np.concatenate((data["base_score"][expected, ..., None], data["candidate_score"][expected]), axis=-1)
    require(observed.shape == (len(expected), len(data["fd_steps"]), cfg["design"]["repeats"], 2, 3),
            "Fixed-observation finite-difference denominators")
    replay_fd = formal["replay_fixed_y"](data, parent, prior, expected)
    error = np.abs(observed - analytic[:, None])
    per_step = error.max(axis=(0, 2, 3, 4))
    by_stratum = error.reshape(3, count, *error.shape[1:]).max(axis=(1, 3, 4, 5))
    require(np.all(per_step <= checks["numerical_score_tolerance"]), "Fixed-observation score tolerance")
    close(per_step, data["fd_max_abs_by_step"], "Fixed score replay maxima", 2e-12)
    close(by_stratum, data["fd_max_abs_by_step_and_stratum"], "Fixed score maxima per stratum", 2e-12)
    replay_gap = close(replay_fd, observed, "Independent centered likelihood derivative", 5e-6)
    return dict(all_center_model_errors=basic, fixed_y_max_abs_by_step=per_step.tolist(),
                fixed_y_max_abs_by_step_and_stratum=by_stratum.tolist(), fixed_y_center_indices=expected.tolist(),
                replay_fixed_y_max_abs=replay_gap)


def audit_observation_sentinels(data, parent, prior, cfg, offsets):
    from tdcii_budget_data import library
    from tdcii_domain_pairs import paired_observations

    fixed = array(RESULTS / "v191-step027/panel.npz", "anchor_selection", "source_ids")
    batches, gram, ids, kernel, basis, instruments, _, _, closure = library(
        {"observation": prior["observations"]}, parent["scale"], fixed["anchor_selection"])
    np.testing.assert_array_equal(ids, data["source_ids"])
    np.testing.assert_array_equal(ids, fixed["source_ids"])
    np.testing.assert_array_equal(basis, data["basis"])
    max_y, max_noise, max_foreground = 0., 0., 0.
    stationary_roundoff = []
    maximum_fgcov_rebuild_error = 0.
    checked = []
    r = cfg["design"]["repeats"]
    opts = cfg["physical"]
    for a, b, stratum in zip(offsets[:-1], offsets[1:], cfg["strata"], strict=True):
        pair_config = dict(
            design=dict(replicates=r, streams={"phase_and_noise": [stratum["pair_seed"]]},
                        component_tags=opts["source_and_component_tags"]),
            evaluation={"thresholds": {"mean_cov_abs": opts["covariance_tolerance"]}})
        for i in sorted({int(a), int(a + (b-a)//2), int(b-1)}):
            theta, direction = data["theta"][i], data["direction"]
            cov, amp, dc, dl = kernel.evaluate(theta, direction)
            close(cov, data["covariance"][i], "Rebuilt sentinel covariance", opts["covariance_tolerance"])
            rebuilt = paired_observations(batches, gram, ids, cov, amp, dc, dl,
                                          *instruments, theta, direction, pair_config, i-a, 0)
            y = data["obs"][i]
            stationary = data["stationary"][i]
            preserve = opts["numerical_replay_tolerance"]
            fixed_fg = data["foreground_covariance"][i]
            fresh_fg = np.einsum("b,bij->ij", amp**2, gram)
            maximum_fgcov_rebuild_error = max(maximum_fgcov_rebuild_error, close(
                fresh_fg, fixed_fg, "Sentinel rebuilt foreground covariance", opts["covariance_tolerance"]))

            # The pressure laws include weak SGWB and low ACC. A new BLAS
            # reduction of the source covariance can shift the SGWB root
            # because that component is formed by subtraction. Verify raw
            # foreground from independently rebuilt responses, then replay
            # shared noise conditional on the checked, archived covariance.
            total = data["covariance"][i]
            no_foreground = total-fixed_fg
            no_foreground = (no_foreground+no_foreground.T)/2
            acc, oms = (theta[j]**2 * inst for j, inst in enumerate(instruments))
            sgwb = no_foreground-acc-oms
            fixed_roots = []
            for comp in (acc, oms, sgwb):
                sym = (comp+comp.T)/2
                try:
                    row = np.linalg.cholesky(sym)
                except np.linalg.LinAlgError:
                    vals, vectors = np.linalg.eigh(sym)
                    roundoff = 128*np.finfo(float).eps*max(np.max(abs(no_foreground)), np.max(abs(vals)))
                    require(vals[0] >= -roundoff, "Sentinel stationary covariance is not positive semidefinite")
                    row = vectors*np.sqrt(np.maximum(vals, 0.))
                fixed_roots.append(row)
            fixed_noise = np.einsum("cij,rcj->rci", np.stack(fixed_roots), rebuilt["noise_base"]).sum(axis=1)
            stationary_roundoff.append(dict(
                center=i, unanchored_y_abs=float(np.max(abs(rebuilt["y"].reshape(r, 2, DIM)-y))),
                unanchored_stationary_abs=float(np.max(abs(rebuilt["components"].sum(axis=1)-stationary))),
                sgwb_covariance_condition=float(np.linalg.cond(sgwb))))
            max_noise = max(max_noise, close(fixed_noise, stationary, "Sentinel shared stationary component", preserve))
            max_foreground = max(max_foreground, close(rebuilt["foreground"], y-stationary[:, None],
                                                       "Sentinel foreground components", preserve))
            recombined = fixed_noise[:, None] + rebuilt["foreground"]
            max_y = max(max_y, close(recombined, y, "Sentinel G/P observation replay", preserve))
            np.testing.assert_array_equal(rebuilt["hashes"][:, :5], data["draw_hashes"][i, :, :5])
            checked.append(i)
    return dict(checked_indices=checked, realized_latent_hashes=5*r*len(checked),
                max_y_abs=max_y, max_stationary_abs=max_noise, max_foreground_abs=max_foreground,
                max_foreground_covariance_rebuild_abs=maximum_fgcov_rebuild_error,
                unanchored_root_sensitivity=stationary_roundoff, replay_tolerance=preserve,
                source_closure=[float(num) for num in closure])


def audit_physical_receipt(root, cfg, commit, digest, data, details, model):
    path = root / "physical-receipt.json"
    p = read(path)
    require(p["stage"] == cfg["phase_policy"]["stage"] and p["protocol_commit"] == commit
            and p["protocol_sha256"] == digest and p["pressure_generated"]
            and p["sampling"] == cfg["phase_policy"]["sampling"]
            and not any(p[k] for k in ("item_03_opened", "reserved_streams_opened",
                                       "formal_029_stress_stream_opened")), "Physical receipt phase identity")
    live_path = SCRIPTS / "tdcii_pressure_0210_physical.py"
    handoff = Path(cfg["prior_handoff"]) / "handoff.json"
    formal = Path(cfg["formal_reference"]) / "physical.npz"
    require(p["code_sha256"] == sha(live_path) and p["decision_parent_sha256"] == sha(handoff)
            and p["physical_engine_sha256"] == sha(SCRIPTS / "tdcii_risk_physical.py")
            and p["formal_panel_sha256"] == sha(formal), "Physical source and generator ancestry")
    require(set(p["artifacts_sha256"]) == {"physical.npz", "physical-chunk-receipt.json"},
            "Physical artifact manifest incomplete")
    for key, expected in p["artifacts_sha256"].items():
        require(sha(root / key) == expected, f"Physical artifact changed: {key}")
    require(p["panel_sha256"] == p["artifacts_sha256"]["physical.npz"] and
            p["ordered_source_sha256"] == details["ordered_source_ids_sha256"] and
            p["source_count"] == len(data["source_ids"]), "Source order link in archive receipt")
    r = cfg["design"]["repeats"]
    counts = [row["centers"] for row in cfg["strata"]]
    require(p["stratum_names"] == list(STRATA) and p["center_counts"] == counts
            and p["pairs_per_center"] == [r] * 3, "Archived pressure denominators differ")
    require(all(row["overlap"] == 0 for row in p["duplicate_checks"].values()), "Historical archive duplicate")
    fd = p["fixed_y_derivative_audit"]
    np.testing.assert_array_equal(fd["centers"], model["fixed_y_center_indices"])
    np.testing.assert_array_equal(fd["steps"], data["fd_steps"])
    close(fd["max_abs_error_by_step"], model["fixed_y_max_abs_by_step"], "Derivative observation receipt", 2e-12)
    close(fd["max_abs_error_by_step_and_stratum"], model["fixed_y_max_abs_by_step_and_stratum"],
          "Derivative per-stratum receipt", 2e-12)
    chunk_receipt = read(root / "physical-chunk-receipt.json")
    require(all(chunk_receipt[key] == p[key] for key in (
        "stage", "protocol_sha256", "protocol_commit", "code_sha256", "physical_engine_sha256",
        "formal_panel_sha256", "decision_parent_sha256")), "Checkpoint protocol identity")
    rows = chunk_receipt["chunks"]
    require(len(rows) == sum(counts) and len({row["sha256"] for row in rows}) == len(rows),
            "Incomplete or reused checkpoint records")
    checkpoint = root / ".physical-chunks"
    local = checkpoint.is_dir()
    for i, row in enumerate(rows):
        j, k = int(data["stratum_index"][i]), int(data["center_index"][i])
        spec = cfg["strata"][j]
        require(row["index"] == i and row["stratum_index"] == j and row["center_index"] == k
                and row["seed"] == spec["pair_seed"] and row["stratum"] == spec["name"] and row["pairs"] == r
                and np.isfinite(row["seconds"]) and row["seconds"] > 0,
                f"Checkpoint manifest row {i} differs")
        if local:
            file = checkpoint / f"{spec['name']}-{k:04d}.npz"
            require(sha(file) == row["sha256"] and read(file.with_suffix(".json")) == row,
                    f"Checkpoint changed: {file}")
    close(sum(row["seconds"] for row in rows), p["center_compute_seconds"], "Measured center execution time", 5e-8)
    return dict(manifest_rows=len(rows), verified_local_checkpoints=len(rows) if local else 0,
                physical_code_sha256=p["code_sha256"], physical_run_seconds=p["run_seconds"],
                physical_peak_rss_gib=p["peak_rss_gib"], physical_panel_sha256=p["panel_sha256"])


def quantile_upper(sample, alpha):
    rank = (len(sample) - 1) * (1 - alpha)
    lower = int(rank)
    ordered = np.sort(sample, axis=0)
    return ordered[lower] + (rank-lower) * (ordered[lower+1]-ordered[lower])


def audit_statistics(root, cfg, risk, offsets):
    lock = read(FORMAL_029_CONFIG)["sample_lock"]
    settings = cfg["statistics"]
    alpha = settings["risk_alpha"]
    padding = np.asarray(settings["risk_allowance"])
    margin = np.asarray(settings["risk_margins"])
    require(alpha == lock["physical_risk_endpoint_alpha"] == .05/24
            and settings["risk_margins"] == lock["physical_risk_margins"]
            and settings["risk_allowance"] == lock["physical_risk_numerical_allowance"]
            and settings["bootstrap_draws"] == lock["bootstrap_resamples"] == 16000
            and settings["method"] == lock["risk_interval"] == "percentile"
            and settings["quantile_method"] == "linear" and settings["family_leaves"] == 9,
            "Changed pressure family-wise interpretation or numerical margins")
    s = read(root / "screening.json")
    stat_path = root / "screening-statistics.npz"
    require(s["protocol_sha256"] == read(root / "registration.json")["protocol_sha256"]
            and s["physical_sha256"] == sha(root / "physical.npz") and s["statistics_sha256"] == sha(stat_path)
            and s["script_sha256"] == sha(SCRIPTS / "run-tdcii-pressure-0210.py")
            and s["stage"] == "formal" and s["strata"] == list(STRATA),
            "Statistics receipt protocol, script or payload identity")
    p = array(stat_path)
    n0, draws = cfg["strata"][0]["centers"], settings["bootstrap_draws"]
    require(all(row["centers"] == n0 for row in cfg["strata"]) and s["centers_per_stratum"] == n0
            and s["pairs_per_center"] == cfg["design"]["repeats"] and s["bootstrap_draws"] == draws
            and p["bootstrap_indices"].shape == (3, draws, n0)
            and p["bootstrap_indices"].dtype == np.dtype("<u2")
            and p["bootstrap_means"].shape == (3, draws, 9)
            and p["center_risk_pooled"].shape == (3, n0, 3)
            and p["center_risk_by_seed"].shape == (3, n0, 2, 3),
            "Incomplete bootstrap evidence")
    bank_hash = []
    upper = np.empty((3, 3, 3))
    center_rows = []
    max_difference = 0.
    for j, (a, b, spec) in enumerate(zip(offsets[:-1], offsets[1:], cfg["strata"], strict=True)):
        by_seed = risk[a:b].mean(axis=1)
        pooled = by_seed.mean(axis=1)
        center_rows.append(dict(seed_order=list(SEEDS), pooled_mean=pooled.mean(axis=0).tolist(),
                                by_seed_mean=by_seed.mean(axis=0).tolist()))
        close(by_seed, p["center_risk_by_seed"][j], f"Per-seed paired center means: {spec['name']}", 2e-11)
        close(pooled, p["center_risk_pooled"][j], f"Equal-weight center means: {spec['name']}", 2e-11)
        index_bank = p["bootstrap_indices"][j]
        rng = np.random.Generator(np.random.PCG64(spec["inference_seed"]))
        generated = rng.integers(n0, size=(draws, n0), dtype=np.uint16)
        np.testing.assert_array_equal(index_bank, generated)
        bank_hash.append(hashlib.sha256(index_bank.astype("<u2", copy=False).tobytes()).hexdigest())
        frame = np.column_stack((pooled, by_seed.reshape(n0, 6)))
        trial = np.vstack([frame[partition].mean(axis=1)
                           for partition in np.array_split(index_bank, (draws + 63)//64)])
        max_difference = max(max_difference, close(trial, p["bootstrap_means"][j],
                                                    f"Ordinary explicit-index statistics: {spec['name']}", 2e-11))
        upper[j] = quantile_upper(trial, alpha).reshape(3, 3) + padding
    for key, value in (("risk_upper_pooled", upper[:, 0]), ("risk_upper_by_seed", upper[:, 1:])):
        close(value, p[key], f"Statistical archive {key}", 2e-11)
        close(value, s[key], f"Statistical receipt {key}", 2e-11)
    require(bank_hash == s["bootstrap_sha256"], "Screening bootstrap index digest")
    gates = upper[:, 0] <= margin
    per_layer = gates.all(axis=1)
    np.testing.assert_array_equal(s["passed_by_stratum"], per_layer)
    require(bool(gates.all()) == s["passed_statistical_screen"], "Independent pressure decision differs")
    return dict(passed=bool(gates.all()), end_point_passes=gates.tolist(), passed_by_stratum=per_layer.tolist(),
                risk_upper_pooled=upper[:, 0].tolist(), risk_upper_by_seed=upper[:, 1:].tolist(), center_rows=center_rows,
                alpha=alpha, risk_margins=margin.tolist(), risk_allowance=padding.tolist(),
                number_resamples_per_stratum=draws, exact_indices_replayed=3*draws*n0,
                bootstrap_index_sha256_by_stratum=bank_hash, maximum_bootstrap_replay_error=max_difference,
                independent_order_statistic="Linear interpolation between neighboring sorted whole-center means")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--out", "--verify-dir", required=True, type=Path)
    parser.add_argument("--write-receipt", type=Path)
    args = parser.parse_args()
    root = args.out
    start = perf_counter()
    cfg, digest, commit, prior = registration(root, args.config)
    data = array(root / "physical.npz")
    risk, parent, offsets, details = audit_observations(data, cfg, prior)
    dedup = audit_dedup(data, cfg, prior)
    latent = audit_latent_draws(data, offsets, cfg)
    model = audit_model(data, parent, prior, cfg, offsets)
    sentinels = audit_observation_sentinels(data, parent, prior, cfg, offsets)
    manifest = audit_physical_receipt(root, cfg, commit, digest, data, details, model)
    stage = cfg["phase_policy"]["stage"]
    stats = audit_statistics(root, cfg, risk, offsets) if stage == "formal" else None
    files = ["registration.json", "physical.npz", "physical-receipt.json", "physical-chunk-receipt.json"]
    if stage == "formal":
        files.extend(("screening.json", "screening-statistics.npz"))
    receipt = dict(
        stage=stage, passed=True, independent_admission=bool(stats and stats["passed"]),
        protocol_sha256=digest, protocol_commit=commit, verifier_sha256=sha(Path(__file__)),
        verified_file_sha256={name: sha(root / name) for name in files},
        physical=details, deduplication=dedup, latent_replay=latent, independent_model=model,
        sentinel_reconstruction=sentinels, checkpoint_manifest=manifest, statistics=stats,
        formal_029_reopened=False, item_03_opened=False, sampling=cfg["phase_policy"]["sampling"],
        elapsed_seconds=perf_counter()-start,
        peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**30 if sys.platform=="darwin" else 2**20),
    )
    payload = json.dumps(receipt, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if args.write_receipt:
        pending = args.write_receipt.with_name("." + args.write_receipt.name + ".tmp")
        pending.write_text(payload)
        pending.replace(args.write_receipt)
    print(payload, end="")


if __name__ == "__main__":
    main()
