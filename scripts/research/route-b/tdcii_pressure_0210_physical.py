"""Generate only the registered 02.10 pressure-layer G/P cohort."""

import math
import platform
import resource
import runpy
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from tdcii_budget_data import C, DIM, R, S, archive, library, read, require, sha
from tdcii_dictionary_training import training_config
from tdcii_domain_pairs import _array_hash
from tdcii_formal_029_physical import _extend_history
from tdcii_risk_b_physical import A_CONFIG, _historical, _numeric_probes
from tdcii_risk_physical import (
    FOURTH, HISTORY_CFG, OBSERVATION_HASH_COLUMN, PAIR_LABELS, PARENT, RISK_LABELS,
    FrozenModels, _check_unique_panels, _generate_one, atomic_json, atomic_npz,
)


FORMAL_CONFIG = C / "tdcii-v191-step029-formal.json"
HANDOFF = R / "v191-step0210-handoff" / "handoff.json"
ROOTS = {
    "development": C / "tdcii-v191-step0210-pressure-development.json",
    "formal": C / "tdcii-v191-step0210-pressure.json",
}
PHYSICAL_FILES = ("physical.npz", "physical-chunk-receipt.json")
LAYER_NAMES = ("low_acc_only", "high_shallow_ast_only", "acc_ast_overlap")


def _registered(root, cfg, protocol_sha256):
    """Check phase, model identity and remote protocol ancestry before any RNG use."""
    phase = cfg["phase_policy"]
    stage = phase["stage"]
    require(stage in ROOTS and phase["allow_generation"] == ["step_02_10_pressure"],
            "Only registered 02.10 pressure cohorts may be generated")
    path = ROOTS[stage]
    revision = subprocess.check_output(["git", "log", "-1", "--format=%H", "--", str(path)],
                                       text=True).strip()
    require(revision and subprocess.check_output(["git", "show", f"{revision}:{path}"]) == path.read_bytes()
            and sha(path) == protocol_sha256 and read(path) == cfg, "Pressure config is not the committed protocol")
    require(subprocess.run(["git", "merge-base", "--is-ancestor", revision, "refs/remotes/origin/main"],
                           check=False).returncode == 0, "Pressure protocol must be in GitHub main ancestry")
    registration = read(root / "registration.json")
    require(registration["protocol_sha256"] == protocol_sha256 and registration["protocol_commit"] == revision,
            "Pressure registration missing or altered")
    for name, checksum in cfg["pinned_sha256"].items():
        require(sha(name) == checksum, f"Changed registered pressure input {name}")

    formal = read(FORMAL_CONFIG)
    evidence = Path(cfg["formal_reference"])
    verdict = read(evidence / "decision.json")
    handoff = read(HANDOFF)["decision"]
    require(handoff["audit_completed"] and handoff["all_formal_029_gates_passed"]
            and not handoff["item_03_opened"] and verdict["formal_02_9_passed"]
            and not verdict["reserved_item_03_opened"] and not verdict["formal_stress_stream_opened"],
            "Pressure supplement requires the closed 02.9 and 02.10 handoff")
    require(phase["sampling"] == verdict["sampling"] == handoff["sampling"] and all(phase["sampling"].values()),
            "The two sampling pauses must remain active")
    require(cfg["physical"] == formal["physical"] and
            all(cfg[key] == formal[key] for key in ("previous_config", "previous_redo", "development_a", "development_b")),
            "Pressure physical target differs from formal 02.9")
    for name, checksum in formal["sample_lock"]["pinned_inputs_sha256"].items():
        require(sha(name) == checksum, f"Changed frozen weight or development scale {name}")
    for name, checksum in verdict["evidence_sha256"].items():
        require(sha(evidence / name) == checksum, f"Changed formal 02.9 evidence {name}")

    strata = cfg["strata"]
    require(tuple(entry["name"] for entry in strata) == LAYER_NAMES, "Unexpected pressure layer order")
    previous = read(A_CONFIG)
    reserve = {seed for group in previous["streams"].values() for seed in group.values()}
    reserve.update(previous["phase_policy"]["reserved_item_03_and_later"])
    require(cfg["sealed_streams"]["item_03_and_later"] == previous["phase_policy"]["reserved_item_03_and_later"]
            and cfg["sealed_streams"]["unused_formal_029_stress"] == formal["streams"]["stress"],
            "Changed protected stream declarations")
    if stage == "formal":
        historical = read(ROOTS["development"])
        reserve.update(entry[key] for entry in historical["strata"] for key in ("center_seed", "pair_seed"))
        reserve.add(historical["design_power"]["stream"])
        namespace_book = historical["formal_namespace_book"]
        for entry, prior, book in zip(strata, historical["strata"], namespace_book, strict=True):
            require(entry["physical_bounds"] == prior["physical_bounds"], "Changed finalized pressure-layer scope")
            require(all(entry[key] == book[key] for key in ("name", "center_seed", "pair_seed", "inference_seed")),
                    "Changed pre-reserved formal pressure roots")
        pilot = Path(cfg["pressure_development"])
        require(str(pilot / "physical.npz") in cfg["pinned_sha256"], "Independent pilot panel must be pinned")
        roots = [entry[key] for entry in strata for key in ("center_seed", "pair_seed", "inference_seed")]
    else:
        require(all(entry["centers"] == 64 for entry in strata), "Frozen development denominator")
        reserve.update(entry[key] for entry in cfg["formal_namespace_book"]
                       for key in ("center_seed", "pair_seed", "inference_seed"))
        roots = [entry[key] for entry in strata for key in ("center_seed", "pair_seed")]
        roots.append(cfg["design_power"]["stream"])
    require(all(isinstance(seed, int) and not isinstance(seed, bool) and seed > 0 for seed in roots)
            and len(roots) == len(set(roots)) and set(roots).isdisjoint(reserve),
            "Pressure streams overlap development, formal 02.9 or a protected namespace")
    require(cfg["design"]["repeats"] == 32 and all(entry["centers"] >= cfg["physical"]["fd_audit_centers"]
                                                   for entry in strata), "Incomplete pressure panel design")
    return stage, revision, formal, evidence


def _centers(strata, bounds, thresholds):
    """Draw uniform coordinates independently on each fixed disjoint rectangle."""
    theta, labels, indices = [], [], []
    for layer, spec in enumerate(strata):
        support = np.asarray(spec["physical_bounds"], dtype=float)
        require(support.shape == bounds.shape and np.isfinite(support).all()
                and np.all(support[:, 1] > support[:, 0])
                and np.all(support[:, 0] >= bounds[:, 0]) and np.all(support[:, 1] <= bounds[:, 1]),
                f"Pressure bounds outside the fixed ten-dimensional prior for {spec['name']}")
        n = spec["centers"]
        uniform = np.random.Generator(np.random.PCG64(spec["center_seed"])).uniform(size=(n, len(bounds)))
        sample = support[:, 0] + np.ptp(support, axis=1) * uniform
        low = sample[:, 0] <= thresholds["low_acc"]
        high_shallow = ((sample[:, 6] >= thresholds["high_ast_log_amplitude"])
                        & (sample[:, 7] <= thresholds["shallow_ast_slope"]))
        mask = (low & ~high_shallow, ~low & high_shallow, low & high_shallow)[layer]
        require(mask.all(), f"Draw outside its pressure stratum {spec['name']}")
        theta.append(sample)
        labels.append(np.full(n, layer))
        indices.append(np.arange(n))
    return np.vstack(theta), np.concatenate(labels), np.concatenate(indices)


def _checkpoint(root, identity):
    chunks = root / ".physical-chunks"
    chunks.mkdir(exist_ok=True)
    stamp = chunks / "identity.json"
    if stamp.exists():
        require(read(stamp) == identity, "Pressure checkpoints were made by a different protocol or generator")
    else:
        atomic_json(stamp, identity)
    return chunks


def _existing_receipt(root, path, identity):
    body = read(path)
    require(all(body[key] == value for key, value in identity.items())
            and body["pressure_generated"] and not body["item_03_opened"],
            "Final physical evidence belongs to a different pressure protocol")
    require(set(body["artifacts_sha256"]) == set(PHYSICAL_FILES), "Missing physical artifact in finalized manifest")
    for name, checksum in body["artifacts_sha256"].items():
        require(sha(root / name) == checksum, f"Changed finalized pressure artifact {name}")
    return body


def generate_physical(root, cfg, protocol_sha256):
    """Run the signed pressure target, with a separate checkpoint for each center."""
    root = Path(root)
    stage, revision, formal, formal_root = _registered(root, cfg, protocol_sha256)
    identity = dict(stage=stage, protocol_sha256=protocol_sha256, protocol_commit=revision,
                    code_sha256=sha(Path(__file__)),
                    physical_engine_sha256=sha(S / "tdcii_risk_physical.py"),
                    formal_panel_sha256=sha(formal_root / "physical.npz"),
                    decision_parent_sha256=sha(HANDOFF))
    receipt_path = root / "physical-receipt.json"
    if receipt_path.exists():
        return _existing_receipt(root, receipt_path, identity)
    chunks = _checkpoint(root, identity)
    start = perf_counter()

    model_cfg = read(Path(formal["previous_config"]))
    prior = archive(PARENT)
    redo_root = Path(formal["previous_redo"])
    redo = archive(redo_root / "physical.npz")
    screen = archive(redo_root / "screen-data.npz")
    library_started = perf_counter()
    scale = prior["fixed_scale"]
    batches, gram, ids, kernel, basis, instruments, _, caches, closure = library(
        {"observation": model_cfg["observations"]}, scale, prior["anchor_selection"])
    library_seconds = perf_counter() - library_started
    np.testing.assert_array_equal(ids, prior["source_ids"])
    np.testing.assert_array_equal(ids, redo["source_ids"])
    np.testing.assert_array_equal(scale, redo["scale"])
    np.testing.assert_array_equal(basis, redo["basis"])
    with np.load(formal_root / "physical.npz", allow_pickle=False) as frozen:
        for key, actual in (("source_ids", ids), ("scale", scale), ("basis", basis), ("direction", redo["directions"][1:2])):
            np.testing.assert_array_equal(actual, frozen[key])
        projection = frozen["projection_directions"]
    opts = cfg["physical"]
    require(len(ids) == opts["source_count"] and read(redo_root / "screen.json")["selected_rank"] == 64
            and projection.shape == (opts["independent_projections"], DIM)
            and opts["source_and_component_tags"] == model_cfg["design"]["component_tags"],
            "Frozen source catalog, dictionary, projection or component streams differ")
    seeds = tuple(opts["seed_order"])
    require(seeds == tuple(model_cfg["streams"]["initialization"]), "The frozen seed order changed")
    anchor = archive(redo_root / "weights/physical-anchor.npz")
    states = tuple(archive(redo_root / f"weights/physical-B-{seed}.npz") for seed in seeds)
    model = FrozenModels(model_cfg, kernel, basis, redo["raw_basis"], scale, redo["directions"][1:2],
                         seeds, states, anchor, training_config(model_cfg, "physical"))
    np.testing.assert_array_equal(model.templates, screen["templates_raw"][:64])
    np.testing.assert_allclose(model.direction.reshape(-1), [1.6, 0, 0, 0, 0, 0, -2.35, 0, 0, 0],
                               atol=1e-15, rtol=0)
    saved_scales = read(redo_root / "fit-scales.json")["screening"]
    scales = np.array([saved_scales[name] for name in FOURTH])

    strata = cfg["strata"]
    repeats = cfg["design"]["repeats"]
    bounds = np.asarray(model_cfg["design"]["bounds"])
    theta, stratum_index, center_index = _centers(strata, bounds, formal["diagnostics"]["profile_thresholds"])
    normalized = theta / np.ptp(bounds, axis=1)
    loader = runpy.run_path(str(S / "run-tdcii-v191-step027.py"))
    history_cfg = read(HISTORY_CFG)
    _, _, parameter_history = loader["parameter_history"](history_cfg, theta)
    history, _, old_a, old_a_counts = _historical(Path(formal["development_a"]), redo, prior, screen, ids,
                                                 scale, history_cfg, loader)
    old_b, _, old_b_counts = _extend_history(history, Path(formal["development_b"]) / "physical.npz")
    old_formal, _, formal_hash_counts = _extend_history(history, formal_root / "physical.npz")
    additional = {
        "development_A": old_a, "development_B": old_b, "formal_02_9": old_formal,
        "redo": redo["theta"], "02_7": prior["theta"],
    }
    history_counts = {"formal_02_9": formal_hash_counts, "development_A": old_a_counts,
                      "development_B": old_b_counts}
    if stage == "formal":
        pilot, _, pilot_counts = _extend_history(history, Path(cfg["pressure_development"]) / "physical.npz")
        additional["pressure_development"] = pilot
        history_counts["pressure_development"] = pilot_counts
    for name, points in additional.items():
        distance = float(cKDTree(points / np.ptp(bounds, axis=1)).query(normalized, p=np.inf)[0].min())
        require(distance > opts["near_duplicate_prior_fraction"], f"Pressure parameter repeated from {name}")
        parameter_history[f"min_to_{name}"] = distance
    old_standard = set().union(*(history[key] for key in OBSERVATION_HASH_COLUMN[:3]))
    del redo, screen, prior, old_a, old_b, old_formal, additional

    manifest, rows = [], []
    generated = 0
    for index, point in enumerate(theta):
        lane, here = int(stratum_index[index]), int(center_index[index])
        spec = strata[lane]
        seed = spec["pair_seed"]
        name = chunks / f"{spec['name']}-{here:04d}.npz"
        record = name.with_suffix(".json")
        metadata = dict(index=index, center_index=here, stratum_index=lane, stratum=spec["name"],
                        seed=seed, pairs=repeats)
        if record.exists():
            entry = read(record)
            require(all(entry[key] == value for key, value in metadata.items())
                    and sha(name) == entry["sha256"], f"Changed pressure checkpoint {name}")
            data = archive(name)
            np.testing.assert_array_equal(data["theta"], point)
        else:
            tick = perf_counter()
            data = _generate_one(point, here, repeats, seed, model, batches, gram, ids, instruments, caches,
                                 projection, scales, cfg, model_cfg["numeric"], "broad")
            atomic_npz(name, **data)
            entry = dict(**metadata, seconds=perf_counter()-tick, sha256=sha(name))
            atomic_json(record, entry)
            generated += 1
        rows.append(data)
        manifest.append(entry)
        if (here+1) % 32 == 0 or here+1 == spec["centers"]:
            print(f"02.10 pressure {stage} {spec['name']} {here+1}/{spec['centers']} centers", flush=True)

    data = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
    del rows
    n = len(theta)
    require(data["physical"].shape == (n, repeats, 2, 3) and data["obs"].shape == (n, repeats, 2, DIM)
            and all(np.isfinite(v).all() for v in data.values() if v.dtype.kind != "U"),
            "Incomplete or nonfinite pressure data")
    overlap = _check_unique_panels([data], history)
    require(not set(data["draw_hashes"][..., :3].ravel()) & old_standard,
            "Pressure instrument draw collides with a historical component")
    probes = []
    for lane in range(len(strata)):
        at = np.flatnonzero(stratum_index == lane)
        probes.append(at[np.linspace(0, len(at)-1, opts["fd_audit_centers"], dtype=int)])
    fd_index = np.concatenate(probes)
    numeric = _numeric_probes(data, theta, model, fd_index, opts, model_cfg["numeric"])
    analytic = np.concatenate((data["base_score"][fd_index, ..., None], data["candidate_score"][fd_index]), axis=-1)
    error = np.abs(numeric["fd_score"] - analytic[:, None])
    by_layer = np.stack([error[stratum_index[fd_index] == lane].max(axis=(0, 2, 3, 4))
                         for lane in range(len(strata))])

    atomic_npz(root / "physical.npz", **data, **numeric, fd_max_abs_by_step_and_stratum=by_layer,
               stratum_index=stratum_index, center_index=center_index, stratum_names=np.asarray(LAYER_NAMES),
               source_ids=ids, scale=scale, coordinate_scale=scale, basis=basis, direction=model.direction,
               projection_directions=projection, pair_labels=PAIR_LABELS, risk_labels=RISK_LABELS,
               fourth_labels=FOURTH, draw_hash_columns=OBSERVATION_HASH_COLUMN, seeds=seeds)
    atomic_json(root / "physical-chunk-receipt.json", dict(**identity, chunks=manifest))
    measured = math.fsum(row["seconds"] for row in manifest)
    receipt = dict(
        **identity, pressure_generated=True, item_03_opened=False, reserved_streams_opened=False,
        formal_029_stress_stream_opened=False, sampling=cfg["phase_policy"]["sampling"],
        artifacts_sha256={name: sha(root / name) for name in PHYSICAL_FILES},
        panel_sha256=sha(root / "physical.npz"), stratum_names=list(LAYER_NAMES),
        center_counts=[s["centers"] for s in strata], pairs_per_center=[repeats]*len(strata),
        source_count=len(ids), ordered_source_sha256=_array_hash(ids, "<i8"),
        closure=dict(source=closure[0], gram=closure[1], covariance=float(data["covariance_closure"].max()),
                     tensor=float(data["tensor_closure"].max()), teacher_replay=float(data["teacher_replay_error"].max())),
        fixed_y_derivative_audit=dict(centers=fd_index.tolist(), steps=numeric["fd_steps"].tolist(),
                                      max_abs_error_by_step=numeric["fd_max_abs_by_step"].tolist(),
                                      max_abs_error_by_step_and_stratum=by_layer.tolist()),
        parameter_history=parameter_history, duplicate_checks=overlap, historical_recent_hash_counts=history_counts,
        library_seconds=library_seconds, run_seconds=perf_counter()-start, center_compute_seconds=measured,
        newly_computed_chunks_this_invocation=generated, platform=platform.platform(), numpy=np.__version__,
        peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**30 if sys.platform=="darwin" else 2**20))
    atomic_json(receipt_path, receipt)
    return receipt
