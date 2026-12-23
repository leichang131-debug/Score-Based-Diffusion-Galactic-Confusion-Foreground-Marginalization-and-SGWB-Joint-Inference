"""Generate paired confirmation panels using the frozen 60-D density and simulator."""
from pathlib import Path
from time import perf_counter
import runpy

import numpy as np
from scipy.spatial import cKDTree

from tdcii_budget_data import DIM, S, archive, library, read, require
from tdcii_dictionary_inputs import HASH_KEYS, archive_hashes
from tdcii_dictionary_training import training_config
from tdcii_domain_pairs import paired_observations
from tdcii_formal_029_physical import _extend_history
from tdcii_item03_physical import evaluate_scores
from tdcii_risk_b_physical import _historical
from tdcii_risk_physical import (
    FrozenModels, HISTORY_CFG, OBSERVATION_HASH_COLUMN, PARENT, _check_unique_panels,
    atomic_json, atomic_npz,
)


class Physical:
    def __init__(self, cfg):
        self.cfg = cfg
        self.prior = read(Path(cfg["previous_config"]))
        self.parent = archive(PARENT)
        redo = Path(cfg["previous_redo"])
        self.redo = archive(redo / "physical.npz")
        scale = self.parent["fixed_scale"]
        self.batches, self.gram, self.ids, kernel, basis, self.instruments, _, _, self.closure = library(
            {"observation": self.prior["observations"]}, scale, self.parent["anchor_selection"])
        for key, value in (("scale", scale), ("basis", basis), ("source_ids", self.ids)):
            np.testing.assert_array_equal(self.redo[key], value)
        np.testing.assert_array_equal(self.parent["source_ids"], self.ids)
        np.testing.assert_array_equal(self.redo["directions"], cfg["directions"])
        self.seeds = tuple(cfg["physical"]["seed_order"])
        self.model = FrozenModels(
            self.prior, kernel, basis, self.redo["raw_basis"], scale, np.asarray(cfg["directions"])[:3],
            self.seeds, tuple(archive(redo / "weights" / f"physical-B-{seed}.npz") for seed in self.seeds),
            archive(redo / "weights/physical-anchor.npz"), training_config(self.prior, "physical"),
        )
        self.history = None
        self.panels = {}

    def histories(self, paths):
        if self.history is None:
            loader = runpy.run_path(str(S / "run-tdcii-v191-step027.py"))
            seen, _, old_a, _ = _historical(
                Path(self.cfg["development_a"]), self.redo, self.parent,
                archive(Path(self.cfg["previous_redo"]) / "screen-data.npz"), self.ids, self.model.scale,
                read(HISTORY_CFG), loader,
            )
            centers = [old_a, self.redo["theta"], self.parent["theta"]]
            for path in paths:
                theta, _, _ = _extend_history(seen, path)
                centers.append(theta)
            for path in self.cfg["history"]["legacy_observation_archives"]:
                with np.load(path, allow_pickle=False) as previous:
                    for key in previous.files:
                        if key == "observation_hash" or key.endswith("/observation_hash"):
                            seen["observation_scaled"].update(previous[key].ravel())
            self.history = seen, np.concatenate(centers)
        seen, centers = self.history
        result = {name: set(values) for name, values in seen.items()}
        for data in self.panels.values():
            for j, key in enumerate(OBSERVATION_HASH_COLUMN):
                result[key].update(data["draw_hashes"][..., j].ravel())
            for key in ("foreground", "stationary", "observation", "observation_scaled"):
                result[key].update(data[f"{key}_hashes"].ravel())
        return result, centers

    def row(self, theta, stream, index, size, event):
        cov, amp, tangent, log_amp = event
        opts = self.cfg["physical"]
        pair_cfg = dict(
            design=dict(replicates=size, streams={"phase_and_noise": [stream]},
                        component_tags=opts["source_and_component_tags"]),
            evaluation=dict(thresholds={"mean_cov_abs": opts["covariance_tolerance"]}),
        )
        g = paired_observations(
            self.batches, self.gram, self.ids, cov, amp, tangent, log_amp, *self.instruments,
            theta, self.model.direction, pair_cfg, index, 0,
        )
        y = g["y"]
        base, ds, correction, delta = evaluate_scores(self.model, y, theta, event)
        teacher = g["teacher"]
        require(np.max(abs(teacher[::2] - ds[::2])) <= opts["numerical_replay_tolerance"],
                "Exact G score fails closure")
        require(g["min_nonforeground_eigenvalue"] > 0, "P conditional covariance is not positive definite")
        residual = delta[1::2, :, 1]
        change = residual * (2 * (ds[1::2, 1] - teacher[1::2, 1])[:, None] + residual)
        risk = np.stack((change, -correction[1::2] / DIM, -correction[::2] / DIM), axis=-1)
        hashes = {key: [] for key in HASH_KEYS}
        archive_hashes(hashes, g, self.model.scale)
        result = dict(
            theta=theta, obs=y.reshape(size, 2, DIM), stationary=g["components"].sum(axis=1),
            draw_hashes=g["hashes"], direction_teacher=teacher.reshape(size, 2, 3),
            direction_base_score=ds.reshape(size, 2, 3),
            direction_candidate_score=(ds[:, None] + delta).reshape(size, 2, 2, 3),
            base_loglike=base.reshape(size, 2),
            candidate_loglike=(base[:, None] + correction).reshape(size, 2, 2), physical=risk,
            covariance=cov, foreground_covariance=np.einsum("b,bij->ij", amp**2, self.gram),
            covariance_tangent=tangent[1], covariance_closure=g["covariance_closure"],
            minimum_conditional_eigenvalue=g["min_nonforeground_eigenvalue"],
        )
        for key in ("foreground", "stationary", "observation", "observation_scaled"):
            result[f"{key}_hashes"] = np.asarray(hashes[key])
        require(all(np.isfinite(x).all() for x in result.values() if np.asarray(x).dtype.kind != "U"),
                "Nonfinite physical evidence")
        return result


def risk_coordinates(cfg):
    theta, layers = [], []
    for lane, item in enumerate(cfg["risk_strata"]):
        bounds = np.asarray(item["physical_bounds"])
        uniform = np.random.Generator(np.random.PCG64(item["center_namespace"])).random((item["centers"], 10))
        theta.extend(bounds[:, 0] + uniform * np.ptp(bounds, axis=1))
        layers.extend([lane] * item["centers"])
    return np.asarray(theta), np.asarray(layers)


def generate(root, role, engine, histories, protocol, digest):
    """Build one preregistered panel in durable whole-center or equal-sized chunks."""
    cfg = engine.cfg
    tick = perf_counter()
    path = root / f"{role}-physical.npz"
    receipt_path = root / f"{role}-physical-receipt.json"
    if receipt_path.is_file():
        receipt = read(receipt_path)
        require(receipt["protocol_sha256"] == protocol and receipt["panel_sha256"] == digest(path),
                f"Altered {role} panel")
        engine.panels[role] = archive(path)
        return engine.panels[role], receipt
    old, historical_theta = engine.histories(histories)
    chunks = root / f".{role}-chunks"
    chunks.mkdir(exist_ok=True)
    stamp = chunks / "identity.json"
    ident = dict(role=role, protocol_sha256=protocol)
    if stamp.is_file():
        require(read(stamp) == ident, "Checkpoint protocol mismatch")
    else:
        atomic_json(stamp, ident)

    if role == "risk":
        theta, layers = risk_coordinates(cfg)
        repeats = chunk_size = cfg["risk"]["pairs"]
        ns = [row["pair_namespace"] for row in cfg["risk_strata"]]
        start = np.r_[0, np.cumsum([row["centers"] for row in cfg["risk_strata"]])]
        local = np.arange(len(theta)) - start[layers]
        widths = np.ptp(cfg["prior_bounds"], axis=1)
        historical_min = float(cKDTree(historical_theta/widths).query(theta/widths, p=np.inf)[0].min())
        self_min = float(cKDTree(theta/widths).query(theta/widths, k=2, p=np.inf)[0][:, 1].min())
        require(min(historical_min, self_min) > cfg["physical"]["near_duplicate_prior_fraction"],
                "A risk center overlaps a historical or current center")
    else:
        require(role in ("probe", "lc3"), "Unknown physical confirmation role")
        theta = np.asarray(cfg["anchors"]["theta"])
        layers = local = np.arange(len(theta))
        repeats = 1 if role == "probe" else cfg["lc3"]["pairs"]
        chunk_size = 1 if role == "probe" else cfg["lc3"]["chunk_size"]
        ns = [cfg["streams"][f"{role}_pairs"]] * len(theta)
        historical_min = self_min = None
    require(repeats % chunk_size == 0, "Complete paired chunks required")

    rows, manifest = [], []
    fixed = {"theta", "covariance", "covariance_tangent", "foreground_covariance",
             "covariance_closure", "minimum_conditional_eigenvalue"}
    for index, (point, lane, group_index) in enumerate(zip(theta, layers, local, strict=True)):
        parts = []
        event = engine.model.prepare(point)
        for start in range(0, repeats, chunk_size):
            chunk = int(group_index) * (repeats // chunk_size) + start // chunk_size
            item = chunks / f"{index:04d}-{start:05d}.npz"
            meta = item.with_suffix(".json")
            expected = dict(center=index, chunk=chunk, start=start, stop=start+chunk_size,
                            pair_namespace=ns[lane])
            if meta.is_file():
                record = read(meta)
                require(all(record[key] == v for key, v in expected.items()) and
                        record["sha256"] == digest(item), "Altered physical checkpoint")
                piece = archive(item)
                np.testing.assert_array_equal(piece["theta"], point)
            else:
                begin = perf_counter()
                piece = engine.row(point, ns[lane], chunk, chunk_size, event)
                atomic_npz(item, **piece)
                record = dict(expected, sha256=digest(item), seconds=perf_counter()-begin)
                atomic_json(meta, record)
            require(piece["obs"].shape == (chunk_size, 2, DIM), "Incomplete physical chunk")
            parts.append(piece)
            manifest.append(record)
        rows.append({key: parts[0][key] if key in fixed else np.concatenate([p[key] for p in parts])
                     for key in parts[0]})
        if (index+1) % 32 == 0 or index+1 == len(theta) or role != "risk":
            print(f"Item 04 {role} {index+1}/{len(theta)} centers × {repeats} pairs", flush=True)
    data = {key: np.stack([r[key] for r in rows]) for key in rows[0]}
    duplicates = _check_unique_panels([data], old)
    norms = set().union(*(old[k] for k in OBSERVATION_HASH_COLUMN[:3]))
    require(not (set(data["draw_hashes"][..., :3].ravel()) & norms), "Cross-role normal reuse")
    data.update(stratum_index=layers, center_local=local, pair_namespaces=np.asarray(ns, dtype=np.uint64),
                source_ids=engine.ids, scale=engine.model.scale, directions=engine.model.direction, seeds=engine.seeds)
    atomic_npz(path, **data)
    book = root / f"{role}-physical-chunks.json"
    atomic_json(book, dict(protocol_sha256=protocol, chunks=manifest))
    receipt = dict(protocol_sha256=protocol, panel_sha256=digest(path), manifest_sha256=digest(book),
                   role=role, centers=len(theta), pairs_per_center=repeats, chunk_size=chunk_size,
                   actual_pairs=len(theta)*repeats, duplicates=duplicates, historical_min_scaled_Linf=historical_min,
                   self_min_scaled_Linf=self_min, source_count=len(engine.ids), source_gram_closure=list(engine.closure),
                   computed_seconds=sum(row["seconds"] for row in manifest), seconds=perf_counter()-tick)
    atomic_json(receipt_path, receipt)
    engine.panels[role] = data
    return data, receipt
