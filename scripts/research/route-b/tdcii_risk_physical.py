"""Generate the registered Development A TDC II pairs with frozen 02.8 heads."""

import json
import platform
import resource
import runpy
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular
from scipy.spatial import cKDTree

from tdcii_budget_data import C, R, S, DIM, archive, aunit, library, read, require, sha
from tdcii_budget_model import fixed_whitening
from tdcii_dictionary_basis import oracle_screen
from tdcii_dictionary_fit import evaluate, geometry, moment_fields
from tdcii_dictionary_inputs import HASH_KEYS, archive_hashes, historical_hashes, row_hash
from tdcii_dictionary_training import chart, training_config
from tdcii_domain_pairs import _array_hash, paired_observations
from tdcii_explicit_density import ExplicitDensity

REDO_CFG = C / "tdcii-v191-step028-redo.json"
PARENT = R / "v191-step027/panel.npz"
INITIAL_028 = R / "v191-step028/physical.npz"
HISTORY_CFG = C / "tdcii-v191-step027.json"
FOURTH = ("diag", "mixed", "projection", "tensor")
PAIR_LABELS = ("G", "P")
RISK_LABELS = ("P_ACC_AST", "P_NLL_per_dim", "G_NLL_per_dim")
OBSERVATION_HASH_COLUMN = ("ACC_standard", "OMS_standard", "SGWB_standard", "phase", "G_source",
                           "stationary_scaled")


def atomic_json(path, data):
    temp = path.with_name(f".{path.name}.tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def atomic_npz(path, **arrays):
    temp = path.with_name(f".{path.name}.tmp")
    with temp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temp.replace(path)


@dataclass
class FrozenModels:
    cfg: dict
    kernel: object
    basis: np.ndarray
    templates: np.ndarray
    scale: np.ndarray
    direction: np.ndarray
    seeds: tuple
    states: tuple
    anchor: dict
    fit_opt: dict

    @property
    def log_scale(self):
        return float(np.log(self.scale).sum())

    def prepare(self, theta):
        return self.kernel.evaluate(theta, self.direction)

    def scores(self, y, theta, ev, decompose=False):
        cov, amp, dc, dl = ev
        normal = ExplicitDensity(cov, dc, (), amp, dl, self.log_scale,
                                 self.fit_opt["lambda_value"], self.fit_opt["delta_cap"])
        base_log, base_score = normal.evaluate(y)
        z, dz = fixed_whitening(y, cov, dc, self.basis)
        u, du = geometry(self.templates, cov, self.basis, dc)
        features = np.broadcast_to(chart(self.cfg, theta), (len(y), 10))
        widths = np.ptp(self.cfg["design"]["bounds"], axis=1)
        dq = 2*self.direction/widths
        corrections = [evaluate(state, self.anchor, self.fit_opt, z, u, features, dz, du, dq)
                       for state in self.states]
        ratios = np.stack([r[0] for r in corrections], axis=1)
        scores = np.stack([r[1][:, 0] for r in corrections], axis=1)
        decomposition = None
        if decompose:
            terms = ((np.zeros_like(dz), np.zeros_like(du), dq),
                     (dz, np.zeros_like(du), np.zeros_like(dq)),
                     (np.zeros_like(dz), du, np.zeros_like(dq)))
            by_seed = [[evaluate(state, self.anchor, self.fit_opt, z, u, features, *term)[1][:, 0]
                        for term in terms] for state in self.states]
            decomposition = np.transpose(by_seed, (2, 0, 1))
            require(np.allclose(decomposition.sum(-1), scores, atol=1e-12, rtol=0.),
                    "Fixed-y score decomposition failed")
        return base_log, base_score[:, 0], ratios, scores, decomposition

    def clean_log_likelihood(self, y, theta):
        cov, amp, _, _ = self.kernel.evaluate(theta)
        dense = ExplicitDensity(cov, None, (), amp, None, self.log_scale,
                                self.fit_opt["lambda_value"], self.fit_opt["delta_cap"])
        loglike, _ = dense.evaluate(y)
        z = solve_triangular(np.linalg.cholesky(cov), y.T, lower=True, check_finite=False).T @ self.basis
        u, _ = geometry(self.templates, cov, self.basis)
        features = np.broadcast_to(chart(self.cfg, theta), (len(y), 10))
        ratios = [evaluate(state, self.anchor, self.fit_opt, z, u, features)[0]
                  for state in self.states]
        return loglike[:, None] + np.column_stack((np.zeros(len(y)), *ratios))


def _choose_centers(reg, previous, redo_cfg):
    options = reg["physical"]
    cfg = redo_cfg["design"]
    streams = reg["streams"]["A"]
    bounds = np.array(cfg["bounds"], float)
    widths = np.ptp(bounds, axis=1)
    q = np.random.default_rng(streams["broad_centers"]).uniform(
        *cfg["base_quantiles"], (options["broad_centers"], 10))
    broad = bounds[:, 0] + q*widths
    broad_rows = np.flatnonzero(previous["partition"] == 3)
    target_index = int(broad_rows[options["target_broad_index"]])
    target = previous["theta"][target_index].copy()
    q_target = (target - bounds[:, 0])/widths
    radius = options["neighbor_radius_prior_fraction"]
    low, high = cfg["base_quantiles"]
    neighbor_offsets = np.random.default_rng(streams["neighbor_centers"]).uniform(
        np.maximum(low, q_target-radius), np.minimum(high, q_target+radius),
        (options["neighbor_centers"], 10))
    neighbors = bounds[:, 0] + neighbor_offsets*widths
    combined = np.vstack((broad, neighbors))
    records = runpy.run_path(str(S/"run-tdcii-v191-step027.py"))
    _, _, historical = records["parameter_history"](read(HISTORY_CFG), combined)
    for source, old in (("previous_redo", previous["theta"]), ("anchor", target[None])):
        distance = cKDTree(old/widths).query(combined/widths, p=np.inf)[0].min()
        require(distance > options["near_duplicate_prior_fraction"], f"Repeated parameter center in {source}")
        historical[f"min_to_{source}"] = float(distance)
    require(historical["min_between_new"] > options["near_duplicate_prior_fraction"],
            "Repeated Development A center")
    return broad, target[None], neighbors, target_index, historical


def _fourth(theta, cov, amp, model, caches, projection, scales):
    transform = solve_triangular(np.linalg.cholesky(cov).T, model.basis, lower=False)
    lam = model.fit_opt["lambda_value"]
    cap = model.cfg["dictionary"]["oracle_delta_limit"]
    rank = len(model.templates)
    oracle = oracle_screen(caches, transform, amp, model.templates, projection, (rank,),
                           2*lam*cap**4, lam)
    true_K = oracle["true_K"]
    true_k4 = oracle["true_k4"]
    b, gram = oracle["b"], oracle["gram"]
    i, j = np.triu_indices(DIM, 1)
    fourth_rows = []
    for state in model.states:
        fields = moment_fields(state, model.anchor, model.fit_opt, oracle["axes"],
                               chart(model.cfg, theta)[None], projection, include_tails=False)
        a = fields["a"]
        K, k4 = fields["K"], fields["k4"]
        loss = (K-true_K)**2-true_K**2
        difference = ((k4-true_k4)**2-true_k4**2).mean()
        tensor = a @ (gram@a-2*b)
        fourth_rows.append(np.array((np.diag(loss).mean(), loss[i, j].mean(), difference, tensor))/scales**2)
    return dict(fourth=np.stack(fourth_rows), physical_K=true_K, physical_k4=true_k4, physical_b=b,
                tensor_norm_sq=oracle["norm2_true"], tensor_closure=oracle["closure"])


def _generate_one(theta, index, size, stream, model, batches, gram, ids, instruments, caches,
                  projection, scales, reg, numerical, kind):
    options = reg["physical"]
    cov, amp, dc, dl = model.prepare(theta)
    cfg = dict(design=dict(replicates=size, streams=dict(phase_and_noise=[stream]),
                           component_tags=model.cfg["design"]["component_tags"]),
               evaluation=dict(thresholds={"mean_cov_abs": options["covariance_tolerance"]}))
    require(np.all(dl == 0.), "ACC–AST must leave Galactic source amplitudes fixed")
    p = paired_observations(batches, gram, ids, cov, amp, dc, dl, *instruments, theta,
                            model.direction, cfg, index, 0)
    likelihood, score, ratio, gradient, decomposition = model.scores(
        p["y"], theta, (cov, amp, dc, dl), decompose=kind != "broad")
    t = p["teacher"][:, 0]
    np.testing.assert_allclose(t[::2], score[::2], atol=options["numerical_replay_tolerance"], rtol=0.)
    require(p["min_nonforeground_eigenvalue"] > 0, "Non-positive P conditional covariance")
    shape = (size, 2)
    scored = (score[:, None] + gradient).reshape(*shape, 2)
    density = (likelihood[:, None] + ratio).reshape(*shape, 2)
    acc = gradient[1::2]*(2*(score[1::2]-t[1::2])[:, None]+gradient[1::2])
    risk = np.stack((acc, -ratio[1::2]/DIM, -ratio[::2]/DIM), axis=-1)
    fourth = _fourth(theta, cov, amp, model, caches, projection, scales)
    require(fourth["tensor_closure"] <= numerical["normalized_moment_abs"], "Tensor closure failed")
    dc_galactic = np.einsum("b,bij->ij", amp**2, gram)
    out = dict(
        theta=np.array(theta), obs=p["y"].reshape(*shape, DIM), stationary=p["components"].sum(axis=1),
        draw_hashes=p["hashes"], teacher=t.reshape(shape), base_score=score.reshape(shape),
        candidate_score=scored, base_loglike=likelihood.reshape(shape), candidate_loglike=density,
        log_ratio=ratio.reshape(*shape, 2), score_correction=gradient.reshape(*shape, 2),
        physical=risk, covariance=cov, covariance_tangent=dc[0], foreground_covariance=dc_galactic,
        covariance_closure=p["covariance_closure"], minimum_conditional_eigenvalue=p["min_nonforeground_eigenvalue"],
        teacher_replay_error=float(np.max(abs(t[::2]-score[::2]))), **fourth,
    )
    collected = {name: [] for name in HASH_KEYS}
    archive_hashes(collected, p, model.scale)
    for key in ("stationary", "observation", "foreground", "observation_scaled"):
        out[f"{key}_hashes"] = np.array(collected[key])
    if decomposition is not None:
        dense_and_b_scores = np.column_stack((score, score[:, None]+gradient))
        h = reg["physical"].get("finite_difference_steps", numerical["fd_steps"])
        fd = np.stack([(model.clean_log_likelihood(p["y"], theta+step*model.direction[0])
                        - model.clean_log_likelihood(p["y"], theta-step*model.direction[0]))/(2*step)
                       for step in h])
        require(np.max(abs(fd - dense_and_b_scores)) <= options["numerical_score_tolerance"],
                "Fixed-y finite differences on special panel failed")
        out["fixed_y_derivatives"] = fd.reshape(len(h), *shape, 3)
        out["score_decomposition"] = decomposition.reshape(*shape, 2, 3)
    require(all(np.isfinite(value).all() for value in out.values()
                if np.asarray(value).dtype.kind != "U"), "Nonfinite Development A evidence")
    return out


def _bound_evidence(root, protocol_sha256, artifacts):
    for name, recorded in artifacts.items():
        require(sha(root/name) == recorded, f"Changed finalized evidence {name}")
    receipt = read(root/"physical-receipt.json")
    require(receipt["protocol_sha256"] == protocol_sha256 and receipt["code_sha256"] == sha(Path(__file__)),
            "Protocol or physical implementation differs from the finalized receipt")
    return receipt


def _replay_original(target, model, previous, previous_path, reg, opts):
    y = previous["obs"][target, previous["valid"][target]]
    theta = previous["theta"][target]
    t = previous["teacher"][target, previous["valid"][target], 1][1::2]
    _, d, _, gradient, _ = model.scores(y, theta, model.prepare(theta))
    risk = gradient[1::2]*(2*(d[1::2]-t)[:, None]+gradient[1::2])
    p = archive(previous_path/"predictions.npz")
    b = np.flatnonzero(p["model_names"]=="B")[0]
    archived = p["score"][b, :, target, :len(y), 1].T
    err = float(np.max(abs(d[:, None]+gradient-archived)))
    require(err <= opts["numerical_replay_tolerance"], "Original target score replay failed")
    h = opts.get("finite_difference_steps", reg["numeric"]["fd_steps"])
    fd = np.stack([(model.clean_log_likelihood(y, theta+step*model.direction[0])
                    -model.clean_log_likelihood(y, theta-step*model.direction[0]))/(2*step)
                   for step in h])
    fd_error = float(np.max(abs(fd-np.column_stack((d, d[:, None]+gradient)))))
    require(fd_error <= opts["numerical_score_tolerance"], "Original target fixed-y derivatives failed")
    return {"archive_index": target, "double_seed_risk": risk.mean(axis=0).tolist(),
            "pooled": float(risk.mean()), "dominant_replicate_zero_based": int(risk.mean(axis=1).argmax()),
            "dominant_replicate_risk": float(risk.mean(axis=1).max()),
            "score_replay_abs": err, "fixed_y_difference_abs": fd_error}


def _check_unique_panels(panels, history):
    summaries = {}
    for j, key in enumerate(OBSERVATION_HASH_COLUMN):
        data = [str(x) for p in panels for x in p["draw_hashes"][:, :, j].flat]
        count = len(set(data))
        seen = history[key]
        require(count == len(data) and not set(data) & seen, f"Repeated {key} seed fixture")
        summaries[key] = dict(new_unique=count, prior_comparable=len(seen), overlap=0)
    all_standard = np.concatenate([p["draw_hashes"][:, :, :3].ravel() for p in panels])
    require(len(np.unique(all_standard)) == len(all_standard), "Cross-component normal duplicate")
    for key in ("foreground", "stationary", "observation", "observation_scaled"):
        data = [str(x) for p in panels for x in p[f"{key}_hashes"].flat]
        count = len(set(data))
        seen = history[key]
        require(count == len(data) and not set(data) & seen, f"Repeated {key} fixture")
        summaries[key] = dict(new_unique=count, prior_comparable=len(seen), overlap=0)
    return summaries


def generate_physical(root, cfg, protocol_sha256):
    """Produce Development A only. Caller must verify the committed protocol and disjoint streams."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if (root/"physical-receipt.json").exists():
        receipt = read(root/"physical-receipt.json")
        return _bound_evidence(root, protocol_sha256, receipt["artifacts_sha256"])
    marker = root/".physical-chunks"
    marker.mkdir(exist_ok=True)
    identity = {"protocol_sha256": protocol_sha256, "code_sha256": sha(Path(__file__))}
    checkpoint = marker/"identity.json"
    if checkpoint.exists():
        require(read(checkpoint)==identity, "Incompatible Development A checkpoint")
    else:
        atomic_json(checkpoint, identity)

    start = perf_counter()
    reg = read(REDO_CFG)
    opts = cfg["physical"]
    stream = cfg["streams"]["A"]
    previous_path = Path(cfg["previous_redo"])
    previous = archive(previous_path/"physical.npz")
    stage = archive(previous_path/"screen-data.npz")
    prior = archive(PARENT)
    source_inputs = dict(observation=reg["observations"])
    scale = prior["fixed_scale"]
    t0 = perf_counter()
    batches, gram, ids, kernel, basis, instruments, _, caches, source_closure = library(
        source_inputs, scale, prior["anchor_selection"])
    library_seconds = perf_counter()-t0
    np.testing.assert_array_equal(ids, prior["source_ids"])
    np.testing.assert_array_equal(ids, previous["source_ids"])
    np.testing.assert_array_equal(scale, previous["scale"])
    np.testing.assert_array_equal(basis, previous["basis"])
    sc_record = read(previous_path/"screen.json")
    require(sc_record["selected_rank"] == 64, "A expects frozen rank-64 dictionary")
    seeds = tuple(reg["streams"]["initialization"])
    direction = previous["directions"][1:2]
    expected_direction = np.zeros((1, 10))
    expected_direction[0, [0, 6]] = (1.6, -2.35)
    np.testing.assert_allclose(direction, expected_direction, atol=1e-15, rtol=0.)
    states = tuple(archive(previous_path/"weights"/f"physical-B-{s}.npz") for s in seeds)
    anchor = archive(previous_path/"weights/physical-anchor.npz")
    model = FrozenModels(reg, kernel, basis, previous["raw_basis"], scale, direction, seeds, states,
                         anchor, training_config(reg, "physical"))
    np.testing.assert_array_equal(model.templates, stage["templates_raw"][:64])
    scales = read(previous_path/"fit-scales.json")["screening"]
    ss = np.array([scales[k] for k in FOURTH])
    projection = aunit(np.random.default_rng(stream["projection"]).standard_normal((24, DIM)))
    broad, target, near, old_index, distances = _choose_centers(cfg, previous, reg)
    prior_cfg = read(HISTORY_CFG)
    loader = runpy.run_path(str(S/"run-tdcii-v191-step027.py"))
    hist = historical_hashes(archive(INITIAL_028), prior, stage, ids,
                             loader["historical_observations"](prior_cfg, scale))
    for j, key in enumerate(HASH_KEYS[:6]):
        compared = "stationary_scaled" if j == 5 else key
        hist[compared].update(previous["draw_hashes"][j].flat)
    for j, key in enumerate(HASH_KEYS[6:8]):
        hist[key].update(previous["observation_hashes"][j].flat)
    hist["stationary"].update(previous["draw_hashes"][5].flat)
    hist["observation_scaled"].update(previous["observation_scaled_hashes"].flat)
    original = _replay_original(old_index, model, previous, previous_path, reg, opts)
    del previous

    metadata = dict(source_ids=ids, coordinate_scale=scale, scale=scale, basis=basis, direction=direction,
                    projection_directions=projection, pair_labels=PAIR_LABELS, risk_labels=RISK_LABELS,
                    fourth_labels=FOURTH, draw_hash_columns=OBSERVATION_HASH_COLUMN, seeds=seeds)
    panels = []
    manifest = []
    keys = ("broad", "target", "neighbor")
    for kind, theta in zip(keys, (broad, target, near), strict=True):
        rows = []
        row_seconds = 0.
        fixture = {"broad": "physical.npz", "target": "special-target.npz",
                   "neighbor": "special-neighbors.npz"}[kind]
        path = root/fixture
        for index, point in enumerate(theta):
            file = marker/f"{kind}-{index:03d}.npz"
            receipt = file.with_suffix(".json")
            if receipt.exists():
                carried = read(receipt)
                require(sha(file)==carried["sha256"] and carried["chunk"]==[kind,index],
                        "Changed Development A checkpoint chunk")
                arrays = archive(file)
                np.testing.assert_array_equal(arrays["theta"], point)
            else:
                tick = perf_counter()
                arrays = _generate_one(point, index, opts[f"{kind}_pairs"], stream[f"{kind}_pairs"],
                                       model, batches, gram, ids, instruments, caches, projection,
                                       ss, cfg, reg["numeric"], kind)
                atomic_npz(file, **arrays)
                carried = {"chunk":[kind,index], "seed": stream[f"{kind}_pairs"],
                           "pairs":opts[f"{kind}_pairs"], "seconds":perf_counter()-tick,
                           "sha256":sha(file)}
                atomic_json(receipt, carried)
            manifest.append(carried)
            row_seconds += carried["seconds"]
            rows.append(arrays)
            if (index+1)%8==0 or index+1==len(theta):
                print(f"Development A {kind} {index+1}/{len(theta)} with {opts[f'{kind}_pairs']} pairs per center", flush=True)
        output = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
        atomic_npz(path, **output, **metadata)
        panels.append(output)
        print(f"{path.name}: {len(theta)} centers, {row_seconds:.1f} accumulated center compute seconds.", flush=True)

    overlaps = _check_unique_panels(panels, hist)
    named = {kind: panel for kind,panel in zip(keys, panels, strict=True)}
    for kind in ("target","neighbor"):
        q = named[kind]["physical"][..., 0].mean(axis=2)
        half = q.shape[1]//2
        result = named[kind]
        pp = q.argmax(axis=1)
        info = {"mean_by_center": q.mean(axis=1).tolist(), "max_by_center": q.max(axis=1).tolist(),
                "mean_by_seed": result["physical"][..., 0].mean(axis=1).tolist(),
                "first_second_half": [q[:,x].mean(axis=1).tolist()
                                      for x in (slice(None, half), slice(half,None))],
                "largest_row_zero_based": pp.tolist(),
                "teacher_on_largest_row": result["teacher"][np.arange(len(q)), pp, 1].tolist(),
                "dense_score_on_largest_row": result["base_score"][np.arange(len(q)), pp, 1].tolist(),
                "B_score_on_largest_row": result["candidate_score"][np.arange(len(q)), pp, 1].tolist()}
        named[kind] = info
    special = {"original": original, "fresh_same_center": named["target"], "fresh_neighbors": named["neighbor"],
               "used_in_broad_mean": False,
               "paired_score_parts": ["conditional head", "whitened observation", "whitened directions"]}
    atomic_json(root/"special-receipt.json", special)
    atomic_json(root/"physical-chunk-receipt.json", {"chunks":manifest, **identity})
    files = ("physical.npz", "special-target.npz", "special-neighbors.npz", "special-receipt.json",
             "physical-chunk-receipt.json")
    seconds = {kind:float(sum(i["seconds"] for i in manifest if i["chunk"][0]==kind)) for kind in keys}
    receipt = {"stage":"development-A", **identity, "artifacts_sha256":{f:sha(root/f) for f in files},
               "panel_sha256":sha(root/"physical.npz"), "center_counts":[len(broad),len(target),len(near)],
               "pairs_per_center":[opts[f"{kind}_pairs"] for kind in keys],
               "source_count":len(ids), "ordered_source_sha256":_array_hash(ids,"<i8"),
               "closure": {"source": source_closure[0], "gram":source_closure[1],
                           "covariance":max(float(p["covariance_closure"].max()) for p in panels),
                           "tensor":max(float(p["tensor_closure"].max()) for p in panels),
                           "teacher_replay":max(float(p["teacher_replay_error"].max()) for p in panels)},
               "parameter_history":distances, "duplicate_checks":overlaps,
               "library_seconds":library_seconds, "run_seconds":perf_counter()-start,
               "center_compute_seconds":seconds, "platform":platform.platform(), "numpy":np.__version__,
               "peak_rss_gib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**30 if sys.platform=="darwin" else 2**20),
               "reserved_streams_opened":False, "development_B_generated":False, "formal_029_generated":False,
               "step03_generated":False}
    atomic_json(root/"physical-receipt.json", receipt)
    return receipt
