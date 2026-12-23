"""Independently replay the physical archives used by v1.9.1 Item 04."""

from hashlib import sha256
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from scipy.linalg import cho_solve
from scipy.spatial import cKDTree

from tdcii_budget_data import DIM, R, S, archive, library, read, require, sha
from tdcii_item04_grid import independent_density
from tdcii_risk_b_physical import _historical
from tdcii_risk_physical import HISTORY_CFG, OBSERVATION_HASH_COLUMN, PARENT


ROLES = ("risk", "probe", "lc3")
NOISE = ("acc", "oms", "sgwb")
LATENT = (*NOISE, "P_phase", "G_coeff")
OUTPUT_HASH_FIELDS = {
    "foreground": 2,
    "stationary": 1,
    "observation": 2,
    "observation_scaled": 2,
}


def fingerprint(row, dtype="<f8"):
    return sha256(np.ascontiguousarray(row, dtype=dtype).tobytes()).hexdigest()


def compare(actual, recorded, tol, what):
    a, b = np.asarray(actual), np.asarray(recorded)
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), f"Invalid {what}")
    gap = float(np.max(abs(a - b)))
    require(gap <= tol, f"{what} replay max {gap:.6g} exceeds {tol:.6g}")
    return gap


def protocol_layout(cfg, role):
    """Recompute roles, sizes, ordered center coordinates and whole-chunk indices."""
    require(role in ROLES, f"Unknown physical role {role}")
    if role == "risk":
        specification = cfg["risk_strata"]
        c = [row["centers"] for row in specification]
        require(c == [512, 256, 256, 256], "Risk stratum centers changed")
        theta = []
        for lane, row in enumerate(specification):
            bound = np.asarray(row["physical_bounds"])
            nonce = [cfg["root_stream"], 1, lane, 1]
            require(row["center_namespace"] == nonce, "Risk center stream order changed")
            rng = np.random.Generator(np.random.PCG64(nonce))
            theta.append(bound[:, 0] + np.ptp(bound, axis=1) * rng.uniform(size=(c[lane], 10)))
        theta = np.vstack(theta)
        r = k = cfg["risk"]["pairs"]
        namespaces = [spec["pair_namespace"] for spec in specification]
        require(namespaces == [cfg["streams"][f"risk_pairs_{i}"] for i in range(4)],
                "Risk pair namespace mapping")
    else:
        theta = np.asarray(cfg["anchors"]["theta"])
        c = [1] * 4
        r, k = (1, 1) if role == "probe" else (cfg["lc3"]["pairs"], cfg["lc3"]["chunk_size"])
        namespaces = [cfg["streams"][f"{role}_pairs"]] * 4
    require(len(theta) == sum(c) and theta.shape == (sum(c), 10), f"Unknown {role} coordinate shape")
    require(r > 0 and k > 0 and r % k == 0, f"Invalid {role} chunk divisibility")
    lanes = np.repeat(np.arange(4), c)
    local = np.concatenate([np.arange(q) for q in c]) if role == "risk" else np.arange(4)
    return theta, lanes, local, np.asarray(namespaces, dtype=np.uint64), r, k


def _historical_sets(cfg, paths, ids, scale):
    """Load prior fingerprints by registered role, with old scale conventions preserved."""
    parent = archive(PARENT)
    redo = Path(cfg["previous_redo"])
    redo_data, redo_screen = archive(redo / "physical.npz"), archive(redo / "screen-data.npz")
    loader = runpy.run_path(str(S / "run-tdcii-v191-step027.py"))
    seen, _, dev, _ = _historical(Path(cfg["development_a"]), redo_data, parent, redo_screen,
                                  ids, scale, read(HISTORY_CFG), loader)
    older = [*paths, R / "v191-step024/pilot.npz"]
    coordinates = [parent["theta"], redo_data["theta"], dev]
    for path in older:
        with np.load(path, allow_pickle=False) as data:
            coordinates.append(data["theta"])
            if "draw_hashes" in data.files:
                latent = data["draw_hashes"]
                require(latent.shape[-1] == 6, f"Historical latent roles changed: {path}")
                for i, key in enumerate(OBSERVATION_HASH_COLUMN):
                    seen[key].update(latent[..., i].ravel())
            for key in OUTPUT_HASH_FIELDS:
                if f"{key}_hashes" in data.files:
                    seen[key].update(data[f"{key}_hashes"].ravel())
    for path in cfg["history"]["legacy_observation_archives"]:
        with np.load(path, allow_pickle=False) as data:
            for key in data.files:
                if key == "observation_hash" or key.endswith("/observation_hash"):
                    seen["observation_scaled"].update(data[key].ravel())
    return seen, np.vstack(coordinates)


def _validate_archive(root, role, cfg, protocol, model, source_ids, seen_theta):
    theta, lanes, local, namespaces, r, k = protocol_layout(cfg, role)
    n = len(theta)
    path = root / f"{role}-physical.npz"
    receipt = read(root / f"{role}-physical-receipt.json")
    chunks = root / f"{role}-physical-chunks.json"
    manifest = read(chunks)
    wanted = dict(protocol_sha256=protocol, role=role, centers=n, pairs_per_center=r, chunk_size=k,
                  actual_pairs=n*r, source_count=cfg["physical"]["source_count"],
                  panel_sha256=sha(path), manifest_sha256=sha(chunks))
    require(all(receipt.get(key) == expected for key, expected in wanted.items())
            and manifest["protocol_sha256"] == protocol, f"Wrong {role} physical receipt")
    data = archive(path)
    for key, expected in (("theta", theta), ("stratum_index", lanes), ("center_local", local),
                          ("pair_namespaces", namespaces), ("source_ids", source_ids),
                          ("directions", np.asarray(cfg["directions"])[:3]),
                          ("seeds", cfg["physical"]["seed_order"]), ("scale", model.parent["scale"])):
        np.testing.assert_array_equal(data[key], expected, err_msg=f"{role} {key}")
    numbers = dict(
        obs=(n, r, 2, DIM), stationary=(n, r, DIM), covariance=(n, DIM, DIM),
        covariance_tangent=(n, DIM, DIM), foreground_covariance=(n, DIM, DIM),
        covariance_closure=(n,), minimum_conditional_eigenvalue=(n,),
        base_loglike=(n, r, 2), candidate_loglike=(n, r, 2, 2),
        direction_teacher=(n, r, 2, 3), direction_base_score=(n, r, 2, 3),
        direction_candidate_score=(n, r, 2, 2, 3), physical=(n, r, 2, 3))
    for key, shape in numbers.items():
        require(data[key].shape == shape and np.isfinite(data[key]).all(), f"Invalid {role}/{key}")
    for key, multiplicity in OUTPUT_HASH_FIELDS.items():
        require(data[f"{key}_hashes"].shape == (n, r*multiplicity), f"Invalid {role}/{key} hash count")
    require(data["draw_hashes"].shape == (n, r, 6), f"Invalid {role} latent receipt")
    options = cfg["physical"]
    require((data["minimum_conditional_eigenvalue"] > 0).all()
            and (data["covariance_closure"] <= options["covariance_tolerance"]).all(),
            f"Failed {role} positive covariance or moment closure")
    theta_distance = None
    if role == "risk":
        widths = np.ptp(cfg["prior_bounds"], axis=1)
        scaled = theta/widths
        history_gap = float(cKDTree(seen_theta/widths).query(scaled, p=np.inf)[0].min())
        internal_gap = float(cKDTree(scaled).query(scaled, p=np.inf, k=2)[0][:, 1].min())
        require(min(history_gap, internal_gap) > options["near_duplicate_prior_fraction"],
                "Physical risk center overlaps earlier or current panel")
        theta_distance = dict(nearest_historical=history_gap, nearest_other=internal_gap)
    expected = [(i, int(local[i])*(r//k) + j//k, j, j+k, int(namespaces[lanes[i]]))
                for i in range(n) for j in range(0, r, k)]
    order = ("center", "chunk", "start", "stop", "pair_namespace")
    require(len(expected) == len(manifest["chunks"]), f"Missing {role} manifest entries")
    require(all(len(row["sha256"]) == 64 and np.isfinite(row["seconds"]) and row["seconds"] >= 0
                for row in manifest["chunks"]), f"Invalid {role} chunk digest or duration")
    require([tuple(row[key] for key in order) for row in manifest["chunks"]] == expected,
            f"Wrong {role} manifest entry or repeated conditional stream")
    chunk_dir = root / f".{role}-chunks"
    checked = 0
    if chunk_dir.is_dir():
        require(len(list(chunk_dir.glob("*.npz"))) == len(expected), f"Extra or missing {role} chunk")
        fixed = {"theta", "covariance", "covariance_tangent", "foreground_covariance",
                 "covariance_closure", "minimum_conditional_eigenvalue"}
        for record in manifest["chunks"]:
            i, _, j, end, _ = (record[key] for key in order)
            child = chunk_dir / f"{i:04d}-{j:05d}.npz"
            require(sha(child) == record["sha256"], f"Altered {role} checkpoint {i}/{j}")
            with np.load(child, allow_pickle=False) as arrays:
                for key in arrays.files:
                    if key in fixed:
                        actual = data[key][i]
                    else:
                        m = OUTPUT_HASH_FIELDS[key[:-7]] if key.endswith("_hashes") and key != "draw_hashes" else 1
                        actual = data[key][i, j*m:end*m]
                    np.testing.assert_array_equal(actual, arrays[key], err_msg=f"{role} chunk {i}/{j} {key}")
            checked += 1
    return data, dict(centers=n, pairs=n*r, pairs_per_center=r, chunk_size=k,
                      manifest_entries=len(expected), raw_chunks_replayed=checked,
                      center_distance=theta_distance, payload_sha256=wanted["panel_sha256"],
                      minimum_conditional_eigenvalue=float(data["minimum_conditional_eigenvalue"].min()),
                      max_reported_covariance_closure=float(data["covariance_closure"].max()))


def _record_hashes(data, seen):
    """Require uniqueness and independently hash every archived observation and stationary vector."""
    values = data["draw_hashes"]
    normal_history = set().union(*(seen[key] for key in OBSERVATION_HASH_COLUMN[:3]))
    all_normals = set(values[..., :3].ravel())
    require(len(all_normals) == values[..., :3].size and not all_normals & normal_history,
            "Instrument/background latent hashes repeat across components or roles")
    current = {key: values[..., j] for j, key in enumerate(OBSERVATION_HASH_COLUMN)}
    current.update({key: data[f"{key}_hashes"] for key in OUTPUT_HASH_FIELDS})
    counts = {}
    for key, rows in current.items():
        distinct = set(rows.ravel())
        require(len(distinct) == rows.size and not distinct & seen[key], f"{key} hashes overlap")
        counts[key] = dict(independent_rows=rows.size, history_size=len(seen[key]), overlap=0)
        seen[key].update(distinct)
    y, noise = data["obs"].reshape(-1, DIM), data["stationary"].reshape(-1, DIM)
    scale = data["scale"]
    for key, rows in (("observation_scaled", y), ("observation", y*scale), ("stationary", noise*scale),
                      ("stationary_scaled", noise)):
        np.testing.assert_array_equal([fingerprint(x) for x in rows], current[key].ravel(), err_msg=key)
    return dict(unique_fingerprints=counts, joint_normal_fingerprints=len(all_normals),
                recomputed_observation_hashes=2*len(y), recomputed_noise_hashes=2*len(noise))


def _components(covariance, foreground, theta, controls):
    """Build the frozen simulator's three stationary covariance roots independently."""
    net = covariance - foreground
    net = (net + net.T)/2
    acc = theta[0]**2 * controls[0]
    oms = theta[1]**2 * controls[1]
    roots = []
    for part in (acc, oms, net - acc - oms):
        part = (part + part.T)/2
        try:
            root = np.linalg.cholesky(part)
        except np.linalg.LinAlgError:
            values, vectors = np.linalg.eigh(part)
            allowance = 128*np.finfo(float).eps*max(np.max(abs(net)), np.max(abs(values)))
            require(values[0] >= -allowance, "Replayed stationary component is indefinite")
            root = vectors*np.sqrt(np.maximum(values, 0.))
        roots.append(root)
    return net, roots


def _source_sentinels(data, model, cfg, library_parts, sentinels, chunk_size):
    """Replay the complete sorted source quadratures on registered first/last pairs."""
    batches, gram, ids, controls = library_parts
    order = np.argsort(ids, kind="stable")
    tags = cfg["physical"]["source_and_component_tags"]
    tol = cfg["physical"]["numerical_replay_tolerance"]
    n_rep = data["obs"].shape[1]
    errors = dict(resynthesized_observations=0., shared_stationary=0., p_joint_score=0., source_covariance=0.)
    tested = []
    for i, state in sentinels.items():
        c, fg = data["covariance"][i], data["foreground_covariance"][i]
        theta = data["theta"][i]
        lanes, loc = data["stratum_index"][i], int(data["center_local"][i])
        ns = int(data["pair_namespaces"][lanes])
        modeled_foreground = np.einsum("b,bij->ij", state["amp"]**2, gram)
        errors["source_covariance"] = max(errors["source_covariance"],
            compare(modeled_foreground, fg, cfg["physical"]["covariance_tolerance"], "Source covariance"))
        net, roots = _components(c, fg, theta, controls)
        lower = np.linalg.cholesky(net)
        tangent = state["tangent"] - state["fg_tangent"]
        for rep in sorted({0, n_rep-1}):
            chunk = loc * (n_rep//chunk_size) + rep//chunk_size
            raw = [_draw(ns, chunk, rep % chunk_size, tags[role], role, len(ids)) for role in LATENT]
            np.testing.assert_array_equal([fingerprint(v) for v in raw], data["draw_hashes"][i, rep, :5])
            noise = np.einsum("cij,cj->ci", roots, np.asarray(raw[:3])).sum(axis=0)
            phase = np.empty(len(ids), dtype=np.complex128)
            phase[order] = np.cos(raw[3]) + 1j*np.sin(raw[3])
            q = np.empty_like(raw[4])
            q[order] = raw[4]
            fg_g = np.zeros(DIM)
            fg_p = np.zeros(DIM)
            df_p = np.zeros((3, DIM))
            start = 0
            for band, support, a, b in batches:
                stop = start + len(a)
                batch = slice(start, stop)
                p = state["amp"][band]*(phase[batch].real @ a + phase[batch].imag @ b)
                g = state["amp"][band]*(q[batch, 0] @ a + q[batch, 1] @ b)
                fg_g[support] += g
                fg_p[support] += p
                df_p[:, support] += state["log_amp"][:, band, None]*p
                start = stop
            errors["resynthesized_observations"] = max(errors["resynthesized_observations"], compare(
                noise + np.stack((fg_g, fg_p)), data["obs"][i, rep], tol, "Direct signed G/P quadrature"))
            archived_noise = data["stationary"][i, rep]
            errors["shared_stationary"] = max(errors["shared_stationary"],
                compare(noise, archived_noise, tol, "Shared ACC/OMS/SGWB replay"))
            score = model.reference_score(archived_noise[None], net, tangent)[0]
            score += df_p @ cho_solve((lower, True), archived_noise)
            errors["p_joint_score"] = max(errors["p_joint_score"], compare(
                score, data["direction_teacher"][i, rep, 1], 1e-8, "Source P joint direction score"))
            tested.append([int(i), int(rep)])
    return dict(replayed_center_pair_indices=tested, raw_latent_hashes=5*len(tested), **errors)


def _draw(ns, chunk, idx, tag, role, source_count):
    stream = np.random.Generator(np.random.PCG64([ns, chunk, idx, tag]))
    if role in NOISE:
        return stream.standard_normal(DIM)
    if role == "P_phase":
        return stream.uniform(0, 2*np.pi, source_count)
    return stream.standard_normal((source_count, 2))/np.sqrt(2)


def _normal_streams(cfg, data, chunk_size):
    j = data["obs"].shape[1]
    k = chunk_size
    tags = cfg["physical"]["source_and_component_tags"]
    for i, lane in enumerate(data["stratum_index"]):
        namespace = int(data["pair_namespaces"][lane])
        loc = int(data["center_local"][i])
        for repeat in range(j):
            chunk = loc*(j//k) + repeat//k
            obs = data["draw_hashes"][i, repeat, :3]
            actual = [fingerprint(_draw(namespace, chunk, repeat%k, tags[role], role, 0)) for role in NOISE]
            require((obs == actual).all(), f"Normal draw did not replay at center {i}, pair {repeat}")
    return int(data["obs"].shape[0] * j * len(NOISE))


def _candidate_values(cfg, data, model, edges):
    """Check independently accumulated covariance, density and all required scores."""
    tol = cfg["physical"]["numerical_replay_tolerance"]
    source_tol = cfg["physical"]["covariance_tolerance"]
    maxima = dict(covariance=0., foreground_covariance=0., covariance_tangent=0.,
                  base_loglike=0., candidate_loglike=0., direction_base_score=0.,
                  direction_candidate_score=0., G_teacher=0.)
    saved = {}
    for i, (theta, paired) in enumerate(zip(data["theta"], data["obs"], strict=True)):
        state = model.center(theta, paired.reshape(-1, DIM), data["directions"])
        if i in edges:
            saved[i] = state
        for key, actual in (
            ("covariance", state["cov"]), ("foreground_covariance", state["fg"]),
            ("covariance_tangent", state["tangent"][1]), ("base_loglike", state["ell"]),
            ("candidate_loglike", state["densities"]), ("direction_base_score", state["base_score"]),
            ("direction_candidate_score", state["scores"]),
        ):
            target = data[key][i]
            lim = source_tol if key in ("covariance", "foreground_covariance") else tol
            maxima[key] = max(maxima[key], compare(actual.reshape(target.shape), target, lim, key))
        maxima["G_teacher"] = max(maxima["G_teacher"], compare(
            state["base_score"][::2], data["direction_teacher"][i, :, 0], tol, "Gaussian exact teacher"))
        if (i+1) % 128 == 0:
            print(f"Item 04 independent physical algebra {i+1}/{len(data['theta'])} centers", flush=True)
    return maxima, saved


def audit_physical(root, cfg, protocol_sha256, histories, roles=("risk",)):
    """Verify completed roles without drawing any additional confirmation observations.

    Replays registered coordinates and latent draws solely for archived rows.
    A failure or absent downstream role cannot open another generator.
    """
    start = perf_counter()
    root = Path(root)
    roles = tuple(roles)
    require(roles in tuple(ROLES[:i] for i in range(1, 4)), "Physical verification follows receipt order")
    model = independent_density()
    prior = read(Path(cfg["previous_config"]))
    parent = archive(PARENT)
    batches, gram, ids, _, basis, controls, *_ = library(
        {"observation":prior["observations"]}, model.parent["scale"], parent["anchor_selection"])
    np.testing.assert_array_equal(ids, parent["source_ids"])
    np.testing.assert_array_equal(basis, model.basis)
    source_count = cfg["physical"]["source_count"]
    require(len(ids) == source_count and np.unique(ids).size == source_count, "Unregistered source support")
    history, earlier_theta = _historical_sets(cfg, tuple(histories), ids, model.parent["scale"])
    response = (batches, gram, ids, controls)
    outcome = {}
    for role in roles:
        tick = perf_counter()
        data, header = _validate_archive(root, role, cfg, protocol_sha256, model, ids, earlier_theta)
        custody = _record_hashes(data, history)
        normal_count = _normal_streams(cfg, data, header["chunk_size"])
        edges = set()
        for lane in range(4):
            rows = np.flatnonzero(data["stratum_index"] == lane)
            require(len(rows) > 0, f"Missing {role} sentinel stratum {lane}")
            edges.update((rows[0], rows[-1]))
        values, saved = _candidate_values(cfg, data, model, edges)
        direct = _source_sentinels(data, model, cfg, response, saved, header["chunk_size"])
        outcome[role] = dict(header=header, custody=custody, independent_normal_stream_hashes=normal_count,
                             likelihood_and_score_replay=values, source_replay=direct,
                             elapsed_seconds=perf_counter()-tick)
    return dict(passed=True, source_ids_sha256=fingerprint(ids, "<i8"), roles=outcome,
                elapsed_seconds=perf_counter()-start)
