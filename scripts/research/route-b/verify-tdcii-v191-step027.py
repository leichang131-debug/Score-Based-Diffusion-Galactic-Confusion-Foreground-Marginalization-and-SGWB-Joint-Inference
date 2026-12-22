#!/usr/bin/env python3
"""Independently audit the archived, development-only 02.7 parameter panel."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np


CONFIG = Path("configs/research/route-b/tdcii-v191-step027.json")
RESULTS = Path("results/research/route-b")
SCRIPTS = Path(__file__).resolve().parent
PAUSES = {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True}


def require(condition, message):
    if not np.all(condition):
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def arrays(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def array_digest(x, dtype="<f8"):
    return hashlib.sha256(np.ascontiguousarray(x, dtype=dtype).tobytes()).hexdigest()


def close(observed, expected, label, *, atol=1e-13, rtol=1e-10):
    np.testing.assert_allclose(observed, expected, rtol=rtol, atol=atol,
                               equal_nan=False, err_msg=label)


def bind_inputs(cfg, receipt):
    rev = receipt["protocol_commit"]
    require(subprocess.check_output(["git", "show", f"{rev}:{CONFIG}"]) == CONFIG.read_bytes(),
            "The registration does not match the frozen Git object")
    require(subprocess.run(["git", "merge-base", "--is-ancestor", cfg["base_revision"], rev],
                           check=False).returncode == 0, "Registration has incorrect lineage")
    require(receipt["protocol_sha256"] == digest(CONFIG), "Protocol SHA-256")
    for path, sha in cfg["pinned_sha256"].items():
        require(digest(path) == sha, f"Input SHA-256 mismatch: {path}")
    code_names = ("run-tdcii-v191-step027.py", "tdcii_domain_pairs.py",
                  "tdcii_domain_design.py", Path(__file__).name)
    current = {}
    for name in code_names:
        path = SCRIPTS / name
        if not path.is_file():
            path = Path("scripts/research/route-b") / name
        current[name] = digest(path)
    declared = receipt["code_sha256"]
    require(set(declared) == set(code_names[:3]), "Missing executed source hashes")
    files = ("p66-tdcii-lc56/physical.json", "p66-tdcii-lc57/physical/cohort/physical.json")
    for path in (RESULTS / name for name in files):
        base = subprocess.check_output(["git", "show", f'{cfg["base_revision"]}:{path}'])
        require(base == path.read_bytes(), f"Auxiliary historical receipt drift: {path}")
    for name, sha in declared.items():
        require(Path(name).name == name, f"Unexpected code path: {name}")
        path = SCRIPTS / name
        if not path.is_file():
            path = Path("scripts/research/route-b") / name
        require(digest(path) == sha, f"Code SHA-256 mismatch: {name}")
    require(read(RESULTS / "v191-step026/verification.json")["disposition"] ==
            {"step026_complete": True, "step027_development": True, "formal_step03": False},
            "Ancillary 02.6 admission")
    require(receipt["sampling"] == cfg["sampling"] == PAUSES, "Sampling pause")
    d = cfg["design"]
    streams = [*d["streams"]["centers"], *d["streams"]["phase_and_noise"]]
    require(len(set(streams)) == 6 and set(streams).isdisjoint(d["reserved"])
            and d["reserved"] == [2612691904, 2612691905], "Stream separation")
    require(len(set(d["component_tags"].values())) == 5, "Component separation")
    require(cfg["evaluation"]["threads"] == 1, "Registered thread count")
    require(receipt["held_streams_opened"] is False, "The formal or follow-up stream was opened")
    return current


def reconstruct_centers(cfg, data):
    d = cfg["design"]
    low, high = np.asarray(d["bounds"]).T
    width = high - low
    np.testing.assert_array_equal(d["bounds"],
                                  read("configs/research/route-b/tdcii-v19-step02.json")["design"]["bounds_code"])
    np.testing.assert_array_equal(d["parameter_order"],
                                  read(RESULTS / "p66-tdcii-lc59/plan.json")["prior"]["parameter_order"])
    require(d["splits"] == ["train", "tune", "development_holdout"], "Split names")
    require(d["counts"] == [2, 1, 2] and d["base_quantiles"] == [.15, .85], "Layer design")
    anchor = np.asarray(d["galactic_anchor"])[4:6]
    direction = np.asarray(d["galactic_direction"])
    face_split = []
    cursor = 0
    cover = []
    for lid, spec in enumerate(d["layers"]):
        q = np.array([d["base_quantiles"]] * 10)
        for key, values in spec.get("q_ranges", {}).items():
            q[int(key)] = values
        ranges = low[:, None] + width[:, None] * q
        for key, values in spec.get("code_ranges", {}).items():
            ranges[int(key)] = values
        counts = spec.get("counts", d["counts"])
        face_offset = 0
        for split, count in enumerate(counts):
            indices = slice(cursor, cursor + count)
            cursor += count
            unit = np.random.Generator(np.random.PCG64([d["streams"]["centers"][split], lid])).random((count, 10))
            expected = ranges[:, 0] + (ranges[:, 1] - ranges[:, 0]) * unit
            faces = np.empty(0, dtype=int)
            if "galactic_side" in spec:
                a, b = d["galactic_step"]
                expected[:, 4:6] = anchor + spec["galactic_side"] * (a + (b-a)*unit[:, 4:5]) * direction
            if spec["name"] == "prior_faces":
                faces = (face_offset + np.arange(count)) % 20
                expected[np.arange(count), faces//2] = np.asarray(d["bounds"])[faces//2, faces%2]
                face_split.append(faces)
            face_offset += count
            observed = data["theta"][indices]
            np.testing.assert_array_equal(data["layer"][indices], np.full(count, lid))
            np.testing.assert_array_equal(data["split"][indices], np.full(count, split))
            close(observed, expected, f"Frozen design: {spec['name']}, {d['splits'][split]}",
                  rtol=0, atol=4e-15)
            require((observed >= low) & (observed <= high),
                    f"Strict in-prior coverage: {spec['name']}, {d['splits'][split]}")
            quantile = (observed-low)/width
            cover.append({
                "name": spec["name"], "layer_id": lid, "split": d["splits"][split],
                "split_id": split, "count": count, "expected_count": count,
                "membership_count": count, "coverage_pass": True,
                "assigned_weight": spec["weight"], "center_weight": spec["weight"]/count,
                "minimum": observed.min(axis=0).tolist(), "maximum": observed.max(axis=0).tolist(),
                "q_min": quantile.min(axis=0).tolist(), "q_max": quantile.max(axis=0).tolist(),
                "face_ids": faces.tolist(),
            })
    require(cursor == len(data["theta"]) and cursor == 110, "Registered center total")
    np.testing.assert_array_equal(np.bincount(data["split"]), [38, 24, 48])
    for indices in (face_split[2], np.concatenate(face_split[:2])):
        np.testing.assert_array_equal(np.sort(indices), np.arange(20))
    close(sum(x["weight"] for x in d["layers"]), 1., "Layer weight total")
    expected_vectors = np.vstack((read(RESULTS / "p66-tdcii-lc58-prep/confirmation-plan.json")["directions"],
                                  np.diag(width)))
    np.testing.assert_array_equal(data["directions"], expected_vectors)
    with np.load(RESULTS / "v191-step026/panel.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(data["white_directions"], f["directions"])
    return cover


def historical(cfg, data):
    d = cfg["design"]
    original = read("configs/research/route-b/tdcii-v191-step024.json")
    p24 = original["design"]["historical_theta_archives"]
    require(set(p24) <= set(d["historical_theta_archives"]), "Historically excluded centers drift")
    historical_rows = []
    for path in d["historical_theta_archives"]:
        with np.load(path, allow_pickle=False) as f:
            historical_rows.append(f["theta"].reshape(-1, 10))
    for path in d["historical_checkpoints"]:
        with np.load(path, allow_pickle=False) as f:
            historical_rows.append(f["draws"].reshape(-1, 10))
    cases = {
        "v19-step02/cumulants.npz": ("dev_centers", "evaluation_centers"),
        "v191-step024/pilot.npz": ("theta",),
        "v191-step025/panel.npz": ("centers",),
        "v191-step026/panel.npz": ("centers", "train_curves"),
        "p66-tdcii-lc58-lc4/lc4/lc4-grids.npz": None,
    }
    for path, keys in cases.items():
        with np.load(RESULTS / path, allow_pickle=False) as f:
            historical_rows.extend(f[k].reshape(-1, 10) for k in keys or f.files if keys or k.endswith("/theta"))
    reference = np.unique(np.concatenate(historical_rows), axis=0)

    width = np.ptp(d["bounds"], axis=1)
    theta = data["theta"]
    between = np.max(np.abs(theta[None, :, :] - theta[:, None, :])/width, axis=-1)
    np.fill_diagonal(between, np.inf)
    prior_history = [np.max(np.abs(reference - row)/width, axis=1).min() for row in theta]
    minima = float(np.min(between)), float(np.min(prior_history))
    require(np.asarray(minima) > 1e-10, "A new theta duplicates a historical theta or another split")

    folder = RESULTS / "p66-tdcii-lc57/physical/cohort"
    with np.load(folder / "train.npz", allow_pickle=False) as f:
        index = np.unique(f["center"])
    with np.load(folder / "reference.npz", allow_pickle=False) as f:
        training = f["theta"][index]
    require(training.shape == (40, 10), "40 historical training centers")
    scaled = (training[None, :, :] - theta[:, None, :])/width
    distance = np.min(np.sqrt(np.sum(scaled**2, axis=-1)), axis=1)
    close(data["nearest_training_L2"], distance, "Normalized L2 distance to original training centers")
    excursion = (theta < training.min(axis=0)) | (theta > training.max(axis=0))
    np.testing.assert_array_equal(data["train_box_excursion"], excursion)
    return {"historical_unique_parameters": len(reference), "min_to_history": minima[1],
            "min_between_new": minima[0], "training_centers": len(training)}


def expected_membership(theta, cfg):
    """Check physical overlaps independently of rows' generating layer assignments."""
    d = cfg["design"]
    rear = theta[:, 9]
    acc = theta[:, 0] <= 3
    ast = (theta[:, 6] >= -10.25) & (theta[:, 7] <= -.4)
    cols = {}
    for peak in d["peak_splits"]:
        label = str(int(round(abs(peak)*100)))
        eta = rear - peak
        slack = 2e-14
        cols["peak_" + label + "_below"] = (-.025-slack <= eta) & (eta <= -.010+slack)
        cols["peak_" + label + "_above"] = (.010-slack <= eta) & (eta <= .025+slack)
    low, high = np.asarray(d["bounds"]).T
    q = (theta-low)/(high-low)
    cols["interior"] = ((q >= .15-2e-14) & (q <= .85+2e-14)).all(axis=1)
    cols["prior_faces"] = np.any((theta == low) | (theta == high), axis=1)
    for spec in d["layers"]:
        name = spec["name"]
        if name in cols:
            continue
        if "galactic_side" in spec:
            z = ((theta[:, 4:6]-np.asarray(d["galactic_anchor"])[4:6]) /
                 (spec["galactic_side"]*np.asarray(d["galactic_direction"])))
            lo, hi = d["galactic_step"]
            cols[name] = ((z[:, 0] >= lo) & (z[:, 0] <= hi)
                          & (np.abs(z[:, 0]-z[:, 1]) <= 2e-14))
        else:
            predicates = []
            for key, (a, b) in spec.get("q_ranges", {}).items():
                x = q[:, int(key)]
                predicates.append((x >= a-1e-12) & (x <= b+1e-12))
            for key, (a, b) in spec.get("code_ranges", {}).items():
                x = theta[:, int(key)]
                predicates.append((x >= a-1e-12) & (x <= b+1e-12))
            cols[name] = np.logical_and.reduce(predicates)
    return np.stack([cols[x["name"]] for x in d["layers"]], axis=1), np.column_stack((acc, ast, acc & ast))


def valid_nodes(theta, direction, h, low, high):
    """Derive derivative weights from the polynomial moment equations."""
    for code, offsets in enumerate(([-1., 1.], [0., 1., 2.], [0., -1., -2.])):
        offsets = np.asarray(offsets)
        nodes = theta + (offsets*h)[:, None] * direction
        if np.any(nodes < low) or np.any(nodes > high) or len(np.unique(nodes, axis=0)) != len(offsets):
            continue
        moments = offsets[None]**np.arange(len(offsets))[:, None]
        target = np.zeros(len(offsets))
        target[1] = 1.
        return code, offsets, np.linalg.solve(moments, target)/h
    return -1, np.empty(0), np.empty(0)


def finite_differences(cfg, data):
    e = cfg["evaluation"]["thresholds"]
    low, high = np.asarray(cfg["design"]["bounds"]).T
    model_valid = data["model_valid"]
    valid = np.zeros_like(data["fd_valid"], dtype=bool)
    node_valid = np.zeros_like(data["fd_node_valid"], dtype=bool)
    score = np.zeros_like(data["fd_loglike"][..., 0, :])
    for row, theta in enumerate(data["theta"]):
        for j, direction in enumerate(data["directions"]):
            for k, h in enumerate(e["steps"]):
                code, offsets, coeff = valid_nodes(theta, direction, h, low, high)
                prefix = (row, j, k)
                length = len(offsets)
                require(data["fd_stencil"][prefix] == code, f"Strict stencil form {prefix}")
                require(data["fd_node_count"][prefix] == length, f"Stencil count {prefix}")
                np.testing.assert_array_equal(data["fd_offsets"][prefix][:length], offsets)
                np.testing.assert_array_equal(data["fd_offsets"][prefix][length:], 0.)
                close(data["fd_coefficients"][prefix][:length], coeff, f"Stencil coefficients {prefix}",
                      atol=2e-11, rtol=0)
                np.testing.assert_array_equal(data["fd_coefficients"][prefix][length:], 0.)
                delta = data["fd_delta"][row, :, j, k]
                node_values = data["fd_loglike"][row, :, j, k]
                np.testing.assert_array_equal(delta[:, length:], 0.)
                np.testing.assert_array_equal(node_values[:, length:, :], 0.)
                if length == 0:
                    continue
                require(delta[:, :length] >= 0., f"Nonnegative node amplitude {prefix}")
                require(delta[0, :length] == 0., f"D node amplitude {prefix}")
                cap = cfg["design"]["delta_cap"]
                where = data["fd_valid"][row, :, j, k]
                valid[row, :, j, k] = model_valid[row] & np.all(delta[:, :length] < cap, axis=1)
                require(delta[2, :length] <= delta[1, :length] + 1e-12, f"E1 mass does not exceed E {prefix}")
                nodes_under_cap = delta[:, :length] < cap
                node_valid[row, :, j, k, :length] = nodes_under_cap
                np.testing.assert_array_equal(node_values[:, :length, :][~nodes_under_cap], 0.)
                if offsets[0] == 0:
                    close(node_values[:, 0][model_valid[row]],
                          data["loglike"][row][model_valid[row]], f"One-sided center reuses fixed y {prefix}",
                          atol=5e-11, rtol=0)
                values = node_values[where, :length, :]
                # Subtract a common raw log density before applying the zero-sum weights.
                score[row, where, j, k] = np.einsum("j,mjq->mq", coeff, values-values[:, :1])
    np.testing.assert_array_equal(valid, data["fd_valid"])
    np.testing.assert_array_equal(node_valid, data["fd_node_valid"])
    close(score, data["fd_score"].transpose(0, 1, 4, 2, 3), "Independently recomputed FD scores",
          rtol=0, atol=5e-10)
    analytic = data["score"].transpose(0, 1, 3, 2)[:, :, :, None]
    error = np.max(np.abs(analytic-score), axis=-1)
    error[~valid] = 0
    step = np.max(np.abs(score[..., 0, :]-score[..., 1, :]), axis=-1)
    step[~valid.all(axis=-1)] = 0
    return valid, error, step


def shape_check(data):
    n, m, u, p, r, o, dim = 110, 3, 13, 100, 2, 4, 60
    shapes = {
        "theta": (n, 10), "layer": (n,), "split": (n,), "directions": (u, 10),
        "white_directions": (p, dim), "source_ids": (126308,),
        "nearest_training_L2": (n,), "train_box_excursion": (n, 10),
        "membership": (n, 15), "model_valid": (n, m), "center_delta": (n, m),
        "center_H": (n, m), "fd_valid": (n, m, u, 2), "fd_stencil": (n, u, 2),
        "fd_loglike": (n, m, u, 2, 3, o), "fd_offsets": (n, u, 2, 3),
        "fd_coefficients": (n, u, 2, 3), "fd_delta": (n, m, u, 2, 3),
        "fd_score": (n, m, 2, o, u), "fd_node_valid": (n, m, u, 2, 3),
        "fd_node_count": (n, u, 2), "obs": (n, o, dim), "teacher": (n, o, u),
        "score": (n, m, o, u), "loglike": (n, m, o), "moments": (n, m, 4),
        "numerical": (n, 5), "tail_truth": (n, 8, 3), "tails": (n, m, 8, 3),
        "physical_k4": (n, p), "physical_k6": (n, p), "k4": (n, m, p),
        "k6": (n, m, p), "relative_tensor_error": (n, m), "tensor_excess": (n, m),
        "tail_refinement": (n, 8, 3), "tail_cdf_bound": (n, 8, 2),
        "pair_covariance_closure": (n,), "residual_min_eigenvalue": (n,),
        "draw_hashes": (n, r, 6), "noise_base": (n, r, 3, dim),
        "components": (n, r, 3, dim), "foreground": (n, r, 2, dim),
        "stationary_hash": (n, r), "observation_hash": (n, o),
        "foreground_hash": (n, o), "anchor_selection": (1264,), "fixed_scale": (60,),
        "tail_roles": (8,), "jointly_stressed": (n, 3),
    }
    for name, shape in shapes.items():
        x = data[name]
        require(x.shape == shape, f"Shape mismatch for {name}, expected {shape}")
        if x.dtype.kind in "iufc":
            require(np.isfinite(x), f"Non-finite data in {name}")
    for name in ("model_valid", "fd_valid", "fd_node_valid", "train_box_excursion", "membership", "jointly_stressed"):
        require(data[name].dtype == bool, f"Boolean dtype for {name}")


def source_history_in_common_bytes(cfg, ids):
    contract = read("configs/research/route-b/tdcii-p5-fresh-pair.json")
    archive = Path(contract["convergence_archive_path"])
    require(digest(archive) == contract["convergence_archive_sha256"], "Historical source archive digest")
    prior = read(RESULTS / "v19-step01/verification.json")["source_and_phase"]
    with np.load(archive, allow_pickle=False) as f:
        guarded_ids = f["recommended_guarded_row_ids"]
    require(array_digest(guarded_ids, "<i8") == prior["guarded_ordered_source_ids_sha256"],
            "Historical guarded ID order")
    keys = read("configs/research/route-b/tdcii-v19-step01.json")["randomness"]
    namespace = keys["namespaces"]["step_01_identity"]
    require(namespace not in cfg["design"]["reserved"], "Historical audit must not use reserved streams")
    phase_digests, g_digests = set(), set()
    support = np.searchsorted(guarded_ids, np.sort(ids))
    np.testing.assert_array_equal(guarded_ids[support], np.sort(ids))
    for i, replicate in enumerate(keys["pair_indices"]):
        phase, coeff = np.empty(len(guarded_ids)), np.empty((len(guarded_ids), 2))
        for j, identity in enumerate(guarded_ids):
            for tag, values in (("P_phase", phase), ("G_DWD", coeff)):
                entropy = [namespace, keys["component_tags"][tag], replicate, int(identity)]
                rng = np.random.Generator(np.random.PCG64(entropy))
                values[j] = (rng.uniform(0., 2*np.pi) if tag == "P_phase"
                             else rng.standard_normal(2)/np.sqrt(2))
        require(array_digest(phase) == prior["P_phase_sha256_by_pair"][i], "Historical phase replay")
        require(array_digest(coeff) == prior["G_coefficient_sha256_by_pair"][i], "Historical G coefficient replay")
        phase_digests.add(array_digest(phase[support]))
        g_digests.add(array_digest(coeff[support]))
    reference = read("configs/research/route-b/tdcii-v191-step025.json")["design"]
    namespace = reference["observation_stream"]
    require(namespace not in cfg["design"]["reserved"], "Historical 02.5 stream")
    order = np.argsort(ids)
    for center in reference["center_rows"]:
        for replicate in range(reference["replicates"]):
            rng = np.random.Generator(np.random.PCG64([namespace, center, replicate, 2]))
            phase_digests.add(array_digest(rng.uniform(0., 2*np.pi, len(ids))[order]))
    return phase_digests, g_digests


def verify_gaussian_density(data):
    """Replay raw D and instrument components from the pinned physical kernel."""
    from sgwb_diffusion.physics.foreground import target_band_power

    bank = arrays(RESULTS / "p66-tdcii-lc57/kernel/kernel.npz")
    scale = data["fixed_scale"]
    acc = bank["acc"]/scale[:, None]/scale
    oms = bank["oms"]/scale[:, None]/scale
    edges, indices = bank["band_edges_hz"], bank["populated_band_indices"]
    frequency = bank["freq"]
    transfer = bank["transfer"]
    gc = bank["band_covariance"]/scale[:, None]/scale
    matrices = bank["gw"]
    normalization = bank["n"].item()*bank["dt"].item()
    max_raw_error = 0.
    max_acc_oms_error = 0.
    for i, theta in enumerate(data["theta"]):
        power = target_band_power(edges, theta[2:6], bank["hubble_si"].item(),
                                  bank["reference_frequency_hz"].item(),
                                  order=int(bank["quadrature_order"]))
        signal = 10**theta[6]*(frequency/.001)**theta[7]
        x = frequency/10**theta[9]
        signal += 10**theta[8]*x**3*(7/(4+3*x*x))**3.5
        reorganized = np.einsum("af,fij,bf->aibj", transfer.conj(),
                                signal[:, None, None]*matrices.conj(), transfer,
                                optimize=True).real/normalization
        sgwb = reorganized.reshape(60, 60)/scale[:, None]/scale
        foreground = np.tensordot(power[indices]/bank["uncut_catalogue_power"], gc, axes=1)
        cov = theta[0]**2*acc + theta[1]**2*oms + sgwb + foreground
        lo = np.linalg.cholesky((cov+cov.T)/2)
        z = np.linalg.solve(lo, data["obs"][i].T).T
        density = -np.log(np.diag(lo)).sum()-np.log(scale).sum()-30*np.log(2*np.pi)
        density -= 0.5*np.sum(z**2, axis=-1)
        max_raw_error = max(max_raw_error, np.max(np.abs(data["loglike"][i, 0]-density)))

        # ACC/OMS use Cholesky when nonsingular. With a zero code amplitude
        # the entire component must vanish, including any signed-zero entries.
        for j, unit in enumerate((acc, oms)):
            actual = data["components"][i, :, j]
            either = data["noise_base"][i, :, j]
            matrix = theta[j]**2 * unit
            if theta[j] == 0.:
                np.testing.assert_array_equal(actual, 0.)
                continue
            try:
                expected = either @ np.linalg.cholesky((matrix+matrix.T)/2).T
            except np.linalg.LinAlgError:
                # Individually rank-deficient matrices have a non-unique
                # square-root. The generator's eigenbasis projection is then
                # checked in its resolved subspace, rather than reusing it.
                values, vectors = np.linalg.eigh((matrix+matrix.T)/2)
                values = np.maximum(values, 0.)
                expected = (either*np.sqrt(values)) @ vectors.T
            max_acc_oms_error = max(max_acc_oms_error, np.max(np.abs(actual-expected)))
    require(max_raw_error < 1e-7, "Independent fixed-coordinate Gaussian density")
    require(max_acc_oms_error < 1e-10, "Independent ACC/OMS component draw check")
    return {"max_D_loglike_raw_difference": float(max_raw_error),
            "max_acc_oms_components_scaled_difference": float(max_acc_oms_error)}



def history_hashes(cfg, scale, ids):
    out = {name: set() for name in ("stationary", "observation", "foreground", "phase", "G_source")}
    key_names = {"noise_hash": "stationary", "foreground_hash": "foreground",
                 "observation_hash": "observation", "observation_sha256": "observation"}
    train = RESULTS / "p66-tdcii-lc57/physical/cohort/train.npz"
    for path in [*cfg["design"]["historical_theta_archives"], train]:
        with np.load(path, allow_pickle=False) as f:
            for k in set(f.files) & key_names.keys():
                out[key_names[k]].update(f[k].reshape(-1).astype(str).tolist())
            for k in set(f.files) & {"observation", "y"}:
                x = f[k]
                if x.ndim >= 2 and x.shape[-1] == len(scale):
                    out["observation"].update(array_digest(row) for row in x.reshape(-1, len(scale)))
    for folder in ("p66-tdcii-lc56", "p66-tdcii-lc57/physical/cohort"):
        for record in read(RESULTS / folder / "physical.json")["splits"].values():
            for key, target in (("noise_hashes", "stationary"), ("foreground_hashes", "foreground")):
                out[target].update(record.get(key, []))
    out["phase"], out["G_source"] = source_history_in_common_bytes(cfg, ids)
    with np.load(RESULTS / "v19-step01/observations.npz", allow_pickle=False) as f:
        out["observation"].update(array_digest(x) for x in f["canonical_projection"].reshape(-1, len(scale)))
    with np.load(RESULTS / "v191-step025/panel.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(scale, f["fixed_scale"])
        out["observation"].update(array_digest(x) for x in (f["scaled_y"]*scale).reshape(-1, len(scale)))
    return out


def verify_pairs(cfg, data):
    d = cfg["design"]
    old = read(RESULTS / "v19-step01/verification.json")["source_and_phase"]
    ids = np.asarray(data["source_ids"])
    require(ids.dtype.kind in "iu", "Physical ID dtype")
    require(len(ids) == len(np.unique(ids)) == old["projected_unique_source_count"], "Catalogue ID support")
    require(array_digest(np.sort(ids), "<i8") == old["projected_support_ordered_ids_sha256"],
            "Sorted physical source IDs match the independently verified 02.1 support")
    with np.load(RESULTS / "v191-step025/panel.npz", allow_pickle=False) as f:
        scale = f["fixed_scale"]
    np.testing.assert_array_equal(data["fixed_scale"], scale)
    with np.load(RESULTS / "v191-step025/panel.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(data["anchor_selection"], f["anchor_order"][:1264])
    require(len(np.unique(data["anchor_selection"])) == 1264, "Compressed source uniqueness")
    require((data["anchor_selection"] >= 0) &
            (data["anchor_selection"] < len(ids)), "Compressed source rows")
    tails = read("configs/research/route-b/tdcii-v191-step026.json")["design"]["tail_direction_indices"]
    np.testing.assert_array_equal(data["tail_roles"], tails)

    names = ["ACC_standard", "OMS_standard", "SGWB_standard", "phase", "G_source",
             "stationary", "observation", "foreground"]
    hashes = {key: [] for key in names}
    dim = cfg["observation"]["dimension"]
    phase_tags = d["component_tags"]
    for center, initial_seed in enumerate(np.take(d["streams"]["phase_and_noise"], data["split"])):
        for rep in range(d["replicates"]):
            def generator(component):
                entropy = [int(initial_seed), center, rep, phase_tags[component]]
                return np.random.Generator(np.random.PCG64(entropy))

            base = np.stack([generator(k).standard_normal(dim) for k in ("acc", "oms", "sgwb")])
            phase = generator("P_phase").uniform(0., 2*np.pi, len(ids))
            coef = generator("G_coeff").standard_normal((len(ids), 2))/np.sqrt(2)
            np.testing.assert_array_equal(data["noise_base"][center, rep], base)
            shared = data["components"][center, rep].sum(axis=0)
            replayed = [array_digest(k) for k in (*base, phase, coef, shared)]
            np.testing.assert_array_equal(data["draw_hashes"][center, rep], replayed)
            for name, sha in zip(names[:5], replayed[:5], strict=True):
                hashes[name].append(sha)
            expected_stationary = array_digest(shared*scale)
            require(data["stationary_hash"][center, rep] == expected_stationary,
                    "Reconstructed shared physical-unit noise fingerprint")
            hashes["stationary"].append(expected_stationary)
            fg = data["foreground"][center, rep]
            pair = data["obs"][center, 2*rep:2*rep+2]
            np.testing.assert_array_equal(pair, fg+shared)
            for name, array in (("observation", pair), ("foreground", fg)):
                observed = [array_digest(row*scale) for row in array]
                np.testing.assert_array_equal(data[f"{name}_hash"][center, 2*rep:2*rep+2], observed)
                hashes[name].extend(observed)

    standard = sum([hashes[name] for name in names[:3]], [])
    require(len(set(standard)) == len(standard), "ACC, OMS and SGWB standardized draws are independent")
    previous = history_hashes(cfg, scale, ids)
    report = {}
    for name, values in hashes.items():
        past = previous.get(name, set())
        report[name] = {"new_unique": len(set(values)), "prior_comparable": len(past),
                        "overlap": len(set(values) & past)}
        require(report[name]["new_unique"] == len(values) and report[name]["overlap"] == 0,
                f"Cross-split or historical duplicate: {name}")
    require(data["residual_min_eigenvalue"] > 0, "Positive Gaussian remainder")
    require(data["pair_covariance_closure"] >= 0., "Negative covariance reconstruction error")
    close(data["score"][:, 0, ::2], data["teacher"][:, ::2], "Independent G analytic teacher against D",
          atol=5e-8)
    return report


def verify_moments_tails(cfg, data):
    d, gate = cfg["design"], cfg["evaluation"]["thresholds"]
    valid, delta = data["model_valid"], data["center_delta"]
    require(delta >= 0, "Nonnegative variance-fraction displacements")
    np.testing.assert_array_equal(valid, delta < d["delta_cap"])
    np.testing.assert_array_equal(delta[:, 0], 0.)
    require(delta[:, 2] <= delta[:, 1] + 1e-12, "E1 is a strict source subset of E")
    require(data["center_H"] >= 0, "Nonnegative fourth-order mass")
    close(data["center_H"], 2*d["lambda_value"]*delta**4, "Fourth-order amplitude recomputation",
          atol=gate["full_tensor_abs"], rtol=0)
    for key in ("score", "loglike", "moments"):
        np.testing.assert_array_equal(data[key][~valid], 0.)

    moment = data["moments"]
    require(moment >= 0, "Nonnegative numerical moment discrepancies")
    np.testing.assert_array_equal(moment[:, 0], 0.)
    moment_limits = np.array([gate["weight_abs"], gate["mean_cov_abs"], gate["mean_cov_abs"],
                              gate["full_tensor_abs"]])
    moment_fail = np.any(moment > moment_limits, axis=-1)

    physical4, physical6 = data["physical_k4"], data["physical_k6"]
    require((physical4 <= 1e-15) & (physical6 >= 0), "Physical cumulant sign")
    bound6 = 10*np.maximum(-physical4/1.5, 0.)**1.5
    require((physical6 <= bound6 + 1e-15)
            & (physical6 >= bound6/np.sqrt(len(data["source_ids"])) - 1e-15),
            "Physical sixth-order consistency with projected fourth order")
    k4, k6 = data["k4"], data["k6"]
    np.testing.assert_array_equal(k4[:, 0], 0.)
    np.testing.assert_array_equal(k6[:, 0], 0.)
    require((k4 <= 1e-15) & (k6 >= 0.), "E and E1 projected cumulant signs")
    require(k4[:, 2] >= k4[:, 1]-gate["full_k4_abs"], "E1 subset contraction ordering")
    k4_gap = np.max(np.abs(physical4-k4[:, 1]), axis=1)
    require(k4_gap <= data["numerical"][:, 1]+4e-16, "Archived E fourth closure bound")
    tensor_relative = data["relative_tensor_error"]
    np.testing.assert_array_equal(tensor_relative[:, :2], np.tile([1., 0.], (len(valid), 1)))
    require((tensor_relative >= 0) & (tensor_relative <= 1+1e-12), "E1 relative fourth tensor loss")
    excess = data["tensor_excess"]
    np.testing.assert_array_equal(excess[:, 0], 0.)
    require(excess[:, 1] < 0, "E fourth-tensor diagnostic scale")
    close(excess[:, 2], -excess[:, 1]*(tensor_relative[:, 2]**2-1),
          "Squared tensor distance vs D", atol=1e-15, rtol=1e-8)
    for model in (1, 2):
        nonzero = delta[:, model] > 0.
        np.testing.assert_array_equal(k4[~nonzero, model], 0.)
        np.testing.assert_array_equal(k6[~nonzero, model], 0.)
        mass = data["center_H"][nonzero, model, None]
        fourth_share = -k4[nonzero, model]/mass
        sixth_share = k6[nonzero, model]/(16*d["lambda_value"]*delta[nonzero, model, None]**6)
        require((fourth_share >= 0) & (fourth_share <= 1+1e-12), "Fourth mixture mass bound")
        require((sixth_share >= fourth_share**1.5-1e-12)
                & (sixth_share <= fourth_share+1e-12), "Sixth mixture mass bound")

    held = data["split"] == 2
    tail_keys = ("tail_truth", "tails", "tail_refinement", "tail_cdf_bound")
    for key in tail_keys:
        np.testing.assert_array_equal(data[key][~held], 0.)
    truth, tails = data["tail_truth"][held], data["tails"][held]
    np.testing.assert_array_equal(tails[~valid[held]], 0.)
    for x in (truth, tails[valid[held]]):
        require((x[..., 0] > 0) & (x[..., 1] > x[..., 0]) &
                (x[..., 2] > 0) & (x[..., 2] < 1), "Folded quantiles and survival domain")
    from scipy.special import ndtr, ndtri
    expected_g = np.broadcast_to([ndtri(.975), ndtri(.995), 2*ndtr(-3.)], tails[:, 0].shape)
    close(tails[:, 0], expected_g, "Gaussian tail quantiles and probability", atol=1e-12, rtol=0)
    require(data["tail_refinement"] >= 0, "Nonnegative tail refinement error")
    require(data["tail_cdf_bound"] >= 0, "Nonnegative certified tail CDF bound")
    numerical = data["numerical"]
    require(numerical >= 0, "Nonnegative independently computed numerical closure errors")
    numeric_limits = np.array([gate["full_tensor_abs"], gate["full_k4_abs"], gate["full_tensor_abs"],
                               gate["mean_cov_abs"], gate["phase_k6_abs"]])
    numeric_fail = np.any(numerical > numeric_limits, axis=-1)
    tail_fail = (np.any(data["tail_refinement"] > gate["tail_refine"], axis=(1, 2))
                 | np.any(data["tail_cdf_bound"] > gate["tail_refine"][-1], axis=(1, 2)))
    return moment_fail, numeric_fail, tail_fail


def compare_json(actual, expected, path="receipt"):
    if isinstance(expected, dict):
        require(type(actual) is dict and actual.keys() == expected.keys(), f"JSON object keys: {path}")
        for key, value in expected.items():
            compare_json(actual[key], value, f"{path}/{key}")
    elif isinstance(expected, list):
        require(type(actual) is list and len(actual) == len(expected), f"JSON list length: {path}")
        for i, (x, y) in enumerate(zip(actual, expected, strict=True)):
            compare_json(x, y, f"{path}/{i}")
    elif isinstance(expected, float):
        close(actual, expected, path, atol=1e-14)
    else:
        require(actual == expected, f"JSON value: {path}")


def verify_compression(data, limits):
    comparison = data["model_valid"][:, 1:].all(axis=1)
    center_likelihood_gap = data["loglike"][comparison, 2]-data["loglike"][comparison, 1]
    center_score_gap = data["score"][comparison, 2]-data["score"][comparison, 1]
    fd_gap = (data["fd_score"][:, 2]-data["fd_score"][:, 1]).transpose(0, 3, 1, 2)
    fd_common = data["fd_valid"][:, 1:].all(axis=1)
    score_gap = max(np.max(np.abs(center_score_gap), initial=0),
                    np.max(np.abs(fd_gap[fd_common]), initial=0))
    common_nodes = data["fd_node_valid"][:, 1:].all(axis=1)
    compression_pair_range = 0.
    # Each center's realized observations are common to both models, and fixed
    # within every stencil. Only compare likelihood differences of a fixed y.
    for i in np.flatnonzero(comparison):
        gap = data["fd_loglike"][i, 2]-data["fd_loglike"][i, 1]
        absolute = np.vstack((data["loglike"][i, 2]-data["loglike"][i, 1], gap[common_nodes[i]]))
        compression_pair_range = max(compression_pair_range, float(np.ptp(absolute, axis=0).max()))
    limits_by_metric = {"pair_range_nat": limits["lr_pair_max"],
                        "max_score_abs_nat_per_u": limits["compression_score_abs"],
                        "max_relative_tensor": limits["compression_tensor_rel"]}
    compression = {
        "pair_range_nat": compression_pair_range if comparison.any() else None,
        "comparison_centers": int(comparison.sum()),
        "max_center_abs_logratio": float(np.max(np.abs(center_likelihood_gap), initial=0)),
        "max_score_abs_nat_per_u": float(score_gap) if comparison.any() else None,
        "max_relative_tensor": (float(data["relative_tensor_error"][comparison, 2].max())
                                if comparison.any() else None),

    }
    compression["pointwise_screen_pass"] = bool(
        comparison.any() and comparison.all() and fd_common.all() and all(compression[k] <= limit for k, limit in limits_by_metric.items()))
    return compression


def evaluations(cfg, data, source, run):
    limits = cfg["evaluation"]["thresholds"]
    valid, derivative_error, step_error = finite_differences(cfg, data)
    moment_fail, numeric_fail, tail_fail = verify_moments_tails(cfg, data)
    compression = verify_compression(data, limits)
    combined_error = valid & (derivative_error > limits["fd_abs"])
    large_step = valid.all(axis=-1) & (step_error > limits["fd_abs"])
    node_required = np.arange(3) < data["fd_node_count"][..., None]
    by_model = {}
    for index, name in enumerate(cfg["design"]["comparisons"]):
        entry = {
            "invalid_centers": int(np.sum(~data["model_valid"][:, index])),
            "invalid_required_nodes": int(np.sum(
                node_required & ~data["fd_node_valid"][:, index])),
            "required_center_direction_steps": int(np.prod(valid[:, index].shape)),
            "valid_center_direction_steps": int(valid[:, index].sum()),
            "analytic_max_abs": float(derivative_error[:, index].max()),
            "analytic_failed": int(combined_error[:, index].sum()),
            "step_difference_max_abs": float(step_error[:, index].max()),
            "step_difference_failed": int(large_step[:, index].sum()),
            "moment_failed_centers": int(moment_fail[:, index].sum()),
        }
        entry["pass"] = bool(entry["required_center_direction_steps"] == entry["valid_center_direction_steps"]
                             and not any(entry[k] for k in ("invalid_centers", "invalid_required_nodes",
                                                           "analytic_failed", "step_difference_failed",
                                                           "moment_failed_centers")))
        by_model[name] = entry

    # Numerical closure and resource failures are independent of the learned
    # score; compressed E1 also has an engineering comparison gate.
    source_ok = (source["source_count"] == cfg["observation"]["source_count"]
                 and 0. <= source["source_sum"] <= limits["source_sum_rel"]
                 and 0. <= source["band_gram"] <= limits["gram_rel"])
    covariance_ok = bool(np.all(data["pair_covariance_closure"] <= limits["mean_cov_abs"]))
    runtime = run["runtime"]
    runtime_ok = (0 < source["seconds"] < runtime["seconds"] <= limits["max_wall_seconds"]
                  and 0 < runtime["peak_rss_gib"] <= limits["max_rss_gib"])
    numeric_ok = not bool(numeric_fail.any() or tail_fail.any())
    total_ok = source_ok and covariance_ok and runtime_ok and numeric_ok and by_model["D"]["pass"] and by_model["E"]["pass"]
    numerical = {
        "closure_max_by_column": data["numerical"].max(axis=0).tolist(),
        "closure_failed_centers": int(numeric_fail.sum()),
        "pair_covariance_error_max": float(data["pair_covariance_closure"].max()),
        "tail_refinement_max_by_statistic": data["tail_refinement"].max(axis=(0, 1)).tolist(),
        "tail_cdf_bound_max_by_type": data["tail_cdf_bound"].max(axis=(0, 1)).tolist(),
        "tail_failed_centers": int(tail_fail.sum()),
        "source_gate": bool(source_ok),
        "covariance_gate": covariance_ok,
        "runtime_gate": bool(runtime_ok),
    }
    compression["passed"] = compression["pointwise_screen_pass"] and by_model["E1"]["pass"]
    return by_model, numerical, compression, {
        "development_panel_archived": True,
        "step027_all_registered_layers_pass": total_ok,
        "step028_full_domain_admission": total_ok,
        "E1_engineering_admission": compression["passed"] and total_ok,
        "formal_step03": False,
    }



def expected_compression_summary(compression):
    return {
        "pass_screen": compression["pointwise_screen_pass"],
        "supported_centers": compression["comparison_centers"],
        "max_fourth_tensor_rel": compression["max_relative_tensor"],
        "max_abs_score_change": compression["max_score_abs_nat_per_u"],
        "max_fixed_y_lr_pair_range_nat": compression["pair_range_nat"],
    }



def check_report(path, cfg, data, compression):
    """Recalculate diagnostic metrics with row-wise loss and independent aggregation."""
    report = read(path)
    methods = cfg["design"]["comparisons"]
    d = cfg["design"]
    rows = [*report["strata"], report["pooled"]]
    require(len(rows) == len(d["layers"])*len(d["splits"])+1, "Development summary row count")
    k_metrics = {}
    for order in ("4", "6"):
        observed = data["k"+order][:, :, -24:]
        reference = data["physical_k"+order][:, None, -24:]
        k_metrics["k"+order+"_mse_24"] = np.mean((observed-reference)**2, axis=-1)
    tails = np.abs(data["tails"]-data["tail_truth"][:, None]).mean(axis=2)
    names = ("tail_q95_mae", "tail_q99_mae", "tail_gt3_mae")
    metrics = {**k_metrics, "tensor_excess": data["tensor_excess"],
               **{name: tails[..., i] for i, name in enumerate(names)}}
    for offset, law in enumerate(("G", "P")):
        y = data["score"][:, :, offset::2, :]
        error = y-data["teacher"][:, None, offset::2, :]
        score_diff = y-y[:, :1, :, :]
        paired = score_diff*error + score_diff*error[:, :1]
        metrics["score_distance_"+law] = (score_diff**2).mean(axis=(2, 3))
        metrics["score_excess_"+law] = paired.mean(axis=(2, 3))
        metrics["acc_ast_excess_"+law] = paired[..., 1].mean(axis=2)

    def expected_statistics(values, used):
        if used.any():
            return {"count": int(used.sum()), "mean": float(values[used].mean()),
                    "max": float(values[used].max())}
        return {"count": 0, "mean": None, "max": None}

    groups = {}
    for i, group in enumerate(rows):
        if i == len(rows)-1:
            select = np.ones(len(data["theta"]), dtype=bool)
        else:
            layer_index, split_index = divmod(i, len(d["splits"]))
            layer, split = d["layers"][layer_index], d["splits"][split_index]
            require(group["layer"] == layer["name"] and group["split"] == split, "Summary layer order")
            close(group["weight"], layer["weight"], "Summary stratum weight")
            groups[layer["name"], split] = group
            select = (data["layer"] == layer_index) & (data["split"] == split_index)
            fields = ("model_valid", "score", "fd_valid", "fd_score", "fd_loglike",
                      "fd_node_count", "fd_node_valid", "loglike", "relative_tensor_error")
            local = verify_compression({key: data[key][select] for key in fields},
                                       cfg["evaluation"]["thresholds"])
            compare_json(group["compression"], expected_compression_summary(local),
                         f"compression {layer['name']}/{split}")
        require(group["centers"] == select.sum(), "Summary center denominator")
        for j, model in enumerate(methods):
            available = select & data["model_valid"][:, j]
            require(group["models"][model]["valid_centers"] == available.sum(), "Reported model denominator")
            expected = {}
            for metric, values in metrics.items():
                used = available & (data["split"] == 2) if metric.startswith("tail") else available
                expected[metric] = expected_statistics(values[:, j], used)
            compare_json(group["models"][model]["metrics"], expected, f"metrics {i}/{model}")

    for split in d["splits"]:
        for model in methods:
            weighted = {}
            for name in metrics:
                total = 0.
                complete = True
                for layer in d["layers"]:
                    group = groups[layer["name"], split]
                    record = group["models"][model]["metrics"][name]
                    if record["count"] != group["centers"]:
                        complete = False
                        continue
                    total += layer["weight"]*record["mean"]
                weighted[name] = total if complete else None
            compare_json(report["design_weighted"][split][model], weighted, f"design means {split}/{model}")

    require(report["reserved_streams_opened"] is False, "Summary incorrectly opens reserved streams")
    require(report["acc_ast_direction"] == 1, "ACC–AST axis label")
    compare_json(report["compression"], expected_compression_summary(compression), "summary compression")
    bad = []
    for i, (delta, nodes) in enumerate(zip(data["center_delta"], data["fd_delta"], strict=True)):
        breached = delta >= d["delta_cap"]
        node_counts = (nodes >= d["delta_cap"]).sum(axis=(1, 2, 3))
        if breached.any() or node_counts.any():
            bad.append({
                "center": i, "layer": d["layers"][data["layer"][i]]["name"],
                "split": d["splits"][data["split"][i]], "delta": delta.tolist(),
                "cap_crossing_nodes_by_model": node_counts.tolist(),
            })
    compare_json(report["cap_failures"], bad, "cap failures")


def verify(archive):
    cfg = read(CONFIG)
    run = read(archive / "run.json")
    code = bind_inputs(cfg, run)
    panel_path, coverage_path = archive / "panel.npz", archive / "coverage.json"
    require(digest(panel_path) == run["panel_sha256"], "Archived NPZ digest")
    require(digest(coverage_path) == run["coverage_sha256"], "Archived coverage digest")
    data = arrays(panel_path)
    shape_check(data)
    coverage = reconstruct_centers(cfg, data)
    history = historical(cfg, data)
    membership, stress = expected_membership(data["theta"], cfg)
    np.testing.assert_array_equal(data["membership"], membership)
    np.testing.assert_array_equal(data["jointly_stressed"], stress)
    nominal_count = [membership[data["split"] == k].sum(axis=0).tolist() for k in range(3)]
    stress_count = [stress[data["split"] == k].sum(axis=0).tolist() for k in range(3)]
    hashes = verify_pairs(cfg, data)
    gaussian = verify_gaussian_density(data)
    compare_json(read(coverage_path),
                 {"layers": coverage, "parameter_separation": history, "duplicates": hashes,
                  "nominal_membership_by_split": nominal_count,
                  "stress_predicates": ["low_ACC", "high_shallow_AST", "intersection"],
                  "stress_by_split": stress_count}, "coverage")
    derivative, numerical, compression, disposition = evaluations(cfg, data, run["source"], run)
    summary = archive / "summary.json"
    if summary.is_file():
        check_report(summary, cfg, data, compression)
    return {
        "schema": "tdcii-route-ab-v191-step027-independent-verification-v1",
        "protocol_commit": run["protocol_commit"],
        "protocol_sha256": run["protocol_sha256"],
        "panel_sha256": run["panel_sha256"],
        "coverage_sha256": run["coverage_sha256"],
        "run_receipt_sha256": digest(archive / "run.json"),
        "verified_summary_sha256": digest(summary) if summary.is_file() else None,
        "code_sha256": code,
        "source": run["source"], "runtime": run["runtime"],
        "derivative": derivative, "numerical": numerical, "compression": compression,
        "gaussian_replay": gaussian,
        "coverage_verified": True,
        "held_streams_opened": False,
        "sampling": PAUSES,
        "disposition": disposition,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-dir", type=Path, required=True)
    parser.add_argument("--write-receipt", type=Path)
    args = parser.parse_args()
    receipt = verify(args.verify_dir)
    if args.write_receipt is not None:
        args.write_receipt.write_text(json.dumps(receipt, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
