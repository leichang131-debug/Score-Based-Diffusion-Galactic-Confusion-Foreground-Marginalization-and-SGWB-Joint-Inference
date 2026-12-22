"""Rebuild the source library and draw registered, same-noise G/P pairs."""

import hashlib
import runpy
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from sgwb_diffusion.physics.foreground import frequency_band_indices


def _array_hash(values, dtype="<f8"):
    return hashlib.sha256(np.ascontiguousarray(values, dtype=dtype)).hexdigest()


def build_source_bank(old, ctx, raw_kernel, positions, step1, old_cfg, scale):
    """Return scaled source blocks and their physical IDs in matching row order."""
    positions, scale = np.asarray(positions, dtype=int), np.asarray(scale, dtype=float)
    if scale.shape != (60,) or not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError("Invalid observation scale")
    batches, gram, source_error, gram_error = old["library"](
        ctx, raw_kernel, positions, step1, old_cfg["engineering"]
    )

    stage1 = old["STAGE01"]
    archive = Path(old["read"](stage1["FRESH"])["convergence_archive_path"])
    with np.load(archive, allow_pickle=False) as contents:
        guarded_ids = np.asarray(contents["recommended_guarded_row_ids"], dtype="<i8")
    receipt = step1["source_and_phase"]
    if _array_hash(guarded_ids, "<i8") != receipt["guarded_ordered_source_ids_sha256"]:
        raise ValueError("Guarded source ID hash differs from the stage 01 receipt")

    layout, rows, engine = (ctx[i] for i in (2, 7, 9))
    bins = np.asarray(layout["rfft_bin_indices"])[positions]
    carriers = np.rint(rows[:, 1] * layout["fft_samples"] * layout["cadence_s"]).astype(int)
    bands = frequency_band_indices(rows[:, 1], raw_kernel["band_edges_hz"])
    band_slots = {int(band): slot for slot, band in enumerate(raw_kernel["populated_band_indices"])}
    columns = np.arange(len(scale)).reshape(2, len(bins), 6)

    def source_blocks():
        for carrier, indices, _ in stage1["batches"](
            rows, carriers, bands, engine["batch_size"], False
        ):
            active = np.flatnonzero(np.abs(bins - carrier) <= engine["radius_bins"])
            if len(active):
                yield band_slots[bands[indices[0]]], indices, columns[:, active].ravel()

    scaled_batches = []
    active_indices = []
    for (band, cols, a, b), (replayed_band, indices, replayed_cols) in zip(
        batches, source_blocks(), strict=True
    ):
        if band != replayed_band or not np.array_equal(cols, replayed_cols):
            raise ValueError("Source IDs could not be aligned with the registered response blocks")
        if a.shape != (len(indices), len(cols)) or b.shape != a.shape:
            raise ValueError("Source block dimensions disagree with the physical membership")
        active_indices.append(indices)
        scaled_batches.append((band, cols, a / scale[cols], b / scale[cols]))

    active_indices = np.concatenate(active_indices)
    ids = guarded_ids[active_indices]
    if len(ids) != len(np.unique(ids)) or len(ids) != receipt["projected_unique_source_count"]:
        raise ValueError("The projected source support has missing or duplicate physical IDs")
    if _array_hash(guarded_ids[np.sort(active_indices)], "<i8") != receipt[
        "projected_support_ordered_ids_sha256"
    ]:
        raise ValueError("The projected source support differs from stage 01")
    return scaled_batches, gram / scale[:, None] / scale, ids, source_error, gram_error


def scaled_noise_covariances(raw_kernel, scale):
    """Return ACC and OMS covariance matrices for unit code amplitudes."""
    return tuple(raw_kernel[key] / scale[:, None] / scale for key in ("acc", "oms"))


def prior_identity_hashes(ids):
    """Replay prior source draws and hash them on the sorted 02.7 support."""
    scripts = Path("scripts/research/route-b")
    result = Path("results/research/route-b")
    prior = runpy.run_path(str(scripts / "verify-tdcii-v19-step01.py"))
    fresh = prior["read"](prior["FRESH"])
    archive = Path(fresh["convergence_archive_path"])
    if prior["digest"](archive) != fresh["convergence_archive_sha256"]:
        raise ValueError("Prior source archive does not match its registered digest")
    with np.load(archive, allow_pickle=False) as contents:
        guarded_ids = contents["recommended_guarded_row_ids"].astype("<i8")
    receipt = prior["read"](result / "v19-step01/verification.json")["source_and_phase"]
    if _array_hash(guarded_ids, "<i8") != receipt["guarded_ordered_source_ids_sha256"]:
        raise ValueError("Prior source archive does not reproduce the ordered ID digest")
    ordering = np.argsort(guarded_ids)
    sorted_ids = np.sort(ids)
    slots = np.searchsorted(guarded_ids[ordering], sorted_ids)
    if np.any(slots == len(guarded_ids)):
        raise ValueError("New support includes an unknown physical source ID")
    support = ordering[slots]
    if not np.array_equal(guarded_ids[support], sorted_ids):
        raise ValueError("New support includes an unknown physical source ID")
    if _array_hash(guarded_ids[np.sort(support)], "<i8") != receipt[
        "projected_support_ordered_ids_sha256"
    ]:
        raise ValueError("Prior and current physical source support differ")

    random = prior["read"](prior["PROTOCOL"])["randomness"]
    namespace = random["namespaces"]["step_01_identity"]
    tags = random["component_tags"]
    hashes = {"phase": set(), "G_source": set()}
    for row, replicate in enumerate(random["pair_indices"]):
        phases = prior["source_phases"](guarded_ids, namespace, tags["P_phase"], replicate)
        coeffs = prior["coeff_g"](guarded_ids, namespace, tags["G_DWD"], replicate)
        if _array_hash(phases) != receipt["P_phase_sha256_by_pair"][row]:
            raise ValueError("Prior P phase fixture did not replay")
        if _array_hash(coeffs, "<c16") != receipt["G_coefficient_sha256_by_pair"][row]:
            raise ValueError("Prior G coefficient fixture did not replay")
        hashes["phase"].add(_array_hash(phases[support]))
        hashes["G_source"].add(_array_hash(np.ascontiguousarray(coeffs[support], "<c16").view("<f8")))

    e25 = prior["read"](Path("configs/research/route-b/tdcii-v191-step025.json"))["design"]
    # 02.5 used the same canonical batch ordering; it had no source-level G draw.
    current_order = np.argsort(ids)
    for center_row in e25["center_rows"]:
        for replicate in range(e25["replicates"]):
            rng = np.random.Generator(
                np.random.PCG64([e25["observation_stream"], center_row, replicate, 2])
            )
            phases = rng.uniform(0., 2*np.pi, len(ids))
            hashes["phase"].add(_array_hash(phases[current_order]))
    return hashes


def _symmetric(matrix):
    return 0.5 * (matrix + np.swapaxes(matrix, -2, -1))


def _component_root(covariance, roundoff_scale):
    covariance = _symmetric(covariance)
    try:
        return np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError:
        values, vectors = np.linalg.eigh(covariance)
        tolerance = 128 * np.finfo(float).eps * max(roundoff_scale, np.max(np.abs(values)))
        if values[0] < -tolerance:
            raise ValueError(f"Noise component covariance has negative eigenvalue {values[0]}")
        return vectors * np.sqrt(np.maximum(values, 0))


def _gaussian_score_data(covariance, dc):
    factor = cho_factor(covariance, check_finite=True)
    precision = cho_solve(factor, np.eye(len(covariance)))
    offset = -0.5 * np.einsum("ij,kji->k", precision, dc)
    return factor, offset


def _gaussian_score(factor, offset, dc, centered):
    precision_residual = cho_solve(factor, centered)
    quadratic = 0.5 * np.einsum("i,kij,j->k", precision_residual, dc, precision_residual)
    return offset + quadratic, precision_residual


def paired_observations(
    batches, gram, ids, cov, amp, dc, dlog, unit_acc, unit_oms, theta, directions,
    config, center_index, split_id,
):
    """Return alternating G/P rows and analytic parameter scores in a fixed chart.

    The fourth through sixth hash columns identify sorted P phases, sorted G
    coefficients and the summed noise in this chart. Components are ordered as
    ACC, OMS and SGWB. Each component realization is shared within a G/P pair.
    """
    design = config["design"]
    size, dim, n_directions = design["replicates"], len(cov), len(directions)
    if any(not np.isfinite(a).all() for a in (cov, amp, dc, dlog, unit_acc, unit_oms, theta)):
        raise ValueError("Nonfinite input to pair generation")
    if (
        gram.shape != (len(amp), dim, dim)
        or dc.shape != (n_directions, dim, dim)
        or dlog.shape != (n_directions, len(amp))
        or len(ids) != sum(len(a) for _, _, a, _ in batches)
    ):
        raise ValueError("Covariance, parameter dimensions or source membership disagree")

    foreground_cov = np.einsum("b,bij->ij", amp**2, gram)
    nonforeground_cov = _symmetric(cov - foreground_cov)
    foreground_derivative = np.einsum("kb,bij->kij", 2 * amp**2 * dlog, gram)
    nonforeground_derivative = _symmetric(dc - foreground_derivative)
    g_factor, g_offset = _gaussian_score_data(cov, dc)
    p_factor, p_offset = _gaussian_score_data(nonforeground_cov, nonforeground_derivative)

    acc_cov, oms_cov = theta[0]**2 * unit_acc, theta[1]**2 * unit_oms
    sgwb_cov = nonforeground_cov - acc_cov - oms_cov
    roundoff_scale = np.max(np.abs(nonforeground_cov))
    roots = np.stack([
        _component_root(component, roundoff_scale)
        for component in (acc_cov, oms_cov, sgwb_cov)
    ])
    closed = np.einsum("cik,cjk->ij", roots, roots) + foreground_cov
    closure_error = np.max(np.abs(closed - cov)) / np.max(np.abs(cov))
    if not closure_error <= config["evaluation"]["thresholds"]["mean_cov_abs"]:
        raise ValueError("The reconstructed component covariances do not close")

    y = np.empty((2 * size, dim))
    teachers = np.empty((2 * size, n_directions))
    components = np.empty((size, 3, dim))
    foreground = np.zeros((size, 2, dim))
    noise_base = np.empty_like(components)
    hashes = np.empty((size, 6), dtype="<U64")
    source_order = np.argsort(ids, kind="stable")
    stream = design["streams"]["phase_and_noise"][split_id]
    tags = design["component_tags"]

    for rep in range(size):
        def stream_for(component):
            return np.random.Generator(
                np.random.PCG64([stream, int(center_index), rep, tags[component]])
            )

        z = np.stack([stream_for(key).standard_normal(dim) for key in ("acc", "oms", "sgwb")])
        phases = stream_for("P_phase").uniform(0, 2 * np.pi, len(ids))
        coefficients = stream_for("G_coeff").standard_normal((len(ids), 2)) / np.sqrt(2)
        p_cos, p_sin = np.empty_like(phases), np.empty_like(phases)
        g_pair = np.empty_like(coefficients)
        p_cos[source_order], p_sin[source_order] = np.cos(phases), np.sin(phases)
        g_pair[source_order] = coefficients

        noise_base[rep] = z
        components[rep] = np.einsum("cij,cj->ci", roots, z)
        shared_noise = components[rep].sum(axis=0)
        hashes[rep] = [
            _array_hash(array) for array in (*z, phases, coefficients, shared_noise)
        ]

        p_dmean = np.zeros((n_directions, dim))
        start = 0
        for band, cols, a, b in batches:
            end = start + len(a)
            block = slice(start, end)
            p = amp[band] * (p_cos[block] @ a + p_sin[block] @ b)
            g = amp[band] * (g_pair[block, 0] @ a + g_pair[block, 1] @ b)
            foreground[rep, 0, cols] += g
            foreground[rep, 1, cols] += p
            p_dmean[:, cols] += dlog[:, band, None] * p
            start = end

        g_idx, p_idx = 2 * rep, 2 * rep + 1
        y[g_idx:p_idx + 1] = shared_noise + foreground[rep]
        teachers[g_idx], _ = _gaussian_score(g_factor, g_offset, dc, y[g_idx])
        p_score, precision_noise = _gaussian_score(
            p_factor, p_offset, nonforeground_derivative, shared_noise
        )
        teachers[p_idx] = p_score + p_dmean @ precision_noise

    if not np.isfinite(y).all() or not np.isfinite(teachers).all():
        raise ValueError("A paired observation or target score is nonfinite")
    return {
        "y": y,
        "teacher": teachers,
        "components": components,
        "foreground": foreground,
        "noise_base": noise_base,
        "hashes": hashes,
        "covariance_closure": float(closure_error),
        "min_nonforeground_eigenvalue": float(np.linalg.eigvalsh(nonforeground_cov)[0]),
    }
