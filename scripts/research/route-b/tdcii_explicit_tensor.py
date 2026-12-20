"""Exact pair-symmetric fourth tensors for the 60-coordinate explicit control.

The three raw support blocks are the adjacent low and middle frequency pairs
and the isolated high frequency probe, including real and imaginary
coordinates for both days. The cache therefore has at most 300 pair
coordinates per block, regardless of the number of sources or phase points.
"""

from dataclasses import dataclass

import numpy as np


DIMENSION = 60
FREQUENCY_BLOCKS = ([0, 1], [2, 3], [4])


@dataclass(frozen=True)
class PairBlock:
    """One raw support block with moments indexed by band."""
    indices: np.ndarray
    pair_i: np.ndarray
    pair_j: np.ndarray
    factors: np.ndarray
    moments: np.ndarray


@dataclass(frozen=True)
class BandTensorCache:
    """Raw positive fourth moments: analytic, quadrature, then omitted sets."""
    blocks: tuple[PairBlock, ...]


def _rank_one_features(values, i, j, factors):
    return values[..., i] * values[..., j] * factors


def _phase_free_moment(a, b, i, j, factors):
    """Independent uniform-phase fourth moment using cosine/sine monomials."""
    a2 = _rank_one_features(a, i, j, factors)
    b2 = _rank_one_features(b, i, j, factors)
    ab = (a[:, i] * b[:, j] + b[:, i] * a[:, j]) * factors
    cross = a2.T @ b2
    return (3 * (a2.T @ a2 + b2.T @ b2) + cross + cross.T + ab.T @ ab) / 8


def _phase_features(a, b, i, j, factors):
    """Four equal-weight directions after merging each antipodal pair."""
    return np.stack([
        _rank_one_features(phase_values, i, j, factors)
        for phase_values in (a, (a+b)/np.sqrt(2), b, (b-a)/np.sqrt(2))
    ], axis=1) / 2


def build_caches(blocks, masks):
    """Build exact positive moment caches for full E and retained-source models.

    Each input row contributes all four antipodal phase pairs. Tuple fields
    are band index, active raw coordinate indices, cosine rows, and sine rows.
    Coefficients are already scaled by the runner's fixed anchor diagonal.
    Each mask selects retained source rows in input block order. Source rows
    are consumed in that order without changing mask membership.
    """
    if not len(blocks):
        raise ValueError("Missing source blocks")
    n_bands = 1 + max(int(band) for band, _, _, _ in blocks)
    n_sources = sum(len(a) for _, _, a, _ in blocks)
    masks = tuple(np.asarray(mask) for mask in masks)
    if any(mask.shape != (n_sources,) or mask.dtype != np.bool_ for mask in masks):
        raise ValueError("Expected one boolean for each source in every retained mask")
    packed = np.arange(DIMENSION).reshape(2, 5, 6)
    global_to_block = np.empty(DIMENSION, dtype=int)
    global_to_local = np.empty(DIMENSION, dtype=int)
    cached = []
    for group_id, frequencies in enumerate(FREQUENCY_BLOCKS):
        indices = packed[:, frequencies, :].ravel()
        global_to_block[indices] = group_id
        global_to_local[indices] = np.arange(len(indices))
        i, j = np.triu_indices(len(indices))
        factors = np.sqrt(2.0 - (i == j))
        moments = np.zeros((2 + len(masks), n_bands, len(i), len(i)))
        cached.append(PairBlock(indices, i, j, factors, moments))

    offset = 0
    for band, columns, a, b in blocks:
        columns = np.asarray(columns)
        if not len(columns) or band < 0 or (columns < 0).any() or (columns >= DIMENSION).any():
            raise ValueError("Invalid active support")
        if len(np.unique(columns)) != len(columns):
            raise ValueError("Repeated active coordinates")
        if a.ndim != 2 or a.shape != b.shape or a.shape[1] != len(columns):
            raise ValueError("Inconsistent source coefficients")
        groups = global_to_block[columns]
        if np.any(groups != groups[0]):
            raise ValueError("Source spans disconnected projected frequency blocks")
        block = cached[groups[0]]
        a_full = np.zeros((len(a), len(block.indices)))
        b_full = np.zeros_like(a_full)
        a_full[:, global_to_local[columns]] = a
        b_full[:, global_to_local[columns]] = b
        analytic = _phase_free_moment(a_full, b_full, block.pair_i, block.pair_j, block.factors)
        block.moments[0, band] += analytic
        phase = _phase_features(a_full, b_full, block.pair_i, block.pair_j, block.factors)
        if not masks:
            flat_phase = phase.reshape(-1, phase.shape[-1])
            block.moments[1, band] += flat_phase.T @ flat_phase
        else:
            # Disjoint source classes let each Gram be computed once even when
            # the omitted sets overlap. All omitted moments are positive sums.
            membership = np.stack([mask[offset:offset+len(a)] for mask in masks], axis=1)
            classes, labels = np.unique(membership, axis=0, return_inverse=True)
            for label, retained in enumerate(classes):
                flat_phase = phase[labels == label].reshape(-1, phase.shape[-1])
                moment = flat_phase.T @ flat_phase
                block.moments[1, band] += moment
                block.moments[2:, band][~retained] += moment
        offset += len(a)
    return BandTensorCache(tuple(cached))


def _pair_overlap(left, right, transform):
    """Return J_left' J_right for induced isometric symmetric-pair maps."""
    raw = transform[left.indices] @ transform[right.indices].T
    a, b = left.pair_i[:, None], left.pair_j[:, None]
    c, d = right.pair_i, right.pair_j
    pair_normalizer = 2.0 / (left.factors[:, None] * right.factors)
    return (raw[a, c] * raw[b, d] + raw[a, d] * raw[b, c]) / pair_normalizer


def _sum_sq(term, name):
    total = float(np.sum(term))
    if total < -64 * np.finfo(float).eps * np.sum(np.abs(term)):
        raise ValueError(f"Negative tensor squared norm for {name}")
    return max(0.0, total)


def compare_tensors(caches, transform, amplitudes, directions):
    """Return exact fourth tensor diagnostics in the candidate white coordinates.

    The transform maps fixed-scaled raw rows to 60-dimensional white rows.
    Amplitudes[b] is the source amplitude multiplier of band b. Both the
    analytic reference and explicit quadrature are in the same coordinates.

    Returns K_ref, K_E (signed 60x60 cumulant slice matrices), k4_ref, k4_E
    (signed one-dimensional contractions in direction order), H_ref and H_E
    (positive total masses), norm_ref_squared, norm_E_squared, and
    full_error_squared for ||T_E - T_P||_F^2. The masked diagnostics
    omitted_norm_squared, compressed_delta_T, omitted_H, H_compressed
    are in retained-mask order. They describe the model that keeps the exact
    fourth cumulants of the retained sources and gives the omitted sources
    Gaussian higher moments.
    """
    transform = np.asarray(transform)
    amplitudes = np.asarray(amplitudes)
    directions = np.asarray(directions)
    if transform.shape != (DIMENSION, DIMENSION) or directions.ndim != 2 or directions.shape[1] != DIMENSION:
        raise ValueError("Incorrect white transform or directions")
    n_bands = caches.blocks[0].moments.shape[1]
    if amplitudes.ndim != 1 or len(amplitudes) < n_bands:
        raise ValueError("Insufficient source amplitude factors")
    if not (np.isfinite(transform).all() and np.isfinite(amplitudes).all() and np.isfinite(directions).all()):
        raise ValueError("Nonfinite tensor inputs")
    weights = amplitudes[:n_bands]**4
    moments = [np.einsum("n,snij->sij", weights, block.moments)
               for block in caches.blocks]
    # In symmetric-pair coordinates, the tensor norm is the matrix Frobenius
    # norm, because svec weights off-diagonal pairs by sqrt(2).
    augmented = [np.concatenate((m, (m[1]-m[0])[None]), axis=0) for m in moments]
    whitened_axes = transform.T
    whitened_projections = directions @ whitened_axes
    shape = len(augmented[0])
    pair_terms = np.zeros((len(caches.blocks), len(caches.blocks), shape))
    H = np.zeros(shape - 1)
    K = np.zeros((2, DIMENSION, DIMENSION))
    k4 = np.zeros((2, len(directions)))

    for i, left in enumerate(caches.blocks):
        f = augmented[i]
        white = whitened_axes[:, left.indices]
        pre = _rank_one_features(white, left.pair_i, left.pair_j, left.factors)
        K -= pre @ f[:2] @ pre.T
        p = whitened_projections[:, left.indices]
        pairs = _rank_one_features(p, left.pair_i, left.pair_j, left.factors)
        k4 -= np.einsum("si,kij,sj->ks", pairs, f[:2], pairs, optimize=True)
        for j, right in enumerate(caches.blocks):
            if j < i:
                continue
            g = augmented[j]
            overlap = _pair_overlap(left, right, transform)
            pair_terms[i, j] = (1 if i == j else 2) * np.einsum(
                "kij,kij->k", f @ overlap, overlap @ g
            )
            if i == j:
                H += np.einsum("kij,ij->k", f[:-1], overlap)

    norm_sq = np.array([_sum_sq(pair_terms[..., k], k) for k in range(shape)])
    return dict(
        K_ref=K[0], K_E=K[1], k4_ref=k4[0], k4_E=k4[1],
        H_ref=float(H[0]), H_E=float(H[1]),
        norm_ref_squared=float(norm_sq[0]), norm_E_squared=float(norm_sq[1]),
        full_error_squared=float(norm_sq[-1]),
        omitted_norm_squared=norm_sq[2:-1],
        compressed_delta_T=norm_sq[2:-1] - norm_sq[0],
        omitted_H=H[2:], H_compressed=H[1] - H[2:],
    )

