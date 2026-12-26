"""Coherent Galactic foreground assembly in the frozen TDC II XYZ2 chart."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

from sgwb_diffusion.likelihoods.tdcii_null_basis import XYZ_BASIS


def source_rng(key, component, source_id):
    """A catalogue-row stream survives changes in time, batch and frequency."""
    return np.random.Generator(np.random.PCG64(
        np.random.SeedSequence([*key, component, int(source_id)])))


def source_coefficients(ids, key):
    """Return phase-only P and proper-normal G with matching second moments."""
    ids = np.asarray(ids)
    if (ids.ndim != 1 or not ids.size or ids.dtype.kind not in "iu"
            or np.min(ids) < 0 or np.unique(ids).size != ids.size):
        raise ValueError("Expected a nonempty set of distinct official row IDs")
    phase = np.fromiter((source_rng(key, 5, n).uniform(0, 2*np.pi) for n in ids),
                        dtype=np.float64, count=len(ids))
    normals = np.stack([source_rng(key, 6, n).standard_normal(2) for n in ids])
    return phase, (normals[:, 0] + 1j * normals[:, 1]) / np.sqrt(2)


def pack_xyz(spectra):
    """Use [Re(U XYZ), -Im(U XYZ)] at each day and frequency coordinate."""
    stable = spectra @ XYZ_BASIS.T
    return np.concatenate((stable.real, -stable.imag), axis=-1)


@dataclass
class CoherentFactors:
    """Represent a covariance by two sparse, unweighted rows per source."""

    ids: np.ndarray
    source_band: np.ndarray
    coordinate_shape: tuple
    cosine: csr_matrix
    sine: csr_matrix
    coverage: dict

    def observations(self, coefficients, amplitude):
        """Sum a complex coefficient and its conjugate through both branches."""
        weights = self._weights(amplitude)
        coeff = np.asarray(coefficients, dtype=np.complex128)
        if coeff.shape[-1:] != self.ids.shape or not np.isfinite(coeff).all():
            raise ValueError("Coefficient axes do not match the canonically ordered source IDs")
        z = coeff.reshape(-1, len(weights))
        obs = (z.real * weights) @ self.cosine + (z.imag * weights) @ self.sine
        return obs.reshape(*coeff.shape[:-1], *self.coordinate_shape)

    def action(self, vectors, power, band=None):
        """Evaluate power-weighted K_j @ v without dense per-band matrices."""
        v = np.asarray(vectors, dtype=np.float64)
        if v.shape[-1:] != (self.cosine.shape[-1],) or not np.isfinite(v).all():
            raise ValueError("Covariance probe does not match the packed coordinates")
        weights = self._weights(power)
        if band is not None:
            if band not in self.source_band:
                raise ValueError("Unpopulated carrier band")
            weights = np.where(self.source_band == band, weights, 0)
        flat = v.reshape(-1, self.cosine.shape[-1])
        action = .5 * (((flat @ self.cosine.T) * weights) @ self.cosine
                       + ((flat @ self.sine.T) * weights) @ self.sine)
        return action.reshape(v.shape)

    def _weights(self, weights):
        w = np.asarray(weights, dtype=np.float64)
        if (w.ndim != 1 or self.source_band.max() >= len(w)
                or (w <= 0).any() or not np.isfinite(w).all()):
            raise ValueError("Need positive weights for every source carrier band")
        return w[self.source_band]


def assemble_factors(ids, source_band, fft_bins, carrier_bins, phase0, phase90,
                     radius, boundaries, batch_size, workers=1, reverse=False):
    """Assemble source rows over a unique disjoint core partition.

    Frequency neighbors are included in the candidate query on each core.
    A source overlapping two cores creates entries in both parts of its same
    global CSR row, so matrix actions retain cross-core and cross-day products.
    """
    ids = np.asarray(ids)
    source_band, fft_bins, carrier_bins = (np.asarray(x) for x in
                                           (source_band, fft_bins, carrier_bins))
    a, b = np.asarray(phase0), np.asarray(phase90)
    if (ids.ndim != 1 or not len(ids) or ids.dtype.kind not in "iu"
            or len(np.unique(ids)) != len(ids) or ids.min() < 0
            or a.ndim != 4 or b.shape != a.shape
            or a.shape[0] != len(ids) or a.shape[-2:] != (len(fft_bins), 3)
            or not np.iscomplexobj(a) or not np.iscomplexobj(b)
            or not np.isfinite(a).all() or not np.isfinite(b).all()
            or source_band.shape != ids.shape or carrier_bins.shape != ids.shape
            or source_band.dtype.kind not in "iu" or source_band.min() < 0
            or radius < 0 or batch_size < 1 or workers < 1
            or np.any(np.diff(fft_bins) <= 0) or boundaries[0] != 0
            or boundaries[-1] != len(fft_bins) or np.any(np.diff(boundaries) <= 0)):
        raise ValueError("Invalid source, FFT, or core partition contract")

    order = np.argsort(ids)
    sorted_rows = np.empty_like(order)
    sorted_rows[order] = np.arange(len(ids))
    cores = list(zip(boundaries[:-1], boundaries[1:], strict=True))
    if reverse:
        cores.reverse()
    coordinate_shape = (a.shape[1], len(fft_bins), 6)
    coordinate = np.arange(np.prod(coordinate_shape)).reshape(coordinate_shape)

    def pack_core(core):
        first, last = core
        bins = fft_bins[first:last]
        keeps = np.abs(carrier_bins[:, None] - bins) <= radius
        candidates = np.flatnonzero(keeps.any(axis=1))
        if reverse:
            candidates = candidates[::-1]
        coords = coordinate[:, first:last]
        rows, columns, c_values, s_values = [], [], [], []
        for offset in range(0, len(candidates), batch_size):
            src = candidates[offset:offset + batch_size]
            mask = np.broadcast_to(keeps[src, None, :, None], (len(src), *coords.shape))
            rows.append(np.broadcast_to(sorted_rows[src, None, None, None], mask.shape)[mask])
            columns.append(np.broadcast_to(coords, mask.shape)[mask])
            c_values.append(pack_xyz(a[src, :, first:last])[mask])
            s_values.append(pack_xyz(b[src, :, first:last])[mask])

        def combine(chunks, dtype):
            return np.concatenate(chunks) if chunks else np.empty(0, dtype=dtype)

        return (first, last, len(candidates),
                *(combine(x, t) for x, t in zip((rows, columns, c_values, s_values),
                                               (np.int64, np.int64, np.float64, np.float64))))

    if workers == 1:
        results = list(map(pack_core, cores))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(pack_core, cores))
    writes = np.zeros(len(fft_bins), dtype=np.int64)
    entries = dict()
    for start, end, count, *_ in results:
        writes[start:end] += 1
        entries[f"{start}:{end}"] = count
    if not np.all(writes == 1):
        raise ValueError("Each retained frequency must have exactly one core write")
    row, col, cosine, sine = (np.concatenate([part[i] for part in results])
                              for i in range(3, 7))
    shape = (len(ids), coordinate.size)
    c = csr_matrix((cosine, (row, col)), shape=shape)
    s = csr_matrix((sine, (row, col)), shape=shape)
    c.eliminate_zeros()
    s.eliminate_zeros()
    return CoherentFactors(ids[order], source_band[order], coordinate_shape, c, s,
                           dict(writes=writes, sources_by_core=entries,
                                core_partitions=boundaries, batch_size=batch_size, workers=workers))
