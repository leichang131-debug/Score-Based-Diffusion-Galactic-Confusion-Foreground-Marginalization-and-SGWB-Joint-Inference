"""Bounded coherent accumulation of TDC II Galactic binaries on global TCB."""

import numpy as np

from .tdcii_gb import tdifly_parameters


def source_phases(rows, seed, stream, realization):
    """Use source identity for phase draws, independent of catalogue traversal."""
    return np.array([
        np.random.Generator(np.random.PCG64(
            np.random.SeedSequence([seed, stream, realization, int(row)])))
        .uniform(0, 2 * np.pi)
        for row in rows
    ])


def coherent_xyz(make_response, sources, times, block, halo, batch, sparse_stride, first_safe_tcb=180):
    """Return sample-major XYZ, evaluating padding before cutting each core."""
    if (block <= 0 or halo < sparse_stride or batch <= 0 or sparse_stride <= 0
            or block % sparse_stride or halo % sparse_stride or len(times) % sparse_stride
            or len(times) < 2 or not len(sources)):
        raise ValueError("Expected positive aligned waveform block, halo and nonempty catalogue")
    cadence = times[1] - times[0]
    if cadence <= 0 or not np.all(np.diff(times) == cadence):
        raise ValueError("Expected a regular global TCB time grid")
    xyz = np.empty((len(times), 3))
    for first in range(0, len(times), block):
        size = min(block, len(times) - first)
        left = min(halo, int((times[first] - first_safe_tcb) // (cadence * sparse_stride)) * sparse_stride)
        if left < 0:
            raise ValueError("Waveform request precedes the guarded orbit start")
        padded = times[first] + cadence * np.arange(-left, size + halo)
        response = make_response(padded, len(padded) // sparse_stride)
        segment = np.zeros((size, 3))
        for row in range(0, len(sources), batch):
            subset = sources[row:row + batch]
            waveform = response(tdifly_parameters(subset), domain="time")
            if waveform.shape != (3, len(subset), len(padded)) or not np.isfinite(waveform).all():
                raise ValueError("Invalid Triangle waveform")
            segment += waveform[:, :, left:left + size].sum(axis=1).T
        xyz[first:first + size] = segment
    return xyz
