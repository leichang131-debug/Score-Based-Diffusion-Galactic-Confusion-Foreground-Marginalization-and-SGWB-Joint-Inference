"""Map TDC II 1.1 Galactic binary rows to the pinned Triangle TDIFlyGB interface."""

import numpy as np


TDIFLY_COLUMNS = {
    "A": 0,
    "f0": 1,
    "fdot0": 2,
    "inclination": 4,
    "phase0": 5,
    "longitude": 6,
    "latitude": 7,
    "psi": 8,
}


def tdifly_parameters(rows):
    """Map one row or a batch, preserving the published amplitude and phase."""
    values = np.asarray(rows, dtype=np.float64)
    if values.ndim not in (1, 2) or values.shape[-1] != 9 or not values.size:
        raise ValueError("Expected a TDC II 1.1 source row or a nonempty batch with nine columns")
    if (not np.isfinite(values).all() or np.any(values[..., 0] <= 0)
            or np.any(values[..., 1] <= 0)):
        raise ValueError("Expected finite source fields and positive amplitude and frequency")
    return {name: values.T[column] for name, column in TDIFLY_COLUMNS.items()}
