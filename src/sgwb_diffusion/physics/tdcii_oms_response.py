"""Linear time-varying six-link OMS response and its Euclidean transpose."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import comb

from sgwb_diffusion.physics.tdcii_oms import LINKS


def delay_stencil(driver, native, path):
    """Construct the order-31 native nested delay with zero boundary padding."""
    delay = native.CalculateNestedDelayTime(path)
    offset = delay / driver.cadence_s
    integer = np.floor(offset).astype(np.int64)
    nodes = np.arange(driver.order + 1) - driver.order // 2
    relative = offset[:, None] - integer[:, None] - nodes
    exact = relative == 0
    weight = (-1.) ** np.arange(len(nodes)) * comb(driver.order, np.arange(len(nodes)))
    weight = weight / np.where(exact, 1., relative)
    weight /= weight.sum(axis=1, keepdims=True)
    weight[exact.any(axis=1)] = exact[exact.any(axis=1)]
    weight *= (1 + np.gradient(delay, driver.cadence_s))[:, None]
    row = np.arange(len(delay))
    col = row[:, None] + integer[:, None] + nodes
    valid = (col >= 0) & (col < len(delay))
    row_indices = np.broadcast_to(row[:, None], col.shape)
    return csr_matrix((weight[valid], (row_indices[valid], col[valid])),
                      shape=(len(delay), len(delay)))


class OMSResponseOperator:
    """Project the six directed carrier OMS links through native FastMichelson.

    The time-grid length stays fixed. Padding inside the delay stencil is zero;
    adjoint stencils scatter only to real link samples. Doppler factors and
    nested delay stencils are identical in the forward and transpose maps.
    """

    def __init__(self, driver):
        self.samples = len(driver.time_tcb_s)
        self._channels = []
        native = driver.triangle_tdi({key: np.zeros(self.samples) for key in LINKS})
        for i, j, k in ("123", "231", "312"):
            links = tuple(LINKS.index(key) for key in (i+j, j+i, i+k, k+i))
            paths = (i+j, i+k, i+k+i, i+j+i, i+j+i+k+i, i+k+i+j+i)
            stencils = tuple(delay_stencil(driver, native, path) for path in paths)
            self._channels.append((links, stencils))

    def forward(self, values):
        """Map a (time, 6) array to (time, 3) in native XYZ2 order."""
        x = self._data(values, len(LINKS))
        output = np.empty((self.samples, 3))
        for index, (links, stencils) in enumerate(self._channels):
            ij, ji, ik, ki = links
            front, back, round_back, round_front, plus, minus = stencils
            u = x[:, ij] + front @ x[:, ji]
            v = x[:, ik] + back @ x[:, ki]
            p = round_back @ u + v
            m = round_front @ v + u
            output[:, index] = (plus @ p - p) - (minus @ m - m)
        return output

    def adjoint(self, values):
        """Map a (time, 3) real XYZ2 probe back to the six link streams."""
        y = self._data(values, 3)
        output = np.zeros((self.samples, len(LINKS)))
        for index, (links, stencils) in enumerate(self._channels):
            ij, ji, ik, ki = links
            front, back, round_back, round_front, plus, minus = stencils
            column = y[:, index]
            p = plus.T @ column - column
            m = column - minus.T @ column
            u = round_back.T @ p + m
            v = p + round_front.T @ m
            output[:, ij] += u
            output[:, ji] += front.T @ u
            output[:, ik] += v
            output[:, ki] += back.T @ v
        return output

    def _data(self, values, channels):
        data = np.asarray(values)
        if (data.shape != (self.samples, channels) or data.dtype.kind not in "fiu"
                or not np.isfinite(data).all()):
            raise ValueError(f"Expected finite real time samples with {channels} channels")
        return data
