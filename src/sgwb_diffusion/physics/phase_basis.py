"""Noise-free, batched phase quadratures for the fixed equal-arm TDI pilot."""

import numpy as np
from scipy.sparse import csr_matrix, eye


def _shift_operator(shifts, order):
    """Matrix form of Triangle's vector-shift Lagrange interpolation."""
    count = len(shifts)
    if np.all(shifts == 0):
        return eye(count, format="csr")
    offset = np.floor(shifts).astype(int)
    frac = shifts - offset
    half = (order + 1) // 2
    taps = np.zeros((order + 1, count))
    factor = frac * (1 - frac)
    for j in range(1, half):
        factor *= -(1 - j / half) / (1 + j / half)
        taps[half - 1 - j] = factor / (j + frac)
        taps[half + j] = factor / (j + 1 - frac)
    taps[half - 1], taps[half] = 1 - frac, frac
    for j in range(2, half):
        taps *= 1 - (frac / j) ** 2
    taps *= (1 + frac) * (1 - frac / half)
    cols = (np.arange(count) + offset)[:, None] + np.arange(order + 1) - (half - 1)
    rows = np.broadcast_to(np.arange(count)[:, None], cols.shape)
    keep = (cols >= 0) & (cols < count)
    return csr_matrix((taps.T[keep], (rows[keep], cols[keep])), shape=(count, count))


class DailyPhaseBasis:
    """Precompute the daily noise-free time-delay maps for bounded source batches."""

    def __init__(self, orbit, observation, start):
        from Triangle.Constants import F_LASER, MOSA_labels, SC_labels
        from Triangle.Data import MOSADict
        from Triangle.TDI import TDI

        self.orbit, self.start, self.obs = orbit, start, observation
        self.links = tuple(MOSA_labels)
        self.fs = observation["sample_rate_hz"]
        self.count = observation["raw_samples_per_segment"]
        self.laser = F_LASER
        order = observation["td_delay_interpolation_order"]
        times = np.arange(self.count) / self.fs
        self.tcb = {key: orbit.TCBinTPSfunctions[key](times) for key in SC_labels}
        self.tps_shifts = {key: _shift_operator(self.fs * orbit.TPSwrtTCBfunctions[key](times), order)
                           for key in SC_labels}
        self.tps_jacobian = {key: orbit.TPSinTCBfunctions[key].derivative()(times) for key in SC_labels}
        delays = MOSADict({key: orbit.LTTfunctions()[key](times) for key in self.links})
        template = TDI({"eta": delays}, delays, self.fs, order=order)
        paths = ("12", "13", "131", "121", "12131", "13121",
                 "23", "21", "212", "232", "23212", "21232",
                 "31", "32", "323", "313", "31323", "32313")
        self.delays = {}
        for path in paths:
            shift = template.CalculateNestedDelayTime(path)
            self.delays[path] = (_shift_operator(shift * self.fs, order),
                                 1 + np.gradient(shift, 1 / self.fs))

    def project(self, binaries):
        from Triangle.GW import GW

        link = {key: np.empty((self.count, len(binaries)), dtype=complex) for key in self.links}
        for i, binary in enumerate(binaries):
            phase = binary.waveform(self.start)._phase
            cos_i = np.cos(binary.inclination)

            class ComplexPolarizations:
                def hpfunc(self, times):
                    return binary.amplitude * (1 + cos_i**2) * np.exp(1j * phase(times))

                def hcfunc(self, times):
                    return -2j * binary.amplitude * cos_i * np.exp(1j * phase(times))

            waveform = GW(orbit=self.orbit, ext_params=[binary.longitude, binary.latitude, binary.polarization],
                          GWwaveform=ComplexPolarizations())
            projected = waveform.CalculateResponse(self.tcb)
            for key in self.links:
                link[key][:, i] = projected[key]

        # With noise and laser offsets zero, Xi and Eta equal the TCB sci carrier.
        for key in self.links:
            receiver = key[0]
            corrected = self.tps_shifts[receiver] @ (self.laser * link[key])
            link[key] = corrected * self.tps_jacobian[receiver][:, None]

        def delay(path, signal):
            matrix, doppler = self.delays[path]
            return (matrix @ signal) * doppler[:, None]

        outputs = []
        for a, b, c in (("1", "2", "3"), ("2", "3", "1"), ("3", "1", "2")):
            p = delay(a+b, link[b+a]) + link[a+b]
            m = delay(a+c, link[c+a]) + link[a+c]
            p1 = delay(a+c+a, p) + m
            m1 = delay(a+b+a, m) + p
            outputs.append(delay(a+b+a+c+a, p1) + m1 - (delay(a+c+a+b+a, m1) + p1))
        return np.stack(outputs, axis=-1)
