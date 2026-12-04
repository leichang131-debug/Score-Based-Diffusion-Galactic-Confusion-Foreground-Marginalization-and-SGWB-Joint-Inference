"""TDC II science-carrier OMS in fractional-frequency TCB link coordinates."""

from dataclasses import dataclass

import numpy as np

LINKS = ("12", "13", "21", "23", "31", "32")


def draw_oms_links(time_tcb_s, cadence_s, amplitude_m, stream_keys):
    """Draw six independent, colored science-carrier link streams on one grid."""
    from Triangle.Noise import InstrumentalPSDs

    time = np.asarray(time_tcb_s)
    if (time.ndim != 1 or len(time) < 4 or not np.isfinite(time).all()
            or not np.isfinite(cadence_s) or cadence_s <= 0
            or not np.allclose(np.diff(time), cadence_s, rtol=0, atol=1e-10)
            or not np.isfinite(amplitude_m) or amplitude_m < 0
            or set(stream_keys) != set(LINKS)
            or len({tuple(key) for key in stream_keys.values()}) != len(LINKS)):
        raise ValueError("Expected a uniform grid and six distinct OMS streams")
    f = np.fft.rfftfreq(len(time), cadence_s)
    stop = (len(time) + 1) // 2
    psd = np.zeros_like(f)
    psd[1:stop] = InstrumentalPSDs().PSD_RO(f[1:stop], sro=amplitude_m)
    result = {}
    for link in LINKS:
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(stream_keys[link])))
        white = rng.standard_normal(len(time)) / np.sqrt(2 * cadence_s)
        result[link] = np.fft.irfft(np.fft.rfft(white) * np.sqrt(psd), n=len(time))
    return result, psd


def fixed_oms_envelope(time_tcb_s, scenario):
    """Evaluate the frozen log-sinusoid on absolute TCB timestamps."""
    angle = (2 * np.pi * (np.asarray(time_tcb_s) - scenario["anchor_tcb_s"])
             / scenario["period_s"] + scenario["phase_rad"])
    return np.exp(scenario["log_amplitude"] * np.sin(angle))


@dataclass(frozen=True)
class OMSLinkTDI:
    """Project science-carrier measurements on a continuous TCB grid to XYZ2.

    Injection is at the synchronized science carrier before Xi/Eta. All
    auxiliary readouts are zero for this isolated OMS operator. Input and
    output are fractional frequency, so the constant carrier scale cancels.
    """

    time_tcb_s: np.ndarray
    cadence_s: float
    delays: dict
    order: int = 31

    @classmethod
    def from_orbit(cls, orbit, time_tcb_s, cadence_s, order=31):
        time = np.asarray(time_tcb_s, dtype=float)
        if (time.ndim != 1 or len(time) < order + 2
                or not np.isfinite(time).all() or not np.isfinite(cadence_s)
                or cadence_s <= 0 or not np.allclose(np.diff(time), cadence_s, rtol=0, atol=1e-10)):
            raise ValueError("Expected continuous, uniformly sampled TCB times")
        functions = orbit.LTTfunctions()
        for link in LINKS:
            nodes = orbit.LTT_time_int[link]
            if not nodes[0] <= time[0] < time[-1] <= nodes[-1]:
                raise ValueError(f"TCB grid exceeds orbit support for link {link}")
        delays = {link: np.asarray(functions[link](time), dtype=float) for link in LINKS}
        if any(value.shape != time.shape or not np.isfinite(value).all()
               or np.any(value <= 0) for value in delays.values()):
            raise ValueError("Invalid orbital light-travel times")
        return cls(time, cadence_s, delays, order)

    def triangle_tdi(self, science_carrier):
        from Triangle.Data import MOSADict
        from Triangle.TDI import TDI

        def zero():
            return MOSADict({link: np.zeros_like(self.time_tcb_s) for link in LINKS})

        measurements = dict(sci_c=MOSADict(science_carrier), ref_c=zero(), tm_c=zero())
        return TDI(measurements, MOSADict(self.delays), fsample=1 / self.cadence_s, order=self.order)

    def project(self, links, amplitude=None):
        """Apply a length-N envelope (shared or keyed by link) before TDI."""
        if set(links) != set(LINKS) or (isinstance(amplitude, dict) and set(amplitude) != set(LINKS)):
            raise ValueError("Exactly six directed OMS links are required")
        science_carrier = {}
        for link in LINKS:
            data = np.asarray(links[link])
            if (data.shape != self.time_tcb_s.shape or data.dtype.kind not in "fiu"
                    or not np.isfinite(data).all()):
                raise ValueError(f"Invalid OMS data on link {link}")
            if amplitude is None:
                science_carrier[link] = data.astype(float, copy=True)
                continue
            a = np.asarray(amplitude[link] if isinstance(amplitude, dict) else amplitude)
            if (a.shape != data.shape or a.dtype.kind not in "fiu"
                    or not np.isfinite(a).all() or np.any(a <= 0)):
                raise ValueError(f"Invalid OMS amplitude on link {link}")
            science_carrier[link] = data.astype(float, copy=False) * a
        tdi = self.triangle_tdi(science_carrier)
        tdi.CalculateXi(doppler=True)
        tdi.CalculateEta(doppler=True)
        tdi.FastMichelson(doppler=True, channel="XYZ")
        return np.column_stack([tdi.measurements[key] for key in ("X2", "Y2", "Z2")])
