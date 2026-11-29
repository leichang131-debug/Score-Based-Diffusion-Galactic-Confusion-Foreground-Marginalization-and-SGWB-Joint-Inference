"""Sangria detached-binary polarizations evaluated at retarded SSB times."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SangriaBinary:
    amplitude: float
    frequency: float
    frequency_derivative: float
    initial_phase: float
    inclination: float
    longitude: float
    latitude: float
    polarization: float

    @classmethod
    def from_record(cls, row):
        """Load one validated record from the Sangria detached catalogue."""
        return cls(float(row["Amplitude"]), float(row["Frequency"]),
                   float(row["FrequencyDerivative"]), float(row["InitialPhase"]),
                   float(row["Inclination"]), float(row["EclipticLongitude"]),
                   float(row["EclipticLatitude"]), float(row["Polarization"]))

    def waveform(self, segment_start_seconds: float):
        """Return the callable interface consumed by Triangle.GW.GW."""
        return SangriaPolarizations(self, segment_start_seconds)


@dataclass(frozen=True)
class SangriaPolarizations:
    binary: SangriaBinary
    segment_start_seconds: float

    def _phase(self, local_time):
        time = np.asarray(local_time) + self.segment_start_seconds
        p = self.binary
        return 2 * np.pi * (p.frequency + 0.5 * p.frequency_derivative * time) * time - p.initial_phase

    def hpfunc(self, local_time):
        p = self.binary
        return p.amplitude * (1 + np.cos(p.inclination)**2) * np.cos(self._phase(local_time))

    def hcfunc(self, local_time):
        p = self.binary
        return 2 * p.amplitude * np.cos(p.inclination) * np.sin(self._phase(local_time))


def simulate_td_dwd_xyz(orbit, binaries, segment_start_seconds, observation):
    """Generate one coherent, noise-free XYZ TDI segment in Hz."""
    from Triangle.Constants import L_nominal
    from Triangle.GW import GW
    from Triangle.Interferometer import Interferometers, TPStoTCB
    from Triangle.Noise import InstrumentalPSDs
    from Triangle.Offset import OffsetFunctions
    from Triangle.TDI import TDI

    fs = observation["sample_rate_hz"]
    count = observation["raw_samples_per_segment"]
    order = observation["td_delay_interpolation_order"]
    waves = [GW(orbit=orbit, ext_params=[p.longitude, p.latitude, p.polarization],
                GWwaveform=p.waveform(segment_start_seconds)) for p in binaries]
    if not waves:
        raise ValueError("Expected at least one DWD source")
    ifo = Interferometers(size=count, fsample=fs, time_frame="ProperTime",
                          acc_noise=False, ro_noise=False, laser_noise=False,
                          clock_noise=False, ob_noise=False, bl_noise=False,
                          op_noise=False, ranging_noise=False, modulation_noise=False,
                          orbit_class=orbit, offset_class=OffsetFunctions(laser_flag=False, clock_flag=False),
                          noise_class=InstrumentalPSDs(L=L_nominal), gw_class=waves,
                          fplan=None, order=order, pool=None, clean_memory=True)
    ifo.SimulateInterferometers()
    measurements = TPStoTCB(ifo.OutputMeasurements(mode="decomposed"), orbit_class=orbit, order=order)
    ifo.clean()
    tdi = TDI(measurements=measurements, delays=measurements["ltt"], fsample=fs, order=order)
    tdi.CalculateXi(doppler=True)
    tdi.CalculateEta(doppler=True)
    tdi.FastMichelson(doppler=True, channel="AET")
    return np.column_stack([tdi.measurements[key] for key in observation["tdi_measurements"]])
