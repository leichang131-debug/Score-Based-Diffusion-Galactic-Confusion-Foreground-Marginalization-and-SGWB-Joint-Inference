"""Shared daily Taiji detector and second-generation XYZ TDI interface."""

import numpy as np


def simulate_daily_xyz(orbit, waves, observation, *, acc_noise=False, oms_noise=False):
    """Project supplied waves and selected instrument noises to XYZ in Hz."""
    from Triangle.Constants import L_nominal
    from Triangle.Interferometer import Interferometers, TPStoTCB
    from Triangle.Noise import InstrumentalPSDs
    from Triangle.Offset import OffsetFunctions
    from Triangle.TDI import TDI

    fs = observation["sample_rate_hz"]
    count = observation["raw_samples_per_segment"]
    order = observation["td_delay_interpolation_order"]
    ifo = Interferometers(size=count, fsample=fs, time_frame="ProperTime",
                          acc_noise=acc_noise, ro_noise=oms_noise, laser_noise=False,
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
