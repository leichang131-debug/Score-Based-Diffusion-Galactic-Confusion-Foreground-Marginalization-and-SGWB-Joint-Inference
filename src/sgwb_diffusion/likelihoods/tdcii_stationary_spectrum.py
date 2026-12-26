"""Periodic XYZ spectral tables for the registered TDC II midpoint law.

The arrays here are one-sided fractional-frequency PSDs in the repository's
left-conjugated convention, E[conj(Z_i) Z_j]. The time covariance operator
performs conjugation and sampling-cadence conversion exactly once.
"""

import numpy as np

from sgwb_diffusion.likelihoods.gaussian import spectrum_components
from sgwb_diffusion.physics.tdcii_detector import midpoint_sensitivity, snapshot_xyz_tables
from sgwb_diffusion.physics.tdcii_sgwb import sgwb_xyz_psd


COMPONENTS = ("ACC", "OMS", "AST", "SW")
TABLE_NAMES = ("response", "acc_transfer", "oms_transfer")


def build_stationary_tables(orbit, start_tcb_s, length, cadence_s, latitude_nodes,
                            longitude_nodes):
    """Evaluate the common stationary law at the midpoint of the full window.

    DC and even-length Nyquist are suppressed by the registered generator.
    The time-domain covariance can still have nonzero correlations across days.
    """
    if length < 3 or not np.isfinite(cadence_s) or cadence_s <= 0:
        raise ValueError("Expected positive cadence and a nonempty FFT interior")
    if not np.isfinite(start_tcb_s) or min(latitude_nodes, longitude_nodes) < 1:
        raise ValueError("Expected a finite start epoch and nonempty sky quadrature")
    frequencies = np.fft.rfftfreq(length, cadence_s)
    end = (length + 1) // 2
    nodes, weights = np.polynomial.legendre.leggauss(latitude_nodes)
    sky = [(2 * np.pi * i / longitude_nodes, np.arcsin(x), w / (2 * longitude_nodes))
           for i in range(longitude_nodes) for x, w in zip(nodes, weights, strict=True)]
    sensitivity = midpoint_sensitivity(orbit, start_tcb_s, length * cadence_s)
    sampled = snapshot_xyz_tables(sensitivity, frequencies[1:end], sky)
    tables = {"frequency_hz": frequencies}
    for name in TABLE_NAMES:
        value = np.zeros((len(frequencies), 3, 3), dtype=np.complex128)
        value[1:end] = sampled[name]
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite {name} response")
        tables[name] = value
    return tables


def stationary_component_psds(tables, theta, hubble_si):
    """Evaluate separate physical components in upstream ten-parameter units.

    The response table averages the two polarizations. Each of AST and SW
    sums the two independent per-polarization contributions once.
    """
    theta = np.asarray(theta, dtype=np.float64)
    f = np.asarray(tables["frequency_hz"], dtype=np.float64)
    if theta.shape != (10,) or not np.isfinite(theta).all() or np.any(theta[:2] < 0):
        raise ValueError("Expected finite TDC II parameters and nonnegative noise amplitudes")
    if not np.isfinite(hubble_si) or hubble_si <= 0:
        raise ValueError("Expected a positive finite Hubble constant")
    if f.ndim != 1 or len(f) < 2 or f[0] != 0 or not np.isfinite(f).all() or np.any(np.diff(f) <= 0):
        raise ValueError("Expected increasing nonnegative global FFT frequencies from DC")
    if any(tables[name].shape != (len(f), 3, 3) or not np.isfinite(tables[name]).all()
           for name in TABLE_NAMES):
        raise ValueError("Expected finite XYZ response on every FFT bin")
    if any(np.any(tables[name][0]) for name in TABLE_NAMES):
        raise ValueError("The registered stationary model suppresses DC")
    _, ast, sw = spectrum_components(f[1:], theta)
    response = tables["response"]
    psds = {"ACC": (theta[0] * 1e-15)**2 * tables["acc_transfer"],
            "OMS": (theta[1] * 1e-12)**2 * tables["oms_transfer"],
            "AST": np.zeros_like(response),
            "SW": np.zeros_like(response)}
    for name, omega in (("AST", ast), ("SW", sw)):
        psds[name][1:] = sgwb_xyz_psd(f[1:], omega, response[1:], hubble_si)
    if any(not np.isfinite(psd).all() for psd in psds.values()):
        raise ValueError("Stationary component PSD is not finite")
    return psds
