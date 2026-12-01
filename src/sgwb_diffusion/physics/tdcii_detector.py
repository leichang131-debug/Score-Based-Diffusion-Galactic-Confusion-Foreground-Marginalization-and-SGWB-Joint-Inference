"""Second-generation XYZ and midpoint response for TDC II Triangle orbits."""

import numpy as np


def xyz2_p_strings():
    """Use the released TDIFlyGB convention in X, Y, Z order."""
    from Triangle.TDI import TDIStringManipulation
    from Triangle.TDIFly import TDIFlyGB

    x2 = TDIFlyGB.X2_strings
    y2 = TDIStringManipulation.TDIStringCyc(x2)
    return x2, y2, TDIStringManipulation.TDIStringCyc(y2)


def midpoint_sensitivity(orbit, start_tcb_s, duration_s):
    """Freeze a Triangle orbit at one segment midpoint for spectral calculations."""
    from Triangle.Constants import L_nominal, MOSA_labels, SC_labels
    from Triangle.TDI import MultiChannelSensitivity

    midpoint = start_tcb_s + 0.5 * duration_s
    positions = {key: orbit.Positionfunctions()[key](midpoint) for key in SC_labels}
    arms = {key: orbit.ArmVectorfunctions()[key](midpoint) for key in MOSA_labels}
    delays = {key: float(orbit.LTTfunctions()[key](midpoint)) for key in MOSA_labels}
    return MultiChannelSensitivity(positions, arms, delays, L=L_nominal, S_ACC=0, S_OMS=0)


def snapshot_xyz_tables(sensitivity, frequency_hz, sky_points):
    """Return left-conjugated XYZ responses and unit-amplitude noise transfers.

    Sky points supply longitude, latitude and normalized quadrature weights.
    Tables use Triangle's fractional-frequency convention.
    """
    frequency = np.asarray(frequency_hz, dtype=float)
    operators = [sensitivity.TDI_P_ij(links, frequency) for links in xyz2_p_strings()]
    signal = np.zeros((len(frequency), 3, 3), dtype=np.complex128)
    for lon, lat, weight in sky_points:
        plus, cross = np.moveaxis(np.asarray([
            sensitivity.TDI_response_function_plus_cross(lon, lat, frequency, P_ij=operator)
            for operator in operators
        ]), 1, 0)
        signal += 0.5 * weight * (
            np.einsum("if,jf->fij", plus.conj(), plus)
            + np.einsum("if,jf->fij", cross.conj(), cross)
        )

    tables = {"response": signal}
    for name, acc, oms in (("acc_transfer", 1, 0), ("oms_transfer", 0, 1)):
        acc_oms = type(sensitivity)(sensitivity.Ri, sensitivity.nij, sensitivity.dij,
                                    L=sensitivity.L, S_ACC=acc, S_OMS=oms)
        tables[name] = np.asarray([
            [acc_oms.TDI_noise_CSD(frequency, P_ij=left, Q_ij=right) for right in operators]
            for left in operators
        ]).transpose(2, 0, 1)
    return tables
