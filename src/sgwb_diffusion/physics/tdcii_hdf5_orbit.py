"""Reception-time TDC II HDF5 ephemeris for TDIFly and spectral snapshots."""

import h5py
import numpy as np
from scipy.interpolate import CubicSpline, interp1d


class Hdf5ReceptionOrbit:
    """Expose the subset of the Triangle orbit protocol used by TDIFly."""

    def __init__(self, path):
        from Triangle.Constants import MOSA_labels, SC_labels

        with h5py.File(path, "r") as file:
            group = file["tcb"]
            self.time = group["t"][:]
            positions = {key: np.column_stack([group[f"sc_{key}"][axis] for axis in "xyz"]) for key in SC_labels}
            delays = {key: group[f"l_{key}"]["tt"] for key in MOSA_labels}
        if (self.time.ndim != 1 or self.time.size < 4 or not np.isfinite(self.time).all()
                or not np.all(np.diff(self.time) > 0)):
            raise ValueError("Expected an increasing, finite TCB orbit grid")
        for values in positions.values():
            if values.shape != (self.time.size, 3) or not np.isfinite(values).all():
                raise ValueError("Invalid spacecraft positions in HDF5 orbit")
        for values in delays.values():
            if values.shape != self.time.shape or not np.isfinite(values).all() or np.any(values <= 0):
                raise ValueError("Invalid directed light times in HDF5 orbit")

        self._positions = {key: interp1d(self.time, value, axis=0, kind="cubic", bounds_error=True)
                           for key, value in positions.items()}
        self._velocities = {key: CubicSpline(self.time, value, axis=0).derivative()
                            for key, value in positions.items()}
        self._delays = {key: interp1d(self.time, value, kind="cubic", bounds_error=True)
                        for key, value in delays.items()}
        self._arms = {key: self._arm_function(key) for key in MOSA_labels}

    def _arm_function(self, link):
        from Triangle.Constants import C

        receive = self._positions[link[0]]
        velocity = self._velocities[link[0]]
        send = self._positions[link[1]]
        delay = self._delays[link]

        def arm(tcb):
            tcb = np.asarray(tcb)
            emission = tcb - delay(tcb)
            vector = receive(emission) - send(emission)
            direction = vector / np.linalg.norm(vector, axis=-1, keepdims=True)
            velocity_at_emission = velocity(emission)
            projected = np.sum(velocity_at_emission * direction, axis=-1, keepdims=True)
            return direction + (velocity_at_emission - direction * projected) / C

        return arm

    def Positionfunctions(self):
        return self._positions

    def LTTfunctions(self):
        return self._delays

    def ArmVectorfunctions(self):
        return self._arms
