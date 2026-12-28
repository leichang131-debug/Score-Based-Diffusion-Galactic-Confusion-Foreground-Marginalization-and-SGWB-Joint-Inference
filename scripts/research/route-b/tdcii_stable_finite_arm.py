"""Load frozen higher-precision finite-arm kernel and normalize provider layout."""
import ctypes
from pathlib import Path

import numpy as np


class StableFiniteArm:
    """Evaluate both frozen orbit providers with one double-double scalar kernel."""

    def __init__(self, library, terms, times, start):
        self.library = ctypes.CDLL(str(Path(library).resolve()))
        self.evaluate = self.library.tdcii_render_dd
        double_ptr = ctypes.POINTER(ctypes.c_double)
        int_ptr = ctypes.POINTER(ctypes.c_int)
        self.evaluate.argtypes = [
            double_ptr, ctypes.c_size_t, double_ptr, ctypes.c_size_t, ctypes.c_double,
            double_ptr, int_ptr, double_ptr, ctypes.c_size_t, double_ptr,
        ]
        self.evaluate.restype = ctypes.c_int
        self.times = np.ascontiguousarray(times, dtype=np.float64)
        self.start = float(start)
        # Accept previous high-precision Link dataclasses and EqualArmCW LinkTerm,
        # preserving original construction and term order for both.
        def entry(t, name, alternative):
            return getattr(t, name) if hasattr(t, name) else getattr(t, alternative)

        self.geometry = np.ascontiguousarray([
            np.column_stack([
                term.arm, term.polarization_arm,
                entry(term, "receiver_delay", "delay_to_receiver"),
                entry(term, "sender_delay", "delay_to_sender"),
                entry(term, "receiver_position_s", "receiver_position"),
                entry(term, "sender_position_s", "sender_position"),
            ])[:len(self.times)]
            for term in terms
        ], dtype=np.float64)
        self.channels = np.ascontiguousarray([term.channel for term in terms], dtype=np.intc)
        self.signs = np.ascontiguousarray([term.sign for term in terms], dtype=np.float64)
        if (self.times.ndim != 1 or not len(self.times) or not len(self.channels)
                or self.geometry.shape != (len(terms), len(self.times), 14)
                or not np.isfinite(self.geometry).all() or not np.isfinite(self.times).all()
                or not np.isfinite(self.start)):
            raise ValueError("Invalid frozen coordinate or link terms")

    def render(self, rows):
        data = np.ascontiguousarray(rows, dtype=np.float64)
        if (data.ndim != 2 or data.shape[1] != 9 or not len(data)
                or not np.isfinite(data).all() or np.any(data[:, :2] <= 0)):
            raise ValueError("Invalid native source rows")
        out = np.empty((len(data), len(self.times), 3, 4), dtype=np.float64)
        dp, ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
        code = self.evaluate(
            data.ctypes.data_as(dp), len(data), self.times.ctypes.data_as(dp),
            len(self.times), self.start, self.geometry.ctypes.data_as(dp),
            self.channels.ctypes.data_as(ip), self.signs.ctypes.data_as(dp),
            len(self.channels), out.ctypes.data_as(dp),
        )
        if code or not np.isfinite(out).all():
            raise ArithmeticError(f"Finite-arm response not computed within frozen domain: {code}")
        return out
