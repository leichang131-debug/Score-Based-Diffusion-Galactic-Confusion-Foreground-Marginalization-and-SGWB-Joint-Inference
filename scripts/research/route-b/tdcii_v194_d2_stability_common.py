"""Frozen inputs and scale rules for the v1.9.4 synthetic D2 follow-up."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


PROTOCOL_SHA256 = "7b37b3ae3941fc495f651afeab241baee0679bb19449c03a3c30bc5ff6ac2412"
SELECTION_SCHEMA = "tdcii-v194-d2-synthetic-development-lock-v1"
SQUARED_FLOOR = 1e-12


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_bytes())


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def load_protocol(path):
    require(digest(path) == PROTOCOL_SHA256, "D2 stability protocol fingerprint differs")
    protocol = read_json(path)
    for name, expected in protocol["input_sha256"].items():
        require(digest(name) == expected, f"Frozen D2 input differs: {name}")
    return protocol


def axis_weight_array(b, label_radius=None):
    """Evaluate the fixed upper bound on weights for arrays with axis last."""
    b = np.asarray(b, dtype=np.float64)
    require(b.ndim >= 1 and b.shape[-1] == 256 and np.isfinite(b).all(),
            "Expected 256 finite axis labels")
    u = np.zeros_like(b) if label_radius is None else np.asarray(label_radius, dtype=np.float64)
    require(u.shape == b.shape and np.isfinite(u).all() and np.all(u >= 0),
            "Expected one finite nonnegative radius per axis label")
    with np.errstate(over="raise", invalid="raise"):
        squares = np.square(b)
        center = np.maximum(squares.sum(axis=-1, keepdims=True), SQUARED_FLOOR)
        denominator = np.maximum.reduce((
            squares,
            np.broadcast_to(np.maximum(center / b.shape[-1], SQUARED_FLOOR), b.shape),
            np.square(u),
        ))
    return np.reciprocal(denominator)


def phase_rng(protocol, phase, role):
    rules = protocol["followup"]
    require(phase in rules["phase_keys"] and role in rules["roles"].values(),
            "Unregistered synthetic phase or role")
    key = [rules["synthetic_root"], rules["phase_keys"][phase], role]
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(key)))


def selection_for_phase(path, protocol):
    # Imported only on confirmation to avoid loading selection code in workers that use formulas alone.
    from tdcii_v194_d2_stability_selection import validate_lock

    require(path is not None, "Confirmation requires a frozen development lock")
    return validate_lock(Path(path), protocol)
