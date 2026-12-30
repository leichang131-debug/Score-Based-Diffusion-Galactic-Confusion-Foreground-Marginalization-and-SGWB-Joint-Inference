"""Fixed weights, provenance and stage admission for synthetic D2 round three."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from tdcii_v194_d2_r2_common import adam_bounds, digest, read_json, require, write_json


PROTOCOL_SHA256 = "b3c6d386a1d261536ede633bf967774220367735e4d8aed4adf142370f7895a9"
SELECTION_SCHEMA = "tdcii-v194-d2-round3-candidate-lock-v1"
SCRIPTS = {
    "gram": "verify-tdcii-v194-d2-r3-gram.py",
    "calculus": "verify-tdcii-v194-d2-r3-calculus.py",
    "runner": "verify-tdcii-v194-d2-r3-runner.py",
}


def load_protocol(path):
    require(digest(path) == PROTOCOL_SHA256, "D2 round 3 protocol fingerprint differs")
    protocol = read_json(path)
    for name, pin in protocol["input_sha256"].items():
        require(digest(name) == pin, f"Changed frozen D2 input: {name}")
    return protocol


def stream_key(protocol, role):
    require(role in {"gram", "calculus", "development", "confirmation"}, "Unregistered D2 round 3 stream")
    return [protocol["streams"]["root"], protocol["streams"][role]]


def rng_for(protocol, role):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(stream_key(protocol, role))))


def raw_weights(b, masks, radius, training):
    """Coefficients before episode-level matching, row by row in the fixed chart."""
    b = np.asarray(b, dtype=np.float64)
    require(b.ndim == 2 and b.shape[1] == 256 and np.isfinite(b).all(), "Expected finite 256-axis label rows")
    blocks = training["block_shares"]
    require(masks.keys() == blocks.keys(), "Missing registered axis mask")
    for mark in masks.values():
        require(mark.dtype == np.bool_ and mark.shape == (256,), "Invalid axis mask")
    require(np.all(np.stack(list(masks.values())).sum(axis=0) == 1), "Axis masks must form a partition")
    u = np.zeros_like(b) if radius is None else np.asarray(radius, dtype=np.float64)
    require(u.shape == b.shape and np.isfinite(u).all() and np.min(u) >= 0, "Invalid label radius")
    floor = training["squared_floor"]
    with np.errstate(over="raise", invalid="raise"):
        b2, u2 = b*b, u*u
        center = np.maximum(b2.sum(axis=1, keepdims=True), floor)
        uniform = np.broadcast_to(1 / np.maximum(center, 256*floor), b.shape).copy()
        legacy = training["legacy_eta"] / (256*np.maximum(np.maximum(b2, u2), np.maximum(floor, center/256)))
        q = np.zeros_like(b)
        for block, weight in blocks.items():
            mark = masks[block]
            n = int(mark.sum())
            if n:
                local = np.maximum(b2[:, mark].sum(axis=1, keepdims=True) / n, floor)
                q[:, mark] = weight / (n*np.maximum(np.maximum(b2[:, mark], u2[:, mark]), local))
    return {"uniform": uniform, "legacy_relative": legacy, "stratified_symmetric": q,
            "stratified_one_sided": q.copy()}


def effective_weights(q, b, match, training):
    require(math.isfinite(match) and match >= 0 and q.shape == b.shape and np.isfinite(q).all()
            and np.all(q >= 0), "Invalid fit-only gradient matching input")
    center = np.maximum(np.square(b).sum(axis=1, keepdims=True), training["squared_floor"])
    spectral_ratio = float(np.max(center*q))
    cap = training["effective_weight_cap"]
    cap_multiplier = float(np.nextafter(cap/spectral_ratio, 0.)) if spectral_ratio > 0 else match
    multiplier = min(match, cap_multiplier)
    output = multiplier*q
    require(float(np.max(center*output)) <= cap + 8*np.finfo(float).eps, "Effective weight cap exceeded")
    return output, multiplier, cap_multiplier


def engineering_record(protocol, bundle, script_dir=None):
    bundle = Path(bundle)
    source = Path(__file__).parent if script_dir is None else Path(script_dir)
    rows = {}
    for role in ("gram", "calculus"):
        path = bundle / f"{role}.json"
        data = read_json(path)
        code = digest(source/SCRIPTS[role])
        require(data["protocol_sha256"] == PROTOCOL_SHA256 and data["implementation_sha256"] == code
                and data["passed"] is True and data["held"] == protocol["held"]
                and data["stream_key"] == stream_key(protocol, role), f"{role} is missing a valid engineering pass")
        if role == "gram":
            require(data["old_historical_gate_passed"] is False, "Previous Gram verdict changed")
        rows[role] = {"file": path.name, "sha256": digest(path), "implementation_sha256": code}
    names = [SCRIPTS["runner"], "tdcii_v194_d2_r3_common.py", "tdcii_v194_d2_r3_selection.py"]
    return {"schema": "tdcii-v194-d2-round3-engineering-advance-v1", "protocol_sha256": PROTOCOL_SHA256,
            "engineering": rows, "code_sha256": {name: digest(source/name) for name in names},
            "may_open_development": True, "previous_failures_preserved": True, "held": protocol["held"]}


def validate_advance(path, protocol):
    path = Path(path)
    signed = read_json(path)
    require(signed == engineering_record(protocol, path.parent), "Changed D2 engineering advance")
    return signed


def validate_selection(path, protocol, advance):
    from tdcii_v194_d2_r3_selection import selection_record

    path, advance = Path(path), Path(advance)
    require(path.parent.resolve() == advance.parent.resolve(), "Confirmation bundle differs")
    saved = read_json(path)
    require(saved == selection_record(protocol, advance), "Changed D2 round 3 selection lock")
    require(saved["status"] == "candidate_locked", "No qualifying locked positive candidate; confirmation remains sealed")
    return saved
