"""Frozen protocol, Adam bounds and stage admission for synthetic D2 round 2."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np


PROTOCOL_SHA256 = "34bdea016e0486ec5cb72d21a033fa06459eaf0bcf78a8ea59567ba708d94f6f"
ADVANCE_SCHEMA = "tdcii-v194-d2-round2-engineering-advance-v1"
SELECTION_SCHEMA = "tdcii-v194-d2-round2-candidate-lock-v1"
STAGE_SCRIPTS = {
    "adam": "verify-tdcii-v194-d2-r2-adam.py",
    "gram": "verify-tdcii-v194-d2-r2-gram.py",
    "weak": "verify-tdcii-v194-d2-r2-weak.py",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_bytes())


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def load_protocol(path):
    require(digest(path) == PROTOCOL_SHA256, "D2 round 2 protocol fingerprint differs")
    protocol = read_json(path)
    for name, expected in protocol["input_sha256"].items():
        require(digest(name) == expected, f"Frozen D2 round 2 input differs: {name}")
    return protocol


def adam_bounds(settings):
    beta1, beta2 = settings["betas"]
    bounds = [0.]
    for step in range(1, settings["updates"] + 1):
        first = [(1-beta1)*beta1**j/(1-beta1**step) for j in range(step)]
        second = [(1-beta2)*beta2**j/(1-beta2**step) for j in range(step)]
        factor = math.sqrt(math.fsum(a*a/b for a,b in zip(first,second,strict=True)))
        bounds.append(settings["learning_rate"]*factor)
    return np.asarray(bounds)


def rng_for(protocol, role):
    streams = protocol["streams"]
    require(role != "root" and role in streams, "Unregistered D2 stream")
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([streams["root"], streams[role]])))


def stream_key(protocol, role):
    streams = protocol["streams"]
    return [streams["root"], streams[role]]


def engineering_record(protocol, bundle_dir, script_dir):
    base = Path(bundle_dir)
    sources = Path(script_dir)
    stages = {}
    for stage in ("adam", "gram"):
        path = base / f"{stage}.json"
        receipt = read_json(path)
        require(receipt["protocol_sha256"] == PROTOCOL_SHA256 and receipt["passed"] is True,
                f"{stage} engineering acceptance has not passed")
        if stage == "adam":
            require(receipt["scope"] == "synthetic_deterministic_toys" and
                    receipt["exact_fresh_process_recovery"] is True, "Adam toy recovery required")
        else:
            require(receipt["held"] == protocol["held"] and receipt["old_historical_gate_passed"] is False and
                    receipt["synthetic_stream"] == stream_key(protocol, "gram"),
                    "Gram scope or original failure marker changed")
        script_pin = digest(sources / STAGE_SCRIPTS[stage])
        require(receipt["implementation_sha256"] == script_pin, f"Changed {stage} implementation")
        stages[stage] = {"file": path.name, "sha256": digest(path), "implementation_sha256": script_pin}
    return {"schema": ADVANCE_SCHEMA, "protocol_sha256": PROTOCOL_SHA256, "scope": "synthetic_only",
            "engineering": stages, "weak_development_may_start": True,
            "weak_implementation_sha256": digest(sources / STAGE_SCRIPTS["weak"]),
            "common_implementation_sha256": digest(sources / "tdcii_v194_d2_r2_common.py"),
            "selection_implementation_sha256": digest(sources / "tdcii_v194_d2_r2_selection.py"),
            "previous_weak_and_gram_and_adam_failures_preserved": True, "held": protocol["held"]}


def validate_advance(path, protocol, script_dir=None):
    path = Path(path)
    sources = Path(__file__).resolve().parent if script_dir is None else Path(script_dir)
    signed = read_json(path)
    require(signed == engineering_record(protocol, path.parent, sources), "Engineering advance receipt changed")
    return signed


def validate_selection(path, protocol, advance_path):
    from tdcii_v194_d2_r2_selection import selection_record

    path = Path(path)
    advance = Path(advance_path)
    require(path.parent.resolve() == advance.parent.resolve(), "Selection and engineering receipts must share a bundle")
    selection = read_json(path)
    require(selection == selection_record(protocol, advance), "Unrecognized or changed synthetic selection")
    require(selection["status"] == "candidate_locked", "No positive candidate and sample size locked; confirmation remains sealed")
    return selection
