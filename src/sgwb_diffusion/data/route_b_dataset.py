"""Versioned Route B observation manifests and split-limited readers."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .route_b_features import unpack_xyz

SPLITS = ("train", "validation", "locked_test")


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_manifest(path):
    return validate_manifest(json.loads(Path(path).read_text()))


def validate_manifest(manifest):
    """Check the shared schema, observation identities and random streams."""
    rows = manifest["observations"]
    namespaces = manifest["seed_namespaces"]
    if (manifest["schema_version"] != 1 or set(namespaces) != set(SPLITS)
            or len(set(namespaces.values())) != len(SPLITS)
            or len({row["id"] for row in rows}) != len(rows)):
        raise ValueError("Invalid observation manifest or overlapping identities")
    streams = set()
    for row in rows:
        namespace = namespaces.get(row["split"])
        keys = [tuple(key) for key in row["streams"].values()]
        if (namespace is None or len(set(keys)) != len(keys)
                or any(len(key) != 4 or key[0] != namespace or key in streams for key in keys)):
            raise ValueError(f"Overlapping or invalid random streams for {row['id']}")
        streams.update(keys)
    return manifest


def load_member(manifest_path, row, member="P", *, include_training_truth=False):
    """Read a named member. Locked observations have no training-label path."""
    if member not in ("P", "G_matched"):
        raise ValueError("Unsupported observation member")
    if include_training_truth and row["split"] not in ("train", "validation"):
        raise ValueError("Locked observation labels are unavailable to this loader")
    root = Path(manifest_path).resolve().parent
    path = root / row["archive"]
    if sha256(path) != row["sha256"]:
        raise ValueError(f"Observation hash mismatch for {row['id']}")
    with np.load(path, allow_pickle=False) as archive:
        packed = archive[member]
    unpack_xyz(packed)
    if not include_training_truth:
        return packed
    truth = root / row["label"]
    if sha256(truth) != row["label_sha256"]:
        raise ValueError(f"Label hash mismatch for {row['id']}")
    theta = np.asarray(json.loads(truth.read_text())["theta_code"], dtype=np.float64)
    if theta.shape != (10,) or not np.isfinite(theta).all():
        raise ValueError(f"Invalid label for {row['id']}")
    return packed, theta
