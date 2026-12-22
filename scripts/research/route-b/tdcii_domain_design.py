"""Frozen layered parameter design and domain-aware finite differences for 02.7."""

import numpy as np


SPLITS = ("train", "tune", "development_holdout")
N_PARAMS = 10
BASE_QUANTILE = (0.15, 0.85)
FACE_COUNTS = (10, 10, 20)
GALACTIC_DIRECTION = np.array([-0.21, 0.29])
GALACTIC_STEP = (0.15, 0.25)


def _bounds(bounds):
    values = np.asarray(bounds, dtype=float)
    if values.shape == (2, N_PARAMS):
        values = values.T
    if (
        values.shape != (N_PARAMS, 2)
        or not np.isfinite(values).all()
        or np.any(values[:, 0] >= values[:, 1])
    ):
        raise ValueError("Expected ten increasing finite bounds")
    return values


def _within(values, lower, upper):
    scale = np.maximum(1.0, np.maximum(np.abs(lower), np.abs(upper)))
    slack = 8.0 * np.finfo(float).eps * scale
    return (values >= lower - slack) & (values <= upper + slack)


def _counts(layer, design):
    default = FACE_COUNTS if layer["name"] == "prior_faces" else design["counts"]
    counts = np.asarray(layer.get("counts", default))
    if (
        counts.shape != (len(SPLITS),)
        or not np.issubdtype(counts.dtype, np.integer)
        or np.any(counts <= 0)
    ):
        raise ValueError(f"Invalid split counts in layer {layer['name']}")
    if layer["name"] == "prior_faces" and tuple(counts) != FACE_COUNTS:
        raise ValueError("Prior faces require [10, 10, 20] centers by split")
    return counts


def _coordinate_ranges(layer, bounds):
    low, high = bounds.T
    span = high - low
    quantiles = np.tile(BASE_QUANTILE, (N_PARAMS, 1))
    for key, interval in layer.get("q_ranges", {}).items():
        index = int(key)
        endpoints = np.asarray(interval, dtype=float)
        if (
            not 0 <= index < N_PARAMS
            or endpoints.shape != (2,)
            or not np.isfinite(endpoints).all()
            or not 0.0 <= endpoints[0] <= endpoints[1] <= 1.0
        ):
            raise ValueError(f"Invalid quantile range for coordinate {key}")
        quantiles[index] = endpoints
    coordinates = low[:, None] + span[:, None] * quantiles
    for key, interval in layer.get("code_ranges", {}).items():
        index = int(key)
        endpoints = np.asarray(interval, dtype=float)
        if (
            not 0 <= index < N_PARAMS
            or endpoints.shape != (2,)
            or not np.isfinite(endpoints).all()
            or endpoints[0] > endpoints[1]
            or np.any(endpoints < low[index])
            or np.any(endpoints > high[index])
        ):
            raise ValueError(f"Invalid parameter range for coordinate {key}")
        coordinates[index] = endpoints
    return coordinates


def _galactic_line(layer, design, bounds):
    if "galactic_side" not in layer:
        return None
    side = layer["galactic_side"]
    anchor = np.asarray(design["galactic_anchor"], dtype=float)
    if side not in (-1, 1) or anchor.shape != (N_PARAMS,) or not np.isfinite(anchor).all():
        raise ValueError("Invalid Galactic anchor or side")
    direction = side * GALACTIC_DIRECTION
    endpoints = anchor[4:6] + np.asarray(GALACTIC_STEP)[:, None] * direction
    if not _within(endpoints, bounds[4:6, 0], bounds[4:6, 1]).all():
        raise ValueError("Galactic direction leaves the prior within the registered interval")
    return anchor[4:6], direction


def _face_ids(offset, size):
    return np.arange(offset, offset + size, dtype=int) % (2 * N_PARAMS)


def make_centers(cfg):
    """Return parameter rows, zero-based layer IDs and zero-based split IDs."""
    design = cfg["design"]
    bounds = _bounds(design["bounds"])
    streams = design["streams"]["centers"]
    if len(streams) != len(SPLITS) or len(set(streams)) != len(SPLITS):
        raise ValueError("Register distinct center streams for all three splits")
    layers = design["layers"]
    if not layers or len({layer["name"] for layer in layers}) != len(layers):
        raise ValueError("Register at least one layer and use unique layer names")

    theta_rows, layer_ids, split_ids = [], [], []
    for layer_id, layer in enumerate(layers):
        ranges = _coordinate_ranges(layer, bounds)
        galactic = _galactic_line(layer, design, bounds)
        counts = _counts(layer, design)
        offset = 0
        for split_id, (stream, size) in enumerate(zip(streams, counts, strict=True)):
            rng = np.random.default_rng([int(stream), layer_id])
            unit = rng.random((size, N_PARAMS))
            theta = ranges[:, 0] + unit * (ranges[:, 1] - ranges[:, 0])
            if galactic is not None:
                anchor, direction = galactic
                step = GALACTIC_STEP[0] + unit[:, 4] * (GALACTIC_STEP[1] - GALACTIC_STEP[0])
                theta[:, 4:6] = anchor + step[:, None] * direction
            if layer["name"] == "prior_faces":
                faces = _face_ids(offset, size)
                theta[np.arange(size), faces // 2] = bounds[faces // 2, faces % 2]
            theta_rows.append(theta)
            layer_ids.append(np.full(size, layer_id, dtype=int))
            split_ids.append(np.full(size, split_id, dtype=int))
            offset += size
    return np.concatenate(theta_rows), np.concatenate(layer_ids), np.concatenate(split_ids)


def layer_coverage(theta, layer, split, cfg):
    """Check registered membership and report realized coverage for each split."""
    design = cfg["design"]
    bounds = _bounds(design["bounds"])
    theta, layer, split = np.asarray(theta), np.asarray(layer), np.asarray(split)
    layers = design["layers"]
    if (
        theta.ndim != 2
        or theta.shape[1] != N_PARAMS
        or layer.shape != theta.shape[:1]
        or split.shape != theta.shape[:1]
        or not np.isfinite(theta).all()
        or not np.isin(layer, np.arange(len(layers))).all()
        or not np.isin(split, np.arange(len(SPLITS))).all()
    ):
        raise ValueError("Invalid center rows or layer/split identifiers")
    low, high = bounds.T
    results = []
    for layer_id, spec in enumerate(layers):
        ranges = _coordinate_ranges(spec, bounds)
        galactic = _galactic_line(spec, design, bounds)
        weight = float(spec["weight"])
        if not np.isfinite(weight) or weight < 0.0:
            raise ValueError(f"Invalid weight for layer {spec['name']}")
        offset = 0
        for split_id, (split_name, size) in enumerate(zip(SPLITS, _counts(spec, design), strict=True)):
            rows = theta[(layer == layer_id) & (split == split_id)]
            inside = _within(rows, ranges[:, 0], ranges[:, 1])
            faces = np.array([], dtype=int)
            if galactic is not None:
                anchor, direction = galactic
                steps = (rows[:, 4:6] - anchor) / direction
                inside[:, 4] = _within(steps[:, 0], *GALACTIC_STEP)
                inside[:, 5] = np.isclose(steps[:, 0], steps[:, 1], rtol=0.0, atol=2e-14)
            if spec["name"] == "prior_faces" and len(rows) == size:
                faces = _face_ids(offset, size)
                inside[np.arange(size), faces // 2] = (
                    rows[np.arange(size), faces // 2] == bounds[faces // 2, faces % 2]
                )
            covered = inside.all(axis=1) & _within(rows, low, high).all(axis=1)
            quantiles = (rows - low) / (high - low)
            results.append({
                "name": spec["name"], "layer_id": layer_id, "split": split_name,
                "split_id": split_id, "count": len(rows), "expected_count": int(size),
                "membership_count": int(covered.sum()),
                "coverage_pass": bool(len(rows) == size and covered.all()),
                "assigned_weight": weight, "center_weight": weight / int(size),
                "minimum": rows.min(axis=0).tolist() if len(rows) else None,
                "maximum": rows.max(axis=0).tolist() if len(rows) else None,
                "q_min": quantiles.min(axis=0).tolist() if len(rows) else None,
                "q_max": quantiles.max(axis=0).tolist() if len(rows) else None,
                "face_ids": faces.tolist(),
            })
            offset += size
    return results


def stencil(theta, v, h, bounds):
    """Return offsets in units of h and weights for a second-order derivative."""
    theta, v = np.asarray(theta, dtype=float), np.asarray(v, dtype=float)
    low, high = _bounds(bounds).T
    if (
        theta.shape != (N_PARAMS,)
        or v.shape != (N_PARAMS,)
        or not np.isfinite(theta).all()
        or not np.isfinite(v).all()
        or not np.any(v)
        or not np.isfinite(h)
        or h <= 0.0
        or not _within(theta, low, high).all()
    ):
        raise ValueError("Invalid point, direction or finite-difference step")
    candidates = (
        ((-1, 1), (-0.5, 0.5), "central"),
        ((0, 1, 2), (-1.5, 2.0, -0.5), "forward"),
        ((0, -1, -2), (1.5, -2.0, 0.5), "backward"),
    )
    for offsets, weights, form in candidates:
        points = theta + h * np.asarray(offsets)[:, None] * v
        if _within(points, low, high).all() and len(np.unique(points, axis=0)) == len(offsets):
            return np.asarray(offsets, dtype=float), np.asarray(weights, dtype=float) / h, form
    return np.empty(0), np.empty(0), "unavailable"
