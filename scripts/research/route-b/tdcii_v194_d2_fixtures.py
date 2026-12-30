"""Deterministic fixed-rank synthetic fourth-tensor fixtures for v1.9.4 D2."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AxisFixture:
    case: str
    label: str
    axes: np.ndarray
    target_axes: np.ndarray
    target_masses: np.ndarray
    reference_masses: np.ndarray
    pi: np.ndarray
    capacity: np.ndarray
    gram: np.ndarray
    b: np.ndarray
    axis_weights: np.ndarray
    target_norm_squared: float
    target_representable: bool


def build_fixtures(protocol):
    """Use two groups of 128 fixed, ordered signed unit axes at every fixture."""
    d = protocol["d2"] if "d2" in protocol else protocol
    rank, dimension, groups = d["rank_per_group"], d["synthetic_dimension"], d["groups"]
    if groups != 2 or rank != 128 or dimension != 2 * rank:
        raise ValueError("Changed frozen fixed-axis geometry")
    identity = np.eye(dimension)
    u, v = identity[:rank], identity[rank:]
    pi = np.array([0.45, 0.55])
    capacity = np.repeat(2 * d["lambda"] * pi * d["delta_cap"]**4, rank)
    rng = np.random.Generator(np.random.PCG64(d["root"]))
    active_mass = np.zeros((groups, rank))
    active_mass[:, :4] = rng.uniform(0.012, 0.08, size=(groups, 4))
    active_mass = active_mass.ravel()
    well = np.stack((u, v))
    overlap, near = (np.stack((u, np.cos(phi) * u + np.sin(phi) * v))
                     for phi in d["overlap_rotation_radians"])
    duplicate = np.stack((u, u))
    specs = [
        ("exact_zero", "zero_or_near_zero_signal", well, well.reshape(dimension, dimension),
         np.zeros(dimension), True),
        ("zero_or_near_zero_signal", "zero_or_near_zero_signal", overlap, overlap.reshape(dimension, dimension),
         active_mass * 1e-5, True),
        ("well_conditioned", "well_conditioned", well, well.reshape(dimension, dimension), active_mass, True),
        ("cross_group_overlap", "cross_group_overlap", overlap, overlap.reshape(dimension, dimension),
         active_mass, True),
        ("near_singular", "near_singular", near, near.reshape(dimension, dimension), active_mass, True),
        ("duplicated_groups", "duplicated_groups", duplicate, duplicate.reshape(dimension, dimension),
         active_mass, True),
        ("outside_fixed_span_or_capacity", "outside_fixed_span_or_capacity", duplicate, v[:1],
         np.array([0.07]), False),
        ("capacity_limited", "outside_fixed_span_or_capacity", well, well.reshape(dimension, dimension),
         capacity * 1.10, False),
    ]
    fixtures = {}
    for label, case, axes, target_axes, target_masses, representable in specs:
        flat = axes.reshape(dimension, dimension)
        gram = (flat @ flat.T)**4
        target_gram = (target_axes @ target_axes.T)**4
        physical = (flat @ target_axes.T)**4 @ target_masses
        reference = target_masses.copy() if representable else (
            capacity.copy() if label == "capacity_limited" else np.zeros(dimension)
        )
        fixtures[label] = AxisFixture(
            case=case, label=label, axes=axes.copy(), target_axes=target_axes.copy(),
            target_masses=target_masses.copy(), reference_masses=reference, pi=pi.copy(), capacity=capacity.copy(),
            gram=gram, b=physical, axis_weights=1. / np.maximum(physical**2, d["axis_scale_squared_floor"]),
            target_norm_squared=float(target_masses @ target_gram @ target_masses),
            target_representable=representable,
        )
    if {fixture.case for fixture in fixtures.values()} != set(d["fixtures"]):
        raise ValueError("Unexpected frozen fixture roster")
    return fixtures
