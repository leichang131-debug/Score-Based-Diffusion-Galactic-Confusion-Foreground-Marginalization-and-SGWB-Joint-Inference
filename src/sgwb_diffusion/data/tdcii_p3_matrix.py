"""Read the registered TDC II P3 experiment and its local uniform prior."""

import json
from pathlib import Path

import numpy as np

from .tdcii_p3_handoff import load_controlled_case


def prior_bounds(matrix, parameter_names):
    """Order bounds by the physical parameter contract carried by the observation."""
    named = matrix["prior"]["bounds_code"]
    if set(named) != set(parameter_names) or len(parameter_names) != 10:
        raise ValueError("The registered prior does not cover the ten parameter names")
    bounds = np.array([named[name] for name in parameter_names], dtype=float)
    if (matrix["prior"]["type"] != "independent_uniform_in_code_coordinates"
            or bounds.shape != (10, 2) or not np.isfinite(bounds).all()
            or np.any(bounds[:, 0] >= bounds[:, 1])):
        raise ValueError("Invalid ten-parameter engineering prior")
    return bounds


def log_uniform_prior(theta, bounds):
    """Reject points outside the engineering domain before model evaluation."""
    x = np.asarray(theta, dtype=float)
    if (x.shape != (10,) or not np.isfinite(x).all()
            or np.any(x < bounds[:, 0]) or np.any(x > bounds[:, 1])):
        return -np.inf
    return -float(np.log(bounds[:, 1] - bounds[:, 0]).sum())


def load_experiment(matrix_path, archive, experiment_id, selection="primary_interior_pair"):
    """Resolve one frozen experiment to its data, model specification and prior."""
    matrix = json.loads(Path(matrix_path).read_text())
    experiment = next((entry for entry in matrix["experiments"] if entry["id"] == experiment_id), None)
    if experiment is None or selection not in ("primary_interior_pair", "secondary_interior_pair"):
        raise ValueError("Unregistered P3 experiment or observation selection")
    observation = matrix["observations"][selection]
    case = load_controlled_case(archive, observation["point"], observation["realization_id"], experiment["law"])
    return {
        "experiment": experiment, "observation": observation, "case": case,
        "likelihood_state": matrix["likelihoods"][experiment["likelihood"]]["state"],
        "prior_bounds_code": prior_bounds(matrix, case["parameter_names"]),
    }
