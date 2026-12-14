"""Conditional Gaussian joint scores and phase-free supervision for LC5."""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from scipy.linalg import cholesky, solve_triangular


def whiten_covariance(matrix, lower, scale):
    """Congruence by the fixed map W = L^-1 diag(1/scale)."""
    scaled = matrix / scale[:, None] / scale
    moved = solve_triangular(lower, scaled, lower=True, check_finite=False)
    return solve_triangular(lower, moved.T, lower=True, check_finite=False).T


def covariance_factor(covariance):
    scale = np.sqrt(np.diag(covariance))
    normalized = covariance / scale[:, None] / scale
    root = cholesky((normalized + normalized.T) * .5, lower=True)
    return root, scale


def whiten_rows(values, factor):
    lower, scale = factor
    a = np.asarray(values)
    return solve_triangular(lower, a.reshape(-1, len(scale)).T/scale[:, None],
                            lower=True, check_finite=False).T.reshape(a.shape)


def whitened_joint_score(residual, mean_derivatives, covariance_derivatives, latent_score=0.):
    """Evaluate score with fixed y and z in a common whitened coordinate.

    residual is (samples, dimension). mean_derivatives are
    (samples, parameters, dimension), and covariance derivatives are
    (parameters, dimension, dimension). The same map acts on all terms.
    """
    residual = np.asarray(residual)
    dm = np.asarray(mean_derivatives)
    dc = np.asarray(covariance_derivatives)
    mean = np.einsum("nd,npd->np", residual, dm)
    quadratic = np.stack([np.sum((residual@matrix)*residual,axis=-1) for matrix in dc],axis=-1)*.5
    determinant = -.5*np.trace(dc,axis1=-1,axis2=-2)
    return mean+quadratic+determinant+latent_score


def supervision_loss(student_direction, teacher_direction, weights):
    """Compare parameter derivatives of a scalar density to detached labels."""
    from jax import lax, numpy as jnp

    teacher = lax.stop_gradient(teacher_direction)
    return jnp.mean(jnp.sum(weights*jnp.square(student_direction-teacher),axis=-1))


def row_hash(row):
    return sha256(np.ascontiguousarray(row,dtype="<f8").tobytes()).hexdigest()


@dataclass(frozen=True)
class InferenceObservation:
    values: np.ndarray

    @classmethod
    def load(cls, path):
        with np.load(path,allow_pickle=False) as data:
            if set(data.files)!={"observation"}:
                raise ValueError("Only an observation array is accepted at inference")
            values = data["observation"]
        if values.ndim!=2 or not np.issubdtype(values.dtype,np.floating) or not np.isfinite(values).all():
            raise ValueError("Expected finite real observation rows")
        return cls(values)

    def model_inputs(self, factor, condition, time, noise, schedule):
        clean = whiten_rows(self.values,factor)
        return schedule.perturb(clean,noise,time), time, np.asarray(condition)


@dataclass(frozen=True)
class TeacherBatch:
    """Read teacher values in a separate supervision path with ordered join keys."""
    directions: np.ndarray

    @classmethod
    def load(cls, path, observation, *, purpose="training"):
        if purpose not in {"training", "diagnostic"}:
            raise ValueError("Teacher artifacts are for supervised training or registered diagnostics")
        with np.load(path,allow_pickle=False) as payload:
            if set(payload.files)!={"directions", "observation_sha256", "role"}:
                raise ValueError("Unexpected fields in teacher artifact")
            if payload["role"].item()!=purpose:
                raise ValueError("Teacher role does not match requested purpose")
            if payload["observation_sha256"].tolist()!=[row_hash(v) for v in observation.values]:
                raise ValueError("Teacher observations do not match the ordered input batch")
            values = payload["directions"]
        if values.ndim!=2 or len(values)!=len(observation.values) or not np.isfinite(values).all():
            raise ValueError("Nonfinite or mismatched teacher batch")
        return cls(values)
