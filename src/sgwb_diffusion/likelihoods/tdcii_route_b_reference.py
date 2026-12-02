"""The TDC II full-grid block reference handed from Route A to Route B."""

from dataclasses import dataclass
from hashlib import file_digest
from typing import Callable

import numpy as np

from ..data.route_b_features import fft_real_covariance, unpack_xyz
from ..data.route_b_whitening import FixedWhitening
from .gaussian_reference import GaussianEvaluation, GaussianVPReference, ReferenceError
from .matched_gaussian import make_matched_gaussian
from .tdcii_null_basis import XYZ_BASIS, XYZ_BASIS_DETERMINANT, channel_congruence
from .tdcii_matched import load_tdcii_matched


def correlated_probe_coordinates(packed, positions):
    """Convert packed conjugated XYZ to the separately registered E5/E6 order."""
    raw = unpack_xyz(packed)[:, positions].ravel()
    return np.concatenate((raw.real, raw.imag))


# U acts on both real and conjugated imaginary XYZ triples.
CHANNEL_BASIS = np.kron(np.eye(2), XYZ_BASIS)
CHANNEL_LOGDET = 2*np.log(XYZ_BASIS_DETERMINANT)


class SquareRootVPReference(GaussianVPReference):
    """Use a conditioned square root and evaluate the clean endpoint in that basis."""

    def __init__(self, mean, conditioned_covariance, affine, schedule):
        self._schedule = schedule
        try:
            self._chol = np.linalg.cholesky(conditioned_covariance)
            # Map the stable factor back into the exact fixed VP coordinates.
            raw_root = np.linalg.solve(CHANNEL_BASIS,self._chol)
            root = affine.matrix @ raw_root
            self._vectors, roots, _ = np.linalg.svd(root, full_matrices=False)
            from_model = CHANNEL_BASIS @ np.linalg.inv(affine.matrix)
            self._precision_root = np.linalg.solve(self._chol,np.broadcast_to(from_model,self._chol.shape))
        except np.linalg.LinAlgError as error:
            raise ReferenceError("invalid_covariance", "Unable to factor the conditioned covariance") from error
        self._variances = roots**2
        self.max_block_condition = float(np.max(self._variances[...,0]/self._variances[...,-1]))
        self._mean = np.broadcast_to(mean,conditioned_covariance.shape[:-1]).copy()
        self._logdet_clean = float(2*np.log(np.diagonal(self._chol,axis1=-2,axis2=-1)).sum()
                                   -2*(np.prod(affine.shape[:2])*CHANNEL_LOGDET-affine.log_abs_det))
        self._divergence_clean = -float(np.sum(self._precision_root**2))
        if (not np.isfinite(self._variances).all() or np.any(self._variances<=0)
                or not np.isfinite([self.max_block_condition,self._logdet_clean,self._divergence_clean]).all()):
            raise ReferenceError("numerical_failure", "Nonfinite conditioned reference")

    def evaluate(self, observation, time):
        if time != 0.0:
            return super().evaluate(observation,time)
        x = np.asarray(observation,dtype=np.float64)
        if x.shape != self._mean.shape or not np.isfinite(x).all():
            raise ValueError("Expected finite observations in the reference coordinate shape")
        white = (self._precision_root @ (x-self._mean)[...,None])[...,0]
        score = -(self._precision_root.swapaxes(-1,-2) @ white[...,None])[...,0]
        value = -.5*(x.size*np.log(2*np.pi)+self._logdet_clean+np.sum(white**2))
        if not np.isfinite(score).all() or not np.isfinite(value):
            raise ReferenceError("numerical_failure", "Nonfinite clean Gaussian density or score")
        return GaussianEvaluation(score,self._divergence_clean,float(value))


@dataclass(frozen=True)
class PreparedTDCIIReference:
    gaussian: GaussianVPReference
    affine: FixedWhitening

    def transform_observation(self, packed):
        return self.affine.apply(packed)

    def raw_logpdf(self, packed):
        value = self.gaussian.evaluate(self.transform_observation(packed), 0.0).logpdf
        return value + self.affine.log_abs_det


@dataclass(frozen=True)
class TDCIIRouteBReference:
    covariance_at: Callable
    conditioned_covariance_at: Callable
    route_a_observed_loglike: Callable
    prior_bounds: np.ndarray
    fft_psd_factor: float
    data_shape: tuple[int, int, int]

    def _covariance(self, theta, evaluate):
        point = np.asarray(theta, dtype=np.float64)
        if point.shape != (10,) or not np.isfinite(point).all():
            raise ReferenceError("invalid_parameter", "Expected one finite ten-parameter vector")
        if np.any(point < self.prior_bounds[:, 0]) or np.any(point > self.prior_bounds[:, 1]):
            raise ReferenceError("outside_prior", "Candidate outside the registered TDC II domain")
        try:
            result = fft_real_covariance(evaluate(point), self.fft_psd_factor)
        except ValueError as error:
            raise ReferenceError("invalid_covariance", "Unable to lift the A-matched blocks") from error
        if result.shape != (*self.data_shape, 6) or not np.isfinite(result).all():
            raise ReferenceError("invalid_covariance", "A-matched covariance does not match the frozen grid")
        return result

    def raw_covariance(self, theta):
        """Return raw FFT blocks for reporting. Use prepare for stable density evaluation."""
        return self._covariance(theta,self.covariance_at)

    def conditioned_covariance(self, theta):
        """Return raw FFT blocks after the fixed XYZ common-mode basis transform."""
        return self._covariance(theta,self.conditioned_covariance_at)

    def prepare(self, theta, schedule, *, whitening=None):
        """Prepare one candidate in a fixed affine coordinate system."""
        transform = (FixedWhitening(np.eye(6), np.zeros(6), self.data_shape)
                     if whitening is None else whitening)
        if transform.shape != self.data_shape:
            raise ValueError("Fixed whitening does not match the frozen TDC II grid")
        mean = -(transform.matrix @ transform.center[...,None])[...,0]
        stable = self.conditioned_covariance(theta)
        return PreparedTDCIIReference(SquareRootVPReference(mean,stable,transform,schedule),transform)


def load_tdcii_route_b_reference(matrix, fixture, cache, experiment_id, selection="primary_interior_pair",
                                 *, expected_matrix_sha256, expected_fixture_sha256, expected_cache_sha256):
    """Bind the accepted E3 or E4 geometry, prior, data and band-cache fingerprints."""
    for path, expected in ((matrix, expected_matrix_sha256), (fixture, expected_fixture_sha256),
                           (cache, expected_cache_sha256)):
        with open(path, "rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Route B input SHA-256 mismatch: {path}")
    entry, model = load_tdcii_matched(matrix, fixture, cache, experiment_id, selection)
    case = entry["case"]
    bounds = entry["prior_bounds_code"].copy()
    bounds.flags.writeable = False
    transformed = {**case,"data/obs_csd_star":channel_congruence(case["data/obs_csd_star"])}
    for name in ("response","acc_transfer","oms_transfer"):
        key = f"tables/{name}"
        transformed[key] = channel_congruence(case[key])
    with np.load(cache,allow_pickle=False) as data:
        edges,bands = data["band_edges_hz"],data["populated_band_indices"]
        conditioned = make_matched_gaussian(transformed,case["fft_psd_factor"],data["hubble_si"].item(),
                           band_csd_fft=channel_congruence(data["band_csd_fft"]),
                           band_intervals_hz=np.column_stack((edges[bands],edges[bands+1])),
                           catalogue_power=data["uncut_catalogue_power"],
                           reference_frequency=data["reference_frequency_hz"].item(),
                           quadrature_order=data["quadrature_order"].item())
    reference = TDCIIRouteBReference(model.covariance, conditioned.covariance, model.loglike, bounds,
                                    case["fft_psd_factor"], case["data/fft_xyz"].shape[:2] + (6,))
    return entry, reference
