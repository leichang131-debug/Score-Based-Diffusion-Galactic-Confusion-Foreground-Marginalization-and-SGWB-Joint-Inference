"""Bind the frozen TDC II band cache to the E3/E4 likelihood interface."""

from hashlib import file_digest

import numpy as np

from ..data.tdcii_p3_matrix import load_experiment, log_uniform_prior
from .matched_gaussian import MatchedGaussian, make_matched_gaussian


def load_tdcii_matched(matrix, fixture, cache, experiment_id, selection="primary_interior_pair"):
    """Return the registered case and A-matched evaluator in the P3.1 prior domain.

    The covariance evaluator returns PSD-normalized blocks. Multiply by the
    case's FFT factor exactly once to obtain the raw FFT block covariance.
    """
    registered = load_experiment(matrix, fixture, experiment_id, selection)
    if registered["experiment"]["likelihood"] != "A-matched":
        raise ValueError("Expected a registered TDC II A-matched experiment")
    case, bounds = registered["case"], registered["prior_bounds_code"]
    with open(fixture, "rb") as f:
        fixture_hash = file_digest(f, "sha256").hexdigest()
    with np.load(cache, allow_pickle=False) as saved, np.load(fixture, allow_pickle=False) as source:
        q = case["fft_psd_factor"]
        h0 = source["hubble_si"].item()
        if (saved["fixture_sha256"].item() != fixture_hash
                or not np.array_equal(saved["frequency_hz"], case["frequency"])
                or not np.array_equal(saved["day_start_tcb_s"], case["time_tcb_s"][:, 0])
                or saved["fft_psd_factor"].item() != q or saved["hubble_si"].item() != h0
                or not np.array_equal(bounds[2:6], source["galactic_parameter_box_code"])):
            raise ValueError("Cache is incompatible with the registered fixture, FFT convention or prior")
        edges, populated = saved["band_edges_hz"], saved["populated_band_indices"]
        if (edges.ndim != 1 or len(edges) < 2 or np.any(np.diff(edges) <= 0)
                or populated.ndim != 1 or populated.dtype.kind not in "iu" or not len(populated)
                or np.any((populated < 0) | (populated >= len(edges) - 1))
                or np.any(np.diff(populated) <= 0)):
            raise ValueError("Invalid populated carrier-band indices")
        model = make_matched_gaussian(
            case, q, h0, band_csd_fft=saved["band_csd_fft"],
            band_intervals_hz=np.column_stack((edges[populated], edges[populated + 1])),
            catalogue_power=saved["uncut_catalogue_power"],
            reference_frequency=saved["reference_frequency_hz"].item(),
            quadrature_order=saved["quadrature_order"].item(),
        )

    def loglike(theta):
        if not np.isfinite(log_uniform_prior(theta, bounds)):
            return -np.inf
        return model.loglike(theta)

    def covariance(theta):
        if not np.isfinite(log_uniform_prior(theta, bounds)):
            raise ValueError("Covariance evaluation outside the frozen TDC II parameter domain")
        return model.covariance(theta)

    return registered, MatchedGaussian(loglike, covariance)
