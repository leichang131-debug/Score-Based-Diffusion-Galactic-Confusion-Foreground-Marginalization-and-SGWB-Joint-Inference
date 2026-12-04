"""Deterministic known-answer densities and diagnostics for the P6 sampler audit."""

import warnings

import numpy as np
from scipy.special import logsumexp, ndtr


class GaussianMixtureOracle:
    """Normalized Gaussian mixture density with full real support."""

    def __init__(self, spec):
        self.weights = np.asarray(spec["weights"], dtype=float)
        self.means = np.asarray(spec["means"], dtype=float)
        self.covariances = np.asarray(spec["covariances"], dtype=float)
        expected = (len(self.weights), self.means.shape[-1])
        if (self.weights.ndim != 1 or self.means.shape != expected
                or self.covariances.shape != (*expected, expected[-1])
                or not np.all(np.isfinite(self.weights)) or np.any(self.weights <= 0)
                or not np.isclose(np.sum(self.weights), 1., rtol=0., atol=1e-14)
                or not np.isfinite(self.means).all() or not np.isfinite(self.covariances).all()
                or not np.array_equal(self.covariances, self.covariances.swapaxes(-1, -2))):
            raise ValueError("Invalid Gaussian oracle parameters")
        self.factor = np.linalg.cholesky(self.covariances)
        self.log_normalization = (np.log(self.weights) -
            np.log(np.diagonal(self.factor, axis1=-2, axis2=-1)).sum(axis=-1) -
            0.5 * expected[-1] * np.log(2 * np.pi))

    def logpdf(self, theta):
        theta = np.asarray(theta, dtype=float)
        if theta.shape != self.means.shape[1:] or not np.isfinite(theta).all():
            raise ValueError("Expected one finite oracle point")
        centered = np.linalg.solve(self.factor, (theta-self.means)[..., None])[..., 0]
        return float(logsumexp(self.log_normalization - 0.5*np.sum(centered**2, axis=-1)))

    def moments(self):
        mean = self.weights @ self.means
        delta = self.means-mean
        cov = np.einsum("k,kij->ij", self.weights,
                        self.covariances + delta[..., :, None] * delta[..., None, :])
        return mean, cov

    def region_mass(self, region):
        axis, limit = region["axis"], region["upper_exclusive"]
        standardized = (limit-self.means[:, axis])/np.sqrt(self.covariances[:, axis, axis])
        return float(self.weights @ ndtr(standardized))

    def independent_draws(self, rng, size):
        idx = rng.choice(len(self.weights), size=size, p=self.weights)
        u = rng.standard_normal((size, self.means.shape[-1]))
        return self.means[idx] + np.einsum("nij,nj->ni", self.factor[idx], u)


def retained_draws(chain, warmup):
    """Slice [chain, draw, parameter] once; preserve repeats after rejection."""
    chain = np.asarray(chain, dtype=float)
    if (chain.ndim != 3 or chain.shape[0] < 2 or not chain.shape[2]
            or not isinstance(warmup, int) or warmup < 0
            or chain.shape[1] - warmup < 4 or not np.isfinite(chain).all()):
        raise ValueError("Expected finite [chain, draw, parameter] samples and valid warmup")
    return chain[:, warmup:, :]


def _finite(values):
    return [float(x) if np.isfinite(x) else None for x in np.atleast_1d(values)]


def diagnose(chain, warmup, region=None):
    """Rank-normalized Rhat, bulk/tail ESS and mean/region MCSE via pinned ArviZ."""
    import arviz as az

    retained = retained_draws(chain, warmup)
    flat = retained.reshape((-1, retained.shape[-1]))
    idata = az.from_dict(posterior={"coordinates": retained})
    report = {
        "chains": retained.shape[0],
        "draws_per_chain": retained.shape[1],
        "rhat_rank": _finite(az.rhat(idata, method="rank")["coordinates"].values),
        "ess_bulk": _finite(az.ess(idata, method="bulk")["coordinates"].values),
        "ess_tail": _finite(az.ess(idata, method="tail")["coordinates"].values),
        "mean_mcse": _finite(az.mcse(idata, method="mean")["coordinates"].values),
        "mean": flat.mean(axis=0).tolist(),
        "covariance": np.cov(flat, rowvar=False, ddof=1).tolist(),
    }
    if region is not None:
        event = retained[..., region["axis"]] < region["upper_exclusive"]
        transitions = np.count_nonzero(event[:, 1:] != event[:, :-1], axis=1)
        if np.any(transitions):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mass_mcse = _finite(az.mcse(event.astype(float), method="mean"))[0]
        else:
            mass_mcse = None
        report["region"] = {
            "mass": float(np.mean(event)), "mean_mcse": mass_mcse,
            "mass_per_chain": event.mean(axis=1).tolist(),
            "transitions_per_chain": transitions.tolist(),
        }
    return report
