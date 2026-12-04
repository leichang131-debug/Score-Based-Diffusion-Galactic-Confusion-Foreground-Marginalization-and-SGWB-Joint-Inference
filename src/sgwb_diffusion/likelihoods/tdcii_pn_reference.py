"""Ten-parameter finite-window PN block likelihood in packed FFT coordinates."""

from dataclasses import dataclass, field

import numpy as np
from scipy.fft import rfft

from .gaussian import spectrum_components
from .gaussian_reference import GaussianVPReference, ReferenceError
from .probability_flow import evaluate_corrected_likelihood, standard_normal_logpdf
from .residual_reference import CorrectedScore
from ..physics.foreground import band_amplitude_weights, target_band_power
from ..physics.tdcii_pn import gaussian_fft_blocks, gaussian_logpdf_blocks
from ..physics.tdcii_sgwb import sgwb_xyz_psd


class StationaryHannCovariance:
    """Exact FFT-block transform of the finite circular P5 XYZ PSD generator."""

    def __init__(self, layout):
        n = layout["fft_samples"]
        count = layout["raw_samples_per_segment"]
        total = count * len(layout["raw_start_indices"])
        dt = layout["cadence_s"]
        bins = layout["rfft_bin_indices"]
        self.frequency = np.fft.rfftfreq(total, dt)[1:-1]
        self.weights = [np.empty((len(bins), len(self.frequency))) for _ in range(4)]
        taper = np.hanning(n)
        crop = (count-n)//2
        for first in range(0, len(bins), 16):
            sub = bins[first:first+16]
            rows = np.zeros((len(sub), total), complex)
            window = taper * np.exp(-2j*np.pi*sub[:,None]*np.arange(n)/n)
            rows[:,crop:crop+n] = window-window.mean(axis=-1,keepdims=True)
            re = rfft(rows.real, axis=-1)[:,1:-1]
            im = rfft(-rows.imag,axis=-1)[:,1:-1]
            xy = re*im.conj()
            for weight,value in zip(self.weights,(np.abs(re)**2,np.abs(im)**2,xy.real,xy.imag)):
                weight[first:first+len(sub)] = value/(total*dt)

    def __call__(self, psd):
        """Return one day's covariance; stationary blocks repeat across days."""
        shape = (len(self.weights[0]),3,3)
        flat = psd.reshape(-1,9)
        re, im = np.ascontiguousarray(flat.real), np.ascontiguousarray(flat.imag)
        a,b,c,d = self.weights
        xx = (a@re).reshape(shape)
        yy = (b@re).reshape(shape)
        xy = (c@re-d@im).reshape(shape)
        return np.concatenate((np.concatenate((xx,xy),axis=-1),
                               np.concatenate((xy.swapaxes(-1,-2),yy),axis=-1)),axis=-2)


class PNConditionalReference:
    """Compose the DWD band basis, stationary components and law-specific OMS."""

    def __init__(self, layout, inputs, oms_blocks, bounds):
        self.kernel = StationaryHannCovariance(layout)
        np.testing.assert_array_equal(self.kernel.frequency,inputs["positive_frequency_hz"])
        self.inputs = inputs
        self.oms = oms_blocks
        self.bounds = np.asarray(bounds)
        self.acc_unit_code = self.kernel(inputs["acc_transfer"]*1e-30)
        self.hubble = float(inputs["hubble"])

    def non_oms(self, theta):
        theta = np.asarray(theta)
        if theta.shape!=(10,) or not np.isfinite(theta).all():
            raise ReferenceError("invalid_parameter","Expected ten finite parameters")
        if np.any(theta<self.bounds[:,0]) or np.any(theta>self.bounds[:,1]):
            raise ReferenceError("outside_prior","Candidate outside registered PN prior")
        x = self.inputs
        f = self.kernel.frequency
        weights = band_amplitude_weights(target_band_power(
            x["edges"],theta[2:6],self.hubble,float(x["foreground_reference_hz"])),x["catalogue_band_power"])
        foreground = np.einsum("b,bdfij->dfij",weights[x["band_slots"]]**2,x["band_real_blocks"])
        _, ast, sw = spectrum_components(f,theta)
        stationary = theta[0]**2*self.acc_unit_code + self.kernel(
            sgwb_xyz_psd(f,ast+sw,x["response"],self.hubble))
        return foreground+stationary

    def covariance(self, theta, law):
        return gaussian_fft_blocks(self.non_oms(theta), self.oms[law], theta[1]*1e-12)

    def prepare(self, theta, law, whitening, schedule):
        mean,covariance = whitening.reference_moments(self.covariance(theta,law))
        return GaussianVPReference(mean,covariance,schedule)


@dataclass(frozen=True)
class PNLikelihood:
    """Flow target bound to an observation-only FFT and one qualified noise law."""

    packed: np.ndarray
    law: str
    reference: PNConditionalReference
    whitening: object
    parameters: object
    schedule: object
    _state: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        if self.law not in self.reference.oms:
            raise ValueError("PN law is unavailable in the conditional reference")
        if not np.array_equal(self.parameters.prior_bounds, self.reference.bounds):
            raise ValueError("PN parameter prior disagrees with the conditional reference")
        packed = np.array(self.packed, dtype=np.float64, copy=True)
        state = self.whitening.apply(packed)
        packed.flags.writeable = state.flags.writeable = False
        object.__setattr__(self, "packed", packed)
        object.__setattr__(self, "_state", state)

    @classmethod
    def from_fft_bundle(cls, path, expected_sha256, run, frequency, *, law, reference,
                        whitening, parameters, schedule):
        """Load the registered observation-only bundle without consulting truth."""
        from ..data.route_b_features import pack_xyz
        from ..data.tdcii_p6_contract import read_fft_bundle

        if run["cell"] != f"PN-{law}":
            raise ValueError("PN observation run and likelihood laws disagree")
        shape = (*whitening.shape[:2], 3)
        fft = read_fft_bundle(path, expected_sha256, run, frequency, shape)
        return cls(pack_xyz(fft), law, reference, whitening, parameters, schedule)

    def evaluate(self, theta, bind_residual, settings, *, check_integral_identity=False):
        gaussian = self.reference.prepare(theta,self.law,self.whitening,self.schedule)
        residual = bind_residual(self.parameters.code_to_network(theta))
        return evaluate_corrected_likelihood(self._state,gaussian,
            CorrectedScore(gaussian,residual),self.schedule,standard_normal_logpdf,settings,
            log_abs_det=self.whitening.log_abs_det,check_integral_identity=check_integral_identity)


    def evaluate_stable(self, theta, bind_residual, settings):
        """Evaluate the same normalized target in moving Gaussian coordinates."""
        covariance = self.reference.covariance(theta, self.law)
        root = np.linalg.cholesky(covariance)
        white = self.whitening
        mean = -np.einsum("...ij,...j->...i", white.matrix, white.center)
        gaussian = GaussianVPReference.from_square_root(mean, white.matrix @ root, self.schedule)
        residual = bind_residual(self.parameters.code_to_network(theta))
        # Use the exact raw-coordinate base to avoid rounding from undoing
        # the fixed empirical whitening on very low-power candidates.
        base = gaussian_logpdf_blocks(np.moveaxis(self.packed, 0, -1), covariance)
        return evaluate_pn_interaction(self._state, gaussian, residual, self.schedule, settings, base)

    def log_posterior(self, theta, bind_residual, settings):
        """Combine the normalized likelihood with the registered uniform code prior."""
        try:
            value = self.evaluate_stable(theta, bind_residual, settings).log_b
        except ReferenceError as error:
            if error.status == "outside_prior":
                return -np.inf
            raise
        return value - float(np.log(np.diff(self.reference.bounds, axis=1)).sum())


@dataclass(frozen=True)
class PNStableEvaluation:
    log_g: float
    log_r: float
    log_b: float
    nfe: int


def evaluate_pn_interaction(state, reference, residual, schedule, settings, base):
    """Integrate only the residual in moving Gaussian coordinates.

    In x = mean(t) + V sqrt(var(t)) z the Gaussian VP velocity cancels.
    Integrating z-z0 preserves small changes even far into the Gaussian tails.
    The terminal adjustment retains the existing standard-normal terminal law.
    """
    from scipy.integrate import solve_ivp

    if settings.start_time != 0.:
        raise ValueError("PN likelihood evaluation must begin at zero")
    vectors, mean, var, _ = reference.eigen_coordinates(0.)
    z0 = (np.einsum("...ji,...j->...i", vectors, state)-mean)/np.sqrt(var)
    shape = z0.shape
    dimension = z0.size

    def rhs(time, augmented):
        t = min(time, 1.)
        _, mean, var, _ = reference.eigen_coordinates(t)
        root = np.sqrt(var)
        z = z0 + augmented[:dimension].reshape(shape)
        x = np.einsum("...ij,...j->...i", vectors, mean+root*z)
        result = residual(x,t)
        velocity = np.einsum("...ji,...j->...i", vectors, result.score)/root
        values = -0.5*schedule.coefficients(t).beta*np.r_[velocity.ravel(), result.divergence]
        if not np.isfinite(values).all():
            raise ReferenceError("numerical_failure", "Nonfinite PN interaction field")
        return values

    integration = solve_ivp(rhs, (0., settings.terminal_time), np.zeros(dimension+1),
        method="DOP853", rtol=settings.rtol,
        atol=np.r_[np.full(dimension,settings.state_atol),settings.integral_atol])
    if not integration.success or integration.t[-1] != settings.terminal_time:
        raise ReferenceError("solver_failure", integration.message)
    difference = integration.y[:dimension,-1].reshape(shape)
    z = z0+difference
    _, mean, var, delta = reference.eigen_coordinates(settings.terminal_time)
    terminal_offset = 0.5*np.sum(np.log(var)-delta*z*z-2*np.sqrt(var)*z*mean-mean*mean)
    ratio = float(-0.5*np.sum(difference*(2*z0+difference)) +
                  integration.y[-1,-1] + terminal_offset)
    if not np.isfinite([base,ratio,base+ratio]).all():
        raise ReferenceError("numerical_failure","Nonfinite PN interaction density")
    return PNStableEvaluation(base,ratio,base+ratio,integration.nfev)
