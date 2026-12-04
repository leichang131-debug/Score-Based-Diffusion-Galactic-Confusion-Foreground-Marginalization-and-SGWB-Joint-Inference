"""Ten-parameter finite-window PN block likelihood in packed FFT coordinates."""

from dataclasses import dataclass

import numpy as np
from scipy.fft import rfft

from .gaussian import spectrum_components
from .gaussian_reference import GaussianVPReference, ReferenceError
from .probability_flow import evaluate_corrected_likelihood, standard_normal_logpdf
from .residual_reference import CorrectedScore
from ..physics.foreground import band_amplitude_weights, target_band_power
from ..physics.tdcii_pn import gaussian_fft_blocks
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

    def evaluate(self, theta, bind_residual, settings, *, check_integral_identity=False):
        gaussian = self.reference.prepare(theta,self.law,self.whitening,self.schedule)
        residual = bind_residual(self.parameters.code_to_network(theta))
        return evaluate_corrected_likelihood(self.whitening.apply(self.packed),gaussian,
            CorrectedScore(gaussian,residual),self.schedule,standard_normal_logpdf,settings,
            log_abs_det=self.whitening.log_abs_det,check_integral_identity=check_integral_identity)
