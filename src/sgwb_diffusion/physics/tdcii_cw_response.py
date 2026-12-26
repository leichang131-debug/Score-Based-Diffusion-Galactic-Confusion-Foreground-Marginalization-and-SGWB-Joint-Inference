"""Phase-coherent DWD envelopes for the pinned equal-arm TDC II XYZ2 response."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline


@dataclass(frozen=True)
class LinkTerm:
    """Orbit quantities for one signed TDI link, in reception-time order."""

    channel: int
    sign: float
    arm: np.ndarray
    polarization_arm: np.ndarray
    delay_to_receiver: np.ndarray
    delay_to_sender: np.ndarray
    receiver_position: np.ndarray
    sender_position: np.ndarray


class EqualArmCW:
    """Factor the fast carrier out of Triangle's real DWD response.

    Use the released TDIFly convention for arm projection (undelayed reception
    epoch and shared polarization of opposite arms). Light times along a path
    are queried sequentially on the supplied orbit. The independent Triangle
    reference uses additive light times at reception; verify their equivalence
    in the registered equal-arm PN0 orbit before using this implementation.
    """

    def __init__(self, orbit, paths, times, speed_of_light):
        self.times = np.asarray(times, dtype=float)
        if (self.times.ndim != 1 or len(self.times) < 2
                or not np.isfinite(self.times).all() or np.any(np.diff(self.times) <= 0)):
            raise ValueError("Expected strictly increasing TCB sample times")
        self.terms = []
        light = orbit.LTTfunctions()
        position = orbit.Positionfunctions()
        arm = orbit.ArmVectorfunctions()
        low = max(values[0] for values in orbit.LTT_time_int.values())
        high = min(values[-1] for values in orbit.LTT_time_int.values())
        self.bounds_s = (float(low), float(high))
        self.minimum_orbit_query_s = float(self.times[0])
        self.maximum_orbit_query_s = float(self.times[-1])
        self.additive_nested_gap_s = 0.0
        self.light_time_min_s = np.inf
        self.light_time_max_s = -np.inf

        def checked(t):
            if t[0] < low or t[-1] > high:
                raise ValueError("Requested retardation outside tabulated Triangle orbit")
            self.minimum_orbit_query_s = min(self.minimum_orbit_query_s, float(t[0]))
            self.maximum_orbit_query_s = max(self.maximum_orbit_query_s, float(t[-1]))
            return t

        def delay(label, t):
            result = light[label](checked(t))
            self.light_time_min_s = min(self.light_time_min_s, float(result.min()))
            self.light_time_max_s = max(self.light_time_max_s, float(result.max()))
            return result

        checked(self.times)
        for channel, coefficients in enumerate(paths):
            for link, terms in coefficients.items():
                if not terms:
                    continue
                response_arm = arm[link](self.times)
                partner = link if link in ("12", "23", "31") else link[::-1]
                polarization_arm = arm[partner](self.times)
                # Triangle TDIFly uses the undelayed directed arm in 1-k.n,
                # while opposite links share the same polarization projection.
                for sign, path in terms:
                    if any(code not in light for code in path):
                        raise ValueError("This constructor accepts retarded XYZ2 paths")
                    running = np.zeros_like(self.times)
                    additive = np.zeros_like(self.times)
                    for code in path:
                        running += delay(code, self.times - running)
                        additive += delay(code, self.times)
                    self.additive_nested_gap_s = max(
                        self.additive_nested_gap_s, float(np.max(np.abs(running - additive)))
                    )
                    reception = checked(self.times - running)
                    link_delay = delay(link, reception)
                    # TDIFly evaluates its sender position at the delayed link
                    # reception TCB, then subtracts the emission light time.
                    self.terms.append(LinkTerm(
                        channel, sign, response_arm, polarization_arm, running, running + link_delay,
                        position[link[0]](reception) / speed_of_light,
                        position[link[1]](reception) / speed_of_light,
                    ))
        if self.additive_nested_gap_s > 1e-10:
            raise ValueError("Use an unequal-arm implementation for non-negligible nested corrections")
        self.channels = len(paths)

    def envelope(self, rows):
        """Return native-amplitude complex envelope, with phase at catalogue epoch zero.

        Input source rows are in the TDC II catalogue convention. The carrier is
        each source's actual f0. Multiplying by exp(2 pi i f0 t) restores the
        analytic response whose real part is the physical waveform.
        """
        rows = np.asarray(rows, dtype=float)
        if (rows.ndim != 2 or rows.shape[1] != 9 or len(rows) == 0
                or (rows[:, :2] <= 0).any() or not np.isfinite(rows).all()):
            raise ValueError("Expected finite native TDC II rows with positive A and f0")
        amplitude, carrier, derivative, _, inclination, phase, longitude, latitude, psi = rows.T
        wavevector = -np.column_stack((
            np.cos(latitude) * np.cos(longitude), np.cos(latitude) * np.sin(longitude), np.sin(latitude)
        ))
        u = np.column_stack((np.sin(longitude), -np.cos(longitude), np.zeros(len(rows))))
        v = np.column_stack((
            -np.sin(latitude) * np.cos(longitude), -np.sin(latitude) * np.sin(longitude), np.cos(latitude)
        ))
        mu = np.cos(inclination)
        cos_pol = np.cos(2 * psi)
        sin_pol = np.sin(2 * psi)
        fdotdot = (11 / 3) * derivative**2 / carrier

        t = self.times[None, :]
        drift = np.pi * derivative[:, None] * t**2 + (np.pi / 3) * fdotdot[:, None] * t**3
        phase_rate = 2 * np.pi * (carrier[:, None] + derivative[:, None] * t) + np.pi * fdotdot[:, None] * t**2
        phase_accel_half = np.pi * (derivative[:, None] + fdotdot[:, None] * t)
        phase_third_sixth = (np.pi / 3) * fdotdot[:, None]

        def offset_phase(delay):
            return delay * (-phase_rate + delay * (phase_accel_half - delay * phase_third_sixth))

        output = np.zeros((len(rows), len(self.times), self.channels), dtype=np.complex128)
        for term in self.terms:
            un, vn = u @ term.polarization_arm.T, v @ term.polarization_arm.T
            plus, cross = un**2 - vn**2, 2 * un * vn
            zeta_plus = cos_pol[:, None] * plus + sin_pol[:, None] * cross
            zeta_cross = cos_pol[:, None] * cross - sin_pol[:, None] * plus
            antenna = (1 + mu[:, None]**2) / 2 * zeta_plus - 1j * mu[:, None] * zeta_cross
            denominator = 1 - wavevector @ term.arm.T
            if np.any(np.abs(denominator) < 1e-12):
                raise ValueError("A nearly aligned link requires a separate limit check")
            to_sender = term.delay_to_sender + wavevector @ term.sender_position.T
            to_receiver = term.delay_to_receiver + wavevector @ term.receiver_position.T
            ph_recv = offset_phase(to_receiver)
            phase_difference = offset_phase(to_sender) - ph_recv
            response = np.exp(1j * ph_recv) * np.expm1(1j * phase_difference)
            output[..., term.channel] += term.sign * antenna / denominator * response
        common = amplitude[:, None] * np.exp(1j * (drift + phase[:, None]))
        return output * common[..., None]

    @staticmethod
    def remodulate(envelopes, carriers, times):
        phase = 2 * np.pi * np.asarray(carriers)[:, None] * np.asarray(times)
        return envelopes * np.exp(1j * phase)[..., None]

    def interpolate(self, rows, output_times):
        """Cubic interpolation of Cartesian envelope components (no phase unwrapping)."""
        t = np.asarray(output_times)
        if (t.ndim != 1 or not len(t) or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
                or t[0] < self.times[0] or t[-1] > self.times[-1]):
            raise ValueError("Interpolation across an unsupported envelope boundary")
        return CubicSpline(self.times, self.envelope(rows), axis=1, extrapolate=False)(t)


def frozen_samples(observation):
    """Raw, contiguous TCB samples from the registered observational layout."""
    starts = np.asarray(observation["raw_day_starts_tcb_s"], dtype=float)
    count = observation["raw_samples_per_day"]
    cadence = float(observation["cadence_s"])
    if not np.all(np.diff(starts) == count * cadence):
        raise ValueError("Expected contiguous TCB days")
    return (starts[:, None] + cadence * np.arange(count)).ravel()


def fft_branches(wave, count, length, bins):
    """Return positive and conjugate-carrier branches in raw FFT coordinates.

    Mean subtraction and tapering are linear and act separately on each branch.
    Multiplying the original analytic waveform by i yields the +pi/2 response.
    """
    nsource, nt, channels = wave.shape
    bins = np.asarray(bins)
    if (count <= 0 or not 0 < length <= count or nt % count or (count - length) % 2
            or bins.ndim != 1 or not len(bins) or bins.dtype.kind not in "iu"
            or np.any(np.diff(bins) <= 0) or bins[0] <= 0 or bins[-1] >= (length + 1) // 2):
        raise ValueError("Unsupported daily grid")
    crop = (count - length) // 2
    retained = wave.reshape(nsource, nt // count, count, channels)[:, :, crop:crop + length]
    ac = (retained - retained.mean(axis=2, keepdims=True)) * np.hanning(length)[None, None, :, None]
    transformed = np.fft.fft(ac, axis=2)
    return .5 * transformed[:, :, bins], .5 * transformed[:, :, -bins].conj()
