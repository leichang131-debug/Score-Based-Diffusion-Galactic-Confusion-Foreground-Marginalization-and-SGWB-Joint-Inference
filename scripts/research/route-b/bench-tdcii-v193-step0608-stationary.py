#!/usr/bin/env python3
"""Benchmark a synthetic stationary covariance action on one frozen TDC II tier."""

import argparse
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import platform
import resource
import sys
from time import perf_counter

import numpy as np
import scipy

from sgwb_diffusion.likelihoods.tdcii_null_basis import XYZ_BASIS
from sgwb_diffusion.likelihoods.tdcii_stationary_operator import ObservationOperator
from sgwb_diffusion.physics.tdcii_finite_window import (
    real_fft_projection,
    stationary_real_covariance,
)


DEFAULT_PROTOCOL = Path("configs/research/route-b/v193-step0608/protocol.json")
DT = 5.
CHANNEL = np.array([
    [1., .31 + .16j, .05j],
    [.31 - .16j, 1.1, .18],
    [-.05j, .18, .95],
], dtype=np.complex128)
SYNTHETIC_SCOPE = "Synthesized periodic stationary covariance action A F* S F A^T."
LIMITATIONS = (
    "Synthetic spectra and independent numerical vectors. This measures an operator "
    "module, excluding the physical foreground, matrix solve, log determinant, "
    "normalized D/B call, and chain."
)


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def host_peak_bytes():
    scale = 1 if sys.platform == "darwin" else 1024
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * scale


def host_available_bytes():
    path = Path("/proc/meminfo")
    if not path.is_file():
        return None
    for row in path.read_text().splitlines():
        if row.startswith("MemAvailable:"):
            return int(row.split()[1]) * 1024
    return None


def grid(days, raw, crop, bins):
    sample_count = days * raw
    size = raw - 2 * crop
    bins = np.asarray(bins, dtype=np.int64)
    if (sample_count % 2 != 0 or size % 2 != 0 or crop < 1 or days < 1
            or bins[0] < 1 or bins[-1] >= size // 2 or np.any(np.diff(bins) <= 0)):
        raise ValueError("Retained mask and endpoint layout must match the frozen interior-bin design")
    return days, sample_count, size, np.arange(days) * raw + crop, bins


def colour(frequency, parameter, xp):
    shape = 1. + (6. + parameter) / (1. + (frequency / (.002 + .0004 * parameter))**2)
    shape += .4 * xp.cos((1000. + 120. * parameter) * frequency)
    shape[0] = 0.
    shape[-1] = 0.
    return shape


class NumpyStationary:
    """The audited finite observation and separable global stationary spectrum."""

    def __init__(self, layout):
        days, count, size, starts, bins = layout
        self.count = count
        self.dimension = 6 * days * len(bins)
        self.observation = ObservationOperator(count, size, starts, bins)
        self.frequency = np.fft.rfftfreq(count, DT)
        self.channel_multiplier = CHANNEL.conj() / (2 * DT)

    def put(self, value):
        return value

    def get(self, value):
        return value

    def sync(self):
        return None

    def forward(self, value):
        return self.observation.forward(value)

    def adjoint(self, value):
        return self.observation.adjoint(value)

    def spectrum(self, parameter):
        return colour(self.frequency, parameter, np)

    def apply(self, value, spectrum):
        transformed = np.fft.rfft(self.adjoint(value), axis=-2, norm="ortho")
        transformed *= spectrum[:, None]
        stationary = np.fft.irfft(transformed @ self.channel_multiplier.T, n=self.count,
                                  axis=-2, norm="ortho")
        return self.forward(stationary)

    def device_resources(self):
        return {"execution_device": "cpu"}


class TorchStationary:
    """The same interior-bin operator, evaluated in float64/complex128 on torch."""

    def __init__(self, layout, torch, device):
        self.torch = torch
        self.device = device
        days, count, size, starts, bins = layout
        raw = count // days
        self.days = days
        self.count = count
        self.size = size
        self.crop = int(starts[0])
        self.raw = raw
        if not np.array_equal(starts, np.arange(days) * raw + self.crop):
            raise ValueError("Torch benchmark requires disjoint contiguous raw days")
        self.bins = self.put(bins)
        self.dimension = days * len(bins) * 6
        self.window = self.put(np.hanning(size))
        self.basis = self.put(XYZ_BASIS.astype(np.complex128))
        self.channel_multiplier = self.put(CHANNEL.conj() / (2 * DT))
        self.frequency = self.put(np.fft.rfftfreq(count, DT))

    def put(self, value):
        return self.torch.as_tensor(value, device=self.device)

    def get(self, value):
        return value.detach().cpu().numpy()

    def sync(self):
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)

    def forward(self, value):
        cropped = value.reshape(self.days, self.raw, 3)[:, self.crop:self.crop + self.size, :]
        windowed = (cropped - cropped.mean(dim=-2, keepdim=True)) * self.window[:, None]
        retained = self.torch.fft.rfft(windowed, dim=-2).index_select(-2, self.bins)
        stable = retained @ self.basis.T
        return self.torch.cat((stable.real, -stable.imag), dim=-1).reshape(-1)

    def adjoint(self, value):
        packed = value.reshape(self.days, -1, 6)
        spectrum = self.torch.zeros((self.days, self.size // 2 + 1, 3),
                                    dtype=self.torch.complex128, device=self.device)
        spectrum[:, self.bins, :] = self.torch.complex(packed[..., :3], -packed[..., 3:]) @ self.basis
        cropped = self.torch.fft.irfft(spectrum, n=self.size, dim=-2)
        tapered = cropped * (self.size / 2 * self.window[:, None])
        out = self.torch.zeros((self.days, self.raw, 3),
                               dtype=self.torch.float64, device=self.device)
        out[:, self.crop:self.crop + self.size, :] = tapered - tapered.mean(dim=-2, keepdim=True)
        return out.reshape(self.count, 3)

    def spectrum(self, parameter):
        return colour(self.frequency, parameter, self.torch)

    def apply(self, value, spectrum):
        transformed = self.torch.fft.rfft(self.adjoint(value), dim=-2, norm="ortho")
        transformed *= spectrum[:, None]
        stationary = self.torch.fft.irfft(transformed @ self.channel_multiplier.T, n=self.count,
                                         dim=-2, norm="ortho")
        return self.forward(stationary)

    def device_resources(self):
        if self.device.type != "cuda":
            return {"execution_device": "torch_cpu"}
        runtime = self.torch.cuda
        available, total = runtime.mem_get_info(self.device)
        return {
            "execution_device": "cuda",
            "accelerator": runtime.get_device_name(self.device),
            "accelerator_index": self.device.index,
            "torch": self.torch.__version__,
            "cuda": self.torch.version.cuda,
            "current_device_free_bytes": int(available),
            "total_device_bytes": int(total),
            "peak_device_allocated_bytes": int(runtime.max_memory_allocated(self.device)),
            "peak_device_reserved_bytes": int(runtime.max_memory_reserved(self.device)),
        }


def relative(actual, expected):
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


def relative_pair(first, second):
    return float(abs(first - second) / max(abs(first) + abs(second), np.finfo(float).tiny))


def small_dense(builder, rng, limit):
    days, raw, crop = 3, 256, 5
    bins = np.array([1, 4, 5, 8, 27, 33, 34])
    layout = grid(days, raw, crop, bins)
    backend = builder(layout)
    n = raw * days
    size = raw - 2 * crop
    reference_window = {
        "fft_samples": size, "raw_samples_per_segment": raw,
        "raw_start_indices": np.arange(days) * raw, "rfft_bin_indices": bins,
    }
    time_projection = real_fft_projection(reference_window, np.arange(len(bins)))
    spectrum = colour(np.fft.rfftfreq(n, DT), 0., np)[1:-1, None, None] * CHANNEL
    matrix = stationary_real_covariance(np.fft.rfft(time_projection)[:, 1:-1], spectrum, n, DT)

    # Bring the dense reference from [real/imag,day,bin,channel] to the
    # audited [day,bin,Re(stableXYZ),-Im(stableXYZ)] coordinates.
    coordinate_count = len(matrix)
    blocks = matrix.reshape(coordinate_count//3, 3, coordinate_count//3, 3)
    stable = np.einsum("ij,ajbk,lk->aibl", XYZ_BASIS, blocks, XYZ_BASIS,
                       optimize=True).reshape(coordinate_count, coordinate_count)
    order = np.arange(coordinate_count).reshape(2, days, len(bins), 3).transpose(1, 2, 0, 3).ravel()
    signs = np.tile([1., 1., 1., -1., -1., -1.], days * len(bins))
    reference = stable[np.ix_(order, order)] * signs[:, None] * signs

    multiplier = backend.spectrum(0.)
    observed = rng.normal(size=backend.dimension)
    timeseries = rng.normal(size=(n, 3))
    dense = np.column_stack([
        backend.get(backend.apply(backend.put(column), multiplier))
        for column in np.eye(backend.dimension)
    ])
    actual_y = backend.get(backend.forward(backend.put(timeseries)))
    actual_x = backend.get(backend.adjoint(backend.put(observed)))
    evidence = {
        "dimension": backend.dimension,
        "dense_matrix_relative_error": relative(dense, reference),
        "symmetry_relative_error": relative(dense, dense.T),
        "normalized_adjoint_error": relative_pair(np.vdot(actual_y, observed),
                                                  np.vdot(timeseries, actual_x)),
        "min_eigenvalue": float(np.linalg.eigvalsh((dense + dense.T) / 2)[0]),
    }
    if (max(evidence[k] for k in ("dense_matrix_relative_error", "symmetry_relative_error",
                                  "normalized_adjoint_error")) > limit
            or evidence["min_eigenvalue"] <= 0):
        raise ValueError(f"Synthetic dense reference contract failed: {evidence}")
    return evidence


def duration(backend, callable_):
    backend.sync()
    start = perf_counter()
    value = callable_()
    backend.sync()
    return value, perf_counter() - start


def aggregate(seconds):
    return {
        "samples": seconds, "mean": float(np.mean(seconds)),
        "median": float(np.median(seconds)), "p95": float(np.quantile(seconds, .95)),
    }


def measure(builder, backend_name, tier, spec):
    seed = spec["root"]
    tier_count = tier["days"]
    bins = np.arange(tier["bin_first"], tier["bin_last"] + 1, dtype=np.int64)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 1, tier_count, len(bins)])))
    example_rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 1, 126])))
    limit = spec["checks_max_relative"]
    dense = small_dense(builder, example_rng, limit)

    raw, crop = 17280, 33
    shape = grid(tier_count, raw, crop, bins)
    before_memory = host_peak_bytes()
    host_available_at_start = host_available_bytes()
    started = perf_counter()
    case = builder(shape)
    case.sync()
    setup_seconds = perf_counter() - started
    if case.dimension != tier["real_dimension"]:
        raise ValueError("Frozen dimensions and retained mask disagree")
    resources_at_start = case.device_resources()
    y = rng.normal(size=case.dimension)
    z = rng.normal(size=case.dimension)
    y_device = case.put(y)
    z_device = case.put(z)
    spectrum, initial_spectrum_s = duration(case, lambda: case.spectrum(0.))
    cy, cold_s = duration(case, lambda: case.apply(y_device, spectrum))
    cz, _ = duration(case, lambda: case.apply(z_device, spectrum))
    cy, cz = case.get(cy), case.get(cz)
    symmetry = relative_pair(y @ cz, z @ cy)
    rayleigh = [float(y @ cy / (y @ y)), float(z @ cz / (z @ z))]
    if symmetry > limit or min(rayleigh) <= 0 or not all(np.isfinite(q).all() for q in (cy, cz)):
        raise ValueError("Tier stationary operator violates the symmetry or positivity probe")
    reference_error = None
    if backend_name == "cuda":
        cpu = NumpyStationary(shape)
        reference_error = relative(cy, cpu.apply(y, cpu.spectrum(0.)))
        if reference_error > limit:
            raise ValueError("CUDA tier does not reproduce the CPU stationary action")

    warm = []
    for _ in range(spec["warmup"]):
        _, elapsed = duration(case, lambda: case.apply(y_device, spectrum))
        warm.append(elapsed)
    same = []
    for _ in range(spec["repeated_calls"]):
        _, elapsed = duration(case, lambda: case.apply(y_device, spectrum))
        same.append(elapsed)
    different = []
    parameters = np.linspace(-.8, .8, spec["distinct_calls"])
    if len(parameters) != len(np.unique(parameters)) or np.any(parameters == 0):
        raise ValueError("Distinct synthetic spectrum parameters must be unique and exclude the anchor")
    for index, q in enumerate(parameters):
        p, update = duration(case, lambda: case.spectrum(q))
        action, elapsed = duration(case, lambda: case.apply(y_device, p))
        output = case.get(action)
        if not np.isfinite(output).all():
            raise FloatingPointError(f"Nonfinite action at spectrum index {index}")
        different.append({"theta": float(q), "spectral_refresh_seconds": update,
                          "matvec_seconds": elapsed, "total_seconds": update + elapsed})
    return {
        "tier": tier,
        "operator": SYNTHETIC_SCOPE,
        "limitations": LIMITATIONS,
        "layout": {
            "raw_samples_per_day": raw, "raw_cropped_each_side": crop, "cadence_s": DT,
            "fft_samples_per_day": raw - 2 * crop, "periodic_record_samples": shape[1],
            "global_fft": "ortho", "daily_fft": "unscaled", "daily_window": "symmetric Hann",
            "basis": XYZ_BASIS.tolist(), "ordering": "day, bin, Re(stableXYZ), -Im(stableXYZ)",
            "periodic_spectrum_endpoints": "zero global DC and Nyquist",
        },
        "resource_checks": {
            "host_process_hwm_before_tier_bytes": before_memory,
            "host_process_hwm_after_tier_bytes": host_peak_bytes(),
            "host_available_before_bytes": host_available_at_start,
            "host_available_after_bytes": host_available_bytes(),
            "device_before": resources_at_start, "device_after": case.device_resources(),
            "host_hwm_scope": "Whole isolated tier process including small dense correctness oracle.",
        },
        "timing_seconds": {
            "operator_construction_after_small_reference": setup_seconds,
            "first_spectral_build": initial_spectrum_s, "cold_matvec_after_construction": cold_s,
            "warmup_matvec": warm, "same_spectrum_matvec": aggregate(same),
            "distinct_spectrum_calls": different,
            "distinct_spectrum_refresh": aggregate([r["spectral_refresh_seconds"] for r in different]),
            "distinct_spectrum_matvec": aggregate([r["matvec_seconds"] for r in different]),
            "distinct_spectrum_total": aggregate([r["total_seconds"] for r in different]),
        },
        "algebra": {"small_dense": dense, "tier_bilinear_symmetry_relative": symmetry,
                    "positive_rayleigh_quotients": rayleigh,
                    "same_tier_cuda_cpu_max_relative": reference_error},
        "complete_D_calls": 0,
        "complete_B_calls": 0,
        "sampling_transitions": 0,
        "passed": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--tier", required=True)
    parser.add_argument("--backend", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--cuda-index", type=int, default=0)
    parser.add_argument("--host-receipt", type=Path,
                        help="Authenticated, qualified A800 preflight. Omit for local smoke.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"Refusing to replace {args.out}")
    protocol = json.loads(args.protocol.read_text())
    protocol_sha = digest(args.protocol)
    fingerprint = None
    host = None
    if args.host_receipt:
        boot_path = Path("/proc/sys/kernel/random/boot_id")
        boot_id = boot_path.read_text().strip() if boot_path.is_file() else ""
        if not boot_id:
            raise ValueError("A800 proof requires the Linux boot identifier")
        identity = "\n".join((platform.system(), platform.node(), boot_id))
        fingerprint = sha256(identity.encode()).hexdigest()
        host = json.loads(args.host_receipt.read_text())
        if (platform.system() != "Linux" or host.get("protocol_sha256") != protocol_sha
                or host.get("host_fingerprint") != fingerprint or host.get("ready") is not True
                or host.get("hardware_custody_complete") is not True
                or host.get("server_qualified") is not True):
            raise ValueError("A800 receipt is unqualified, or refers to another hardware node")
        inventory = host["gpu_inventory"]["gpu_inventory"]
        label = protocol["host_contract"]["device_name_contains"]
        if not (inventory["exit_code"] == 0 and label in inventory["stdout"]):
            raise ValueError("A800 was not found in the attested inventory")
    spec = protocol["synthetic"]
    if (spec["dtype"] != "float64" or spec["design"] != "spectral_shape_perturbations_v1"
            or spec["warmup"] < 1 or spec["repeated_calls"] < 2 or spec["distinct_calls"] < 2
            or spec["distinct_calls"] % 2 or not 0 < spec["checks_max_relative"] <= 1e-10
            or np.min(np.linalg.eigvalsh(CHANNEL)) <= 0):
        raise ValueError("Invalid frozen synthetic design")
    tier, = [row for row in protocol["tiers"] if row["id"] == args.tier]

    builder = NumpyStationary
    context_seconds = None
    if args.backend == "cuda":
        started = perf_counter()
        import torch
        if not torch.cuda.is_available() or not 0 <= args.cuda_index < torch.cuda.device_count():
            raise RuntimeError("CUDA measurement requested without a visible CUDA device")
        device = torch.device("cuda", args.cuda_index)
        if host and label not in torch.cuda.get_device_name(device):
            raise ValueError("Requested CUDA device is outside the A800 inventory")
        torch.cuda.set_device(device)
        torch.cuda.synchronize(device)
        context_seconds = perf_counter() - started
        torch.cuda.reset_peak_memory_stats(device)
        builder = lambda shape: TorchStationary(shape, torch, device)
    results = measure(builder, args.backend, tier, spec)
    results.update({
        "stage": "v1.9.3 06.0.8 synthetic stationary operator",
        "protocol_sha256": protocol_sha,
        "scope": "a800" if host else "local",
        "host_fingerprint": fingerprint if host else None,
        "host_receipt_sha256": digest(args.host_receipt) if host else None,
        "script_sha256": digest(Path(__file__)),
        "dtype": "float64 and complex128",
        "backend": args.backend,
        "cuda_import_and_context_seconds": context_seconds,
        "hardware": {
            "system": platform.system(), "machine": platform.machine(), "model": platform.processor(),
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "blas_thread_settings": {
                key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                     "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
            },
        },
    })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_name(f".{args.out.name}.{os.getpid()}.tmp")
    with temporary.open("x") as handle:
        json.dump(results, handle, indent=2, allow_nan=False)
        handle.write("\n")
    temporary.replace(args.out)
    print(f"{args.tier} {args.backend} synthetic operator benchmark passed")


if __name__ == "__main__":
    main()
