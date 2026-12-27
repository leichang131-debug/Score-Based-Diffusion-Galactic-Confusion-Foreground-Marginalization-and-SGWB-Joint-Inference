#!/usr/bin/env python3
"""Check 06.0.8 synthetic operator receipts without importing the runner."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np


PROTOCOL = Path("configs/research/route-b/v193-step0608/protocol.json")
BENCH = Path(__file__).with_name("bench-tdcii-v193-step0608-stationary.py")
GIB = 1024**3


def require(condition, label):
    if not condition:
        raise ValueError(label)


def load(path):
    return Path(path).read_text()


def checksum(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def seconds(values, expected_count, label):
    array = np.asarray(values, dtype=float)
    require(array.shape == (expected_count,) and np.isfinite(array).all() and (array > 0.).all(),
            f"Wrong number, nonpositive or nonfinite {label} timings")
    return array


def verify_sample_stats(field, count, name, expected=None):
    values = seconds(field["samples"], count, name)
    if expected is not None:
        np.testing.assert_array_equal(values, expected, err_msg=f"Changed raw timing list for {name}")
    actual = [np.mean(values), np.median(values), np.percentile(values, 95)]
    np.testing.assert_allclose(actual, [field["mean"], field["median"], field["p95"]],
                               rtol=2e-14, atol=0., err_msg=f"Changed aggregates for {name}")
    return dict(zip(("mean", "median", "p95"), map(float, actual), strict=True))


def number_in_range(observed, lower, upper):
    return (type(observed) in (float, int) and np.isfinite(observed)
            and lower <= observed <= upper)


def verify_operator_receipt(receipt, protocol_path=PROTOCOL, *, scope, expected_backend=None,
                            host_receipt=None, host_receipt_sha256=None):
    """Return module timing/identity gates. Host receipt must be supplied for A800 scope."""
    protocol_path = Path(protocol_path)
    protocol = json.loads(load(protocol_path))
    if isinstance(host_receipt, (str, Path)):
        host_receipt_sha256 = checksum(host_receipt)
        host_receipt = json.loads(load(host_receipt))
    if isinstance(receipt, (str, Path)):
        receipt = json.loads(load(receipt))
    label = receipt["tier"]["id"]
    tier, = [item for item in protocol["tiers"] if label == item["id"]]
    spec = protocol["synthetic"]
    budget = protocol["budgets"]
    backend = receipt["backend"]
    require(receipt["tier"] == tier and receipt["passed"] is True
            and receipt["protocol_sha256"] == checksum(protocol_path)
            and receipt["script_sha256"] == checksum(BENCH)
            and receipt["dtype"] == "float64 and complex128"
            and receipt["scope"] == scope
            and backend in ("cpu", "cuda")
            and (expected_backend is None or expected_backend == backend),
            f"{label} operator identity or status changed")
    require(all(type(receipt[key]) is int and receipt[key] == 0
                for key in ("complete_D_calls", "complete_B_calls", "sampling_transitions")),
            f"{label} operator receipt cannot supply physical-likelihood or MCMC counts")
    require(tier["real_dimension"] == 6 * tier["days"] * (tier["bin_last"] - tier["bin_first"] + 1),
            f"{label} incorrect physical coordinate count")

    layout = receipt["layout"]
    contract = protocol["coordinate_contract"]
    require(layout["cadence_s"] == contract["cadence_seconds"]
            and layout["raw_samples_per_day"] == contract["raw_samples_per_day"]
            and layout["raw_cropped_each_side"] == contract["crop_per_end"]
            and layout["fft_samples_per_day"] == contract["fft_samples_per_day"]
            and layout["periodic_record_samples"] == tier["days"] * contract["raw_samples_per_day"]
            and layout["global_fft"] == "ortho" and layout["daily_fft"] == "unscaled"
            and layout["daily_window"] == "symmetric Hann"
            and layout["basis"] == [[1, -1, 0], [1, 1, -2], [1, 1, 1]]
            and layout["ordering"] == "day, bin, Re(stableXYZ), -Im(stableXYZ)"
            and layout["periodic_spectrum_endpoints"] == "zero global DC and Nyquist",
            f"{label} stationary coordinate or FFT convention changed")

    timing = receipt["timing_seconds"]
    seconds([timing[name] for name in ("operator_construction_after_small_reference",
                                       "first_spectral_build", "cold_matvec_after_construction")],
            3, "cold acquisition")
    seconds(timing["warmup_matvec"], spec["warmup"], "warmup matvec")
    same = verify_sample_stats(timing["same_spectrum_matvec"], spec["repeated_calls"], "same-spectrum")
    different = timing["distinct_spectrum_calls"]
    require(len(different) == spec["distinct_calls"], "Incorrect distinct-spectrum sample size")
    parameters = [row["theta"] for row in different]
    np.testing.assert_array_equal(parameters, np.linspace(-.8, .8, len(different)))
    durations = {}
    for suffix, key in (("refresh", "spectral_refresh_seconds"), ("matvec", "matvec_seconds"),
                        ("total", "total_seconds")):
        durations[suffix] = verify_sample_stats(
            timing[f"distinct_spectrum_{suffix}"], spec["distinct_calls"], suffix,
            [row[key] for row in different])
    for row in different:
        require(row["total_seconds"] == row["spectral_refresh_seconds"] + row["matvec_seconds"],
                f"{label} distinct spectrum row has inconsistent sum")

    algebra = receipt["algebra"]
    dense = algebra["small_dense"]
    metrics = [algebra["tier_bilinear_symmetry_relative"],
               *[dense[key] for key in ("dense_matrix_relative_error", "symmetry_relative_error",
                                         "normalized_adjoint_error")]]
    if backend == "cuda":
        metrics.append(algebra["same_tier_cuda_cpu_max_relative"])
    require(dense["dimension"] == 126 and len(algebra["positive_rayleigh_quotients"]) == 2
            and all(number_in_range(value, 0., spec["checks_max_relative"]) for value in metrics)
            and all(number_in_range(value, np.finfo(float).tiny, np.inf)
                    for value in (dense["min_eigenvalue"], *algebra["positive_rayleigh_quotients"])),
            f"{label} adjoint, CPU/CUDA agreement, or positivity failed")

    resources = receipt["resource_checks"]
    ahead = resources["host_process_hwm_before_tier_bytes"]
    maximum = resources["host_process_hwm_after_tier_bytes"]
    require(type(ahead) is int and type(maximum) is int and 0 < ahead <= maximum,
            f"{label} invalid host memory high-water mark")
    rss_passed = maximum <= budget["job_cpu_rss_gib_max"] * GIB
    gpu = resources["device_after"]
    gpu_max = None
    gpu_passed = None
    if backend == "cuda":
        gpu_before = resources["device_before"]
        gpu_max = gpu["peak_device_reserved_bytes"]
        allocated = gpu["peak_device_allocated_bytes"]
        require(type(gpu_max) is int and type(allocated) is int and 0 < allocated <= gpu_max
                <= gpu["total_device_bytes"] and gpu["execution_device"] == "cuda"
                and gpu_before["accelerator"] == gpu["accelerator"]
                and gpu_before["accelerator_index"] == gpu["accelerator_index"],
                f"{label} invalid CUDA peak-memory counters")
        gpu_passed = gpu_max <= min(budget["four_chain_gpu_gib_max"] * GIB,
                                    gpu_before["current_device_free_bytes"]
                                    + gpu_before["peak_device_reserved_bytes"])
    else:
        require(gpu == resources["device_before"] == {"execution_device": "cpu"}
                and algebra["same_tier_cuda_cpu_max_relative"] is None,
                f"{label} CPU receipt claims CUDA fields")

    hardware = receipt["hardware"]
    if scope == "a800":
        require(host_receipt is not None and hardware["system"] == "Linux"
                and host_receipt.get("protocol_sha256") == checksum(protocol_path)
                and host_receipt_sha256 and receipt["host_receipt_sha256"] == host_receipt_sha256
                and receipt["host_fingerprint"] == host_receipt["host_fingerprint"]
                and len(receipt["host_fingerprint"]) == 64
                and host_receipt.get("server_qualified") is True
                and host_receipt.get("hardware_custody_complete") is True
                and host_receipt.get("ready") is True,
                "Actual A800-host execution requires independently archived host inventory")
        inventory = host_receipt["gpu_inventory"]["gpu_inventory"]
        a800_model = protocol["host_contract"]["device_name_contains"]
        require(inventory["exit_code"] == 0 and
                any(a800_model in line for line in inventory["stdout"].splitlines()),
                "A800 identity was not established by device inventory")
        if backend == "cuda":
            require(protocol["host_contract"]["device_name_contains"] in gpu["accelerator"],
                    "CUDA receipt did not use an A800")
        expected_threads = str(protocol["host_contract"]["threads_per_chain"])
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            require(hardware["blas_thread_settings"][key] == expected_threads,
                    f"Unexpected thread setting {key}")
    else:
        require(scope == "local" and host_receipt is None
                and receipt["host_fingerprint"] is None and receipt["host_receipt_sha256"] is None,
                "Explicitly choose a local or A800 scope")
    return {
        "tier": label, "scope": scope, "module": "synthetic_stationary_covariance_action",
        "backend": backend, "independent_receipt_verified": True,
        "module_resource_gates_passed": rss_passed and gpu_passed is not False,
        "host_process_hwm_bytes": maximum, "cuda_reserved_peak_bytes": gpu_max,
        "small_dense_relative_error": dense["dense_matrix_relative_error"],
        "tier_bilinear_symmetry_relative": algebra["tier_bilinear_symmetry_relative"],
        "timing_seconds": {"same_spectrum": same, "distinct_spectra": durations},
        "qualifies_full_likelihood_or_sampling_budget": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--scope", choices=("local", "a800"), required=True)
    parser.add_argument("--host-receipt", type=Path)
    parser.add_argument("--backend", choices=("cpu", "cuda"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("receipts", type=Path, nargs="+")
    args = parser.parse_args()
    policy = json.loads(load(args.protocol))
    rows = [verify_operator_receipt(path, args.protocol, scope=args.scope,
                                    expected_backend=args.backend, host_receipt=args.host_receipt)
            for path in args.receipts]
    found = [row["tier"] for row in rows]
    require(found == [row["id"] for row in policy["tiers"] if row["id"] in found],
            "Synthetic measurements must retain frozen order and distinct tiers")
    report = {
        "protocol_sha256": checksum(args.protocol), "scope": args.scope,
        "host_receipt_sha256": checksum(args.host_receipt) if args.host_receipt else None,
        "inputs_sha256": {path.name: checksum(path) for path in args.receipts},
        "all_seven_registered_tiers_present": len(found) == len(policy["tiers"]),
        "all_module_resource_gates_passed": all(row["module_resource_gates_passed"] for row in rows),
        "full_target_qualification": False,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Independently verified {len(rows)} {args.scope} stationary receipts")


if __name__ == "__main__":
    main()
