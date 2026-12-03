#!/usr/bin/env python3
"""Check the exact benchmark workload and summarize CPU/A800 agreement."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import statistics
from tempfile import NamedTemporaryFile


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--validation-dir", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    args = parser.parse_args()
    evidence = args.evidence
    cpu_path = evidence / "cpu-timing.json"
    gpu_path = evidence / "gpu/gpu-timing.json"
    mem_path = evidence / "gpu/gpu-memory.json"
    local_path = args.validation_dir / "cpu-timing.json"
    cpu, gpu, local, mem, timing = map(load, (cpu_path, gpu_path, local_path, mem_path, args.protocol))
    timing = timing["timing"]
    identity = digest(args.validation_dir / "validation.json")
    if ((cpu["backend"], gpu["backend"], local["backend"]) != ("cpu", "gpu", "cpu")
            or not all(item["x64"] and item["selection_sha256"] == identity and not item["failures"]
                       for item in (cpu, gpu, local))
            or len({i["matrix_sha256"] for i in (cpu, gpu, local)}) != 1
            or mem["returncode"]
            or (mem["sampled_peak_gpu_memory_mib"] is None and mem.get("jax_allocator_peak_bytes") is None)
            or mem["sampled_peak_gpu_memory_mib"] != max((r["used_mib"] for r in mem["samples"]), default=None)):

        raise ValueError("Incomplete benchmarking backend, selection or GPU memory evidence")
    models = {}
    count = timing["cold_calls"] + timing["warmup_calls"] + timing["measured_calls"]
    expected = [(law, point) for law in timing["laws"] for point in timing["cases"]]
    pair_limit, absolute_limit = 0.1, 1e-4
    if not cpu["models"].keys() == gpu["models"].keys() == local["models"].keys():
        raise ValueError("Benchmark model set differs")
    for name, c in cpu["models"].items():
        g, l = gpu["models"][name], local["models"][name]
        by_law = {law: [] for law in timing["laws"]}
        differences = {"log_g": [], "log_r": [], "log_b": []}
        if any(len(m["rows"]) != count for m in (c, g, l)):
            raise ValueError("Incomplete timing iterations")
        for index, (a, b, prior) in enumerate(zip(c["rows"], g["rows"], l["rows"], strict=True)):
            for row in (a, b, prior):
                if (row["law"], row["label"]) != expected[index % len(expected)]:
                    raise ValueError("Timing workload differs")
            for key in ("log_g", "log_r"):
                differences[key].append(b[key] - a[key])
            delta = differences["log_g"][-1] + differences["log_r"][-1]
            differences["log_b"].append(delta)
            by_law[a["law"]].append(delta)
        maximum = {key: max(map(abs, values)) for key, values in differences.items()}
        pair = max(max(values) - min(values) for values in by_law.values())
        if max(maximum.values()) >= absolute_limit or pair >= pair_limit:
            raise ValueError(f"Numerical disagreement for {name}: {maximum}, {pair}")
        models[name] = {
            "cpu_first_s": c["rows"][0]["seconds"], "gpu_first_s": g["rows"][0]["seconds"],
            "cpu_median_s": c["median_seconds"], "gpu_median_s": g["median_seconds"],
            "cpu_p95_s": c["p95_seconds"], "gpu_p95_s": g["p95_seconds"],
            "cpu_to_gpu_speed_ratio": c["median_seconds"] / g["median_seconds"],
            "cpu_median_nfe": statistics.median(r["nfe"] for r in c["rows"][-timing["measured_calls"]:]),
            "gpu_median_nfe": statistics.median(r["nfe"] for r in g["rows"][-timing["measured_calls"]:]),
            "gpu_cpu_absolute_error_nat": maximum, "gpu_cpu_parameter_pair_error_nat": pair,
        }
    report = {"status": "passed", "selection_sha256": identity,
              "matrix_sha256": cpu["matrix_sha256"], "input_manifest_sha256": digest(evidence/"SHA256SUMS"),
              "raw_sha256": {str(p.relative_to(evidence)): digest(p) for p in (cpu_path, gpu_path, mem_path)},
              "x64": True, "measured_calls_per_backend_and_model": timing["measured_calls"],
              "sampled_peak_gpu_memory_mib": mem["sampled_peak_gpu_memory_mib"],
              "jax_allocator_peak_bytes": mem.get("jax_allocator_peak_bytes"),
              "cross_backend_absolute_threshold_nat": absolute_limit,
              "cross_backend_pair_threshold_nat": pair_limit,
              "locked_test_accessed": False, "models": models}
    with NamedTemporaryFile(mode="w", dir=evidence, delete=False) as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    Path(output.name).replace(evidence / "comparison.json")


if __name__ == "__main__":
    main()
