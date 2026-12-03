#!/usr/bin/env python3
"""Run the P5.6 GPU benchmark and sample its process-level GPU memory."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter, sleep


def sample(pid):
    fields = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=5,
    )
    used = []
    for row in fields.stdout.splitlines():
        process, memory = (field.strip() for field in row.split(","))
        if process == str(pid) and memory.isdigit():
            used.append(int(memory))
    return sum(used) if used else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    command = [
        sys.executable, str(Path(__file__).with_name("run-tdcii-p5-validation-timing.py")),
        "--cohort", str(args.cohort), "--benchmark-selection", str(args.selection),
        "--benchmark-output", str(args.output_dir / "gpu-timing.json"), "--backend", "gpu",
    ]
    env = os.environ | {"JAX_PLATFORMS": "cuda", "JAX_ENABLE_X64": "1", "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    samples, errors = [], []
    start = perf_counter()
    with (args.output_dir / "gpu.log").open("w") as log, subprocess.Popen(
        command, stdout=log, stderr=subprocess.STDOUT, env=env
    ) as job:
        while job.poll() is None:
            try:
                value = sample(job.pid)
                if value is not None:
                    samples.append({"elapsed_seconds": perf_counter()-start, "used_mib": value})
            except (ValueError, OSError, subprocess.SubprocessError) as error:
                errors.append(type(error).__name__)
            sleep(.15)
    timing_path = args.output_dir / "gpu-timing.json"
    allocator = json.loads(timing_path.read_text()).get("gpu_allocator", []) if timing_path.is_file() else []
    peaks = [item["bytes"].get("peak_bytes_in_use") for item in allocator]
    report = {
        "jax_allocator_peak_bytes": max((n for n in peaks if n is not None), default=None),
        "returncode": job.returncode, "elapsed_seconds": perf_counter()-start,
        "sampled_peak_gpu_memory_mib": max((sample["used_mib"] for sample in samples), default=None),
        "poll_interval_seconds": .15, "samples": samples, "sampling_errors": errors,
    }
    (args.output_dir / "gpu-memory.json").write_text(json.dumps(report, indent=2)+"\n")
    if job.returncode or (not samples and report["jax_allocator_peak_bytes"] is None):
        raise SystemExit("GPU run or per-process memory monitor requires review")


if __name__ == "__main__":
    main()
