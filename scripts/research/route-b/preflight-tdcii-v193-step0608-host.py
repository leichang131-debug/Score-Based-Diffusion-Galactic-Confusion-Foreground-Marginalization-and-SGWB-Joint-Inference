#!/usr/bin/env python3
"""Collect a read-only A800 device and resource receipt for the frozen 06.0.8 plan."""

import argparse
from hashlib import file_digest, sha256
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from time import time


PROTOCOL = Path("configs/research/route-b/v193-step0608/protocol.json")


def sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    candidate = Path(path)
    return candidate.read_text().strip() if candidate.is_file() else None


def run(args):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=30)
    except (FileNotFoundError, subprocess.TimeoutExpired) as error:
        return {"argv": args, "exit_code": None, "stdout": "", "stderr": str(error)}
    return {"argv": args, "exit_code": result.returncode, "stdout": result.stdout, "stderr": result.stderr}


def audit(protocol, workspace):
    cfg = json.loads(protocol.read_text())
    hardware = {
        "gpu_inventory": run(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total,memory.free",
                              "--format=csv,noheader,nounits"]),
        "gpu_compute_processes": run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
                                     "--format=csv,noheader,nounits"]),
        "cpu": run(["lscpu"]),
        "memory": run(["free", "-b"]),
        "disk": run(["df", "-Pk", str(workspace)]),
    }
    available = shutil.disk_usage(workspace).free
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    cg_files = ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current",
                "/sys/fs/cgroup/cpu.max", "/sys/fs/cgroup/cpuset.cpus.effective",
                "/sys/fs/cgroup/memory/memory.limit_in_bytes",
                "/sys/fs/cgroup/memory/memory.usage_in_bytes")
    packages = {}
    for name in ("numpy", "scipy", "torch", "arviz", "matplotlib", "h5py", "psutil"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    missing = [path for path in cfg["pinned_sha256"] if not Path(path).is_file()]
    mismatches = [path for path, frozen in cfg["pinned_sha256"].items()
                  if path not in missing and sha(path) != frozen]
    inventory = hardware["gpu_inventory"]
    nvidia_host = (platform.system() == "Linux" and inventory["exit_code"] == 0
                   and cfg["host_contract"]["device_name_contains"] in inventory["stdout"])
    boot = read("/proc/sys/kernel/random/boot_id") or ""
    fingerprint = sha256(("\n".join((platform.system(), platform.node(), boot))).encode()).hexdigest()
    # Preserve the worker's actual CPU affinity, the cgroup ceiling and the
    # filesystem allocation independently from the hardware model.
    return {
        "host_fingerprint": fingerprint,
        "stage": cfg["stage"], "protocol_sha256": sha(protocol), "observed_utc_epoch_seconds": time(),
        "platform": platform.platform(), "python": platform.python_version(), "packages": packages,
        "thread_limits": {key: os.environ.get(key) for key in
                          ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                           "VECLIB_MAXIMUM_THREADS")},
        "gpu_inventory": hardware,
        "cpu_affinity": affinity, "cgroup": {path: read(path) for path in cg_files},
        "scratch_available_bytes": available, "missing_pinned_files": missing,
        "mismatched_pinned_files": mismatches, "server_qualified": nvidia_host,
        "hardware_custody_complete": nvidia_host and hardware["gpu_compute_processes"]["exit_code"] == 0,
        "ready": nvidia_host and not missing and not mismatches and
                 all(packages[x] is not None for x in ("numpy", "scipy", "torch", "arviz")),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--workspace", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--local-smoke", action="store_true")
    args = parser.parse_args()
    report = audit(args.protocol, args.workspace)
    if args.local_smoke:
        report["ready"] = False
        report["status"] = "local_smoke"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
    print(json.dumps({key: report[key] for key in ("ready", "server_qualified", "missing_pinned_files",
                                                   "mismatched_pinned_files")}, indent=2))
    if not args.local_smoke and not report["ready"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
