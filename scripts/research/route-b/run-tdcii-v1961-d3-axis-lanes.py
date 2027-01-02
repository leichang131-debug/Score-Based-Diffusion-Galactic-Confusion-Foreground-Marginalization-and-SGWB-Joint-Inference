#!/usr/bin/env python3
"""Resume registered D3 numerical jobs and preserve child execution failures."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

ROOT = Path("results/research/route-b/v1961-d3-admission")
RUNNER = Path("scripts/research/route-b/audit-tdcii-v1961-d3-projected-axes.py")
PROOF = Path("configs/research/route-b/v1961-d3-admission/projected-axes-protocol.json")


def sha(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_bytes())


def append(path, value):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def run_lane(args, lane, rows, policy_sha):
    trail = args.logs / f"lane-{lane}.jsonl"
    ledger = []
    for row in rows:
        center = row["id"]
        started = perf_counter()
        payload = args.out / f"{center}-axes.npz"
        receipt = args.out / f"{center}-axes.json"
        lock = args.logs / f"{center}.lock"
        if lock.exists():
            ledger.append({"center": center, "state": "lock_present"})
            continue
        if receipt.exists() or payload.exists():
            complete = receipt.is_file() and payload.is_file() and read(receipt).get("payload_sha256") == sha(payload)
            ledger.append({"center": center, "state": "already_complete" if complete else "artifact_incomplete"})
            continue
        started_utc = utc()
        with lock.open("x") as token:
            token.write(f"{os.getpid()} {started_utc}\n")
        attempt = len(list(args.logs.glob(f"{center}-attempt*.txt"))) + 1
        log = args.logs / f"{center}-attempt{attempt:03d}.txt"
        argv = [sys.executable, str(args.runner), "run-center", "--proof", str(args.proof),
                "--cohort", str(args.registry), "--cohort-work", str(args.work), "--out", str(args.out),
                "--bank", str(args.bank), "--scratch", str(args.scratch), "--center", center]
        try:
            append(trail, dict(center=center, event="start", utc=started_utc, attempt=attempt,
                               proof_sha256=policy_sha))
            with log.open("xb") as dest:
                completed = subprocess.run(argv, stdout=dest, stderr=subprocess.STDOUT, check=False)
            state = ("closed" if completed.returncode == 0 and receipt.is_file() and payload.is_file()
                     and read(receipt).get("payload_sha256") == sha(payload) else "process_failed")
            terminal = dict(center=center, event="terminal", state=state, utc=utc(),
                            returncode=completed.returncode, wall_seconds=perf_counter()-started,
                            local_log_sha256=sha(log), attempt=attempt,
                            axis_receipt_sha256=sha(receipt) if receipt.is_file() else None)
            append(trail, terminal)
            ledger.append(terminal)
        finally:
            lock.unlink()
    report = dict(event="lane_summary", lane=lane, utc=utc(), denominator=len(rows),
                  closed=sum(row["state"] in ("closed", "already_complete") for row in ledger),
                  unresolved=[row["center"] for row in ledger if row["state"] not in ("closed", "already_complete")])
    append(trail, report)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--proof", type=Path, default=PROOF)
    ap.add_argument("--runner", type=Path, default=RUNNER)
    ap.add_argument("--registry", type=Path, default=ROOT/"registry.json")
    ap.add_argument("--work", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path, default=ROOT/"axes")
    ap.add_argument("--bank", type=Path, required=True)
    ap.add_argument("--scratch", type=Path, required=True)
    ap.add_argument("--logs", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--centers", nargs="*")
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args()
    policy_sha = sha(args.proof)
    policy = read(args.proof)
    registry = read(args.registry)
    if not 1 <= args.workers <= 3 or policy["registry_sha256"] != sha(args.registry):
        raise ValueError("Invalid lane count or changed registry")
    if policy["projected_implementation_sha256"] != sha(args.runner):
        raise ValueError("Numerical runner differs from the proof")
    roster = set(policy["projected_roster"])
    if args.centers is not None:
        if len(set(args.centers)) != len(args.centers) or not set(args.centers) <= roster:
            raise ValueError("Repeated center or one assigned a dense pilot")
        roster = set(args.centers)
    rows = [row for row in registry["centers"] if row["id"] in roster]
    if len(rows) != len(roster) or not rows:
        raise ValueError("Invalid or empty registered center selection")
    if args.plan_only:
        print(json.dumps(dict(denominator=len(rows), lanes=[[r["id"] for r in rows[i::args.workers]]
                                                           for i in range(args.workers)])))
        return
    for folder in (args.logs, args.out, args.scratch):
        folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        handles = [pool.submit(run_lane, args, i, rows[i::args.workers], policy_sha)
                   for i in range(args.workers)]
        outcome = [handle.result() for handle in handles]
    print(json.dumps(outcome, indent=2))
    if any(r["unresolved"] for r in outcome):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
