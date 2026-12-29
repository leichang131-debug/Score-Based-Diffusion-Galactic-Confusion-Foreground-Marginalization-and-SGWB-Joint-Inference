#!/usr/bin/env python3
"""Measure actual production elapsed time including concurrency and restart gaps."""

import argparse
from datetime import datetime
from hashlib import file_digest
import json
from math import fsum
from pathlib import Path

LANES = ("worker-0", "worker-1")


def events(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(row) for row in stream.readlines() if row.endswith("\n")]


def stamp(event):
    value = datetime.fromisoformat(event["utc"])
    if value.utcoffset() is None:
        raise ValueError("Unzoned duration evidence")
    return value


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_lane(root, lane):
    journal = root / lane / "invocations.jsonl"
    if not journal.exists():
        return None
    data = events(journal)
    active = None
    invocations = []
    last = None
    for row in data:
        current = stamp(row)
        if last is not None and current < last:
            raise ValueError(f"Invocations out of order in {lane}")
        last = current
        if row["mode"] != "production":
            raise ValueError(f"Wrong invocation scope in {lane}")
        if row["event"] == "start":
            if active is not None:
                invocations.append({"pid": active["pid"], "start_utc": active["utc"], "exit_utc": None,
                                    "next_durable_record_utc": row["utc"], "wall_seconds": None,
                                    "disposition": "lost_exit"})
            active = row
        elif row["event"] == "exit" and active is not None and row["pid"] == active["pid"]:
            invocations.append({"pid": active["pid"], "start_utc": active["utc"], "exit_utc": row["utc"],
                                "wall_seconds": row["wall_seconds"], "disposition": "closed"})
            active = None
        else:
            raise ValueError(f"Unexpected PID or journal event in {lane}")
    if active is not None:
        invocations.append({"pid": active["pid"], "start_utc": active["utc"], "exit_utc": None,
                            "wall_seconds": None, "disposition": "open"})
    return {"lane": lane, "invocations_sha256": sha256(journal), "invocations": invocations,
            "recorded_worker_seconds": fsum(r["wall_seconds"] for r in invocations
                                            if r["wall_seconds"] is not None)}


def report(root):
    lanes = [row for lane in LANES if (row := read_lane(root, lane)) is not None]
    records = [item for row in lanes for item in row["invocations"]]
    started = [datetime.fromisoformat(row["start_utc"]) for row in records]
    stopped = [datetime.fromisoformat(row["exit_utc"]) for row in records if row["exit_utc"] is not None]
    all_lanes_have_exit = len(lanes) == len(LANES) and all(
        lane["invocations"] and lane["invocations"][-1]["disposition"] == "closed" for lane in lanes)
    return {"schema": "tdcii-v193-step065a-formal-wall-journal-v1",
            "recorded_worker_seconds": fsum(row["recorded_worker_seconds"] for row in lanes),
            "earliest_worker_start_utc": min(started).isoformat() if started else None,
            "latest_recorded_worker_exit_utc": max(stopped).isoformat() if stopped else None,
            "elapsed_through_last_recorded_exit_seconds": (max(stopped)-min(started)).total_seconds()
                if started and stopped else None,
            "all_workers_have_terminal_exit": all_lanes_have_exit,
            "lost_exit_count": sum(row["disposition"] == "lost_exit" for row in records),
            "open_invocation_count": sum(row["disposition"] == "open" for row in records),
            "lanes": lanes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.out.open("x", encoding="utf-8") as outfile:
        json.dump(report(args.root), outfile, indent=2, allow_nan=False)
        outfile.write("\n")


if __name__ == "__main__":
    main()
