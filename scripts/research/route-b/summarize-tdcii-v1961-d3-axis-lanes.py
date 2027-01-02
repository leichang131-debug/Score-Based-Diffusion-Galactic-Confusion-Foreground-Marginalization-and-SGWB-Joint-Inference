#!/usr/bin/env python3
"""Bind terminal D3 hardware lanes to observed times and per-center receipts."""

import argparse
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path
import re
import shutil

ROOT = Path("results/research/route-b/v1961-d3-admission")
CONFIG = Path("configs/research/route-b/v1961-d3-admission")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def read_json_lane(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    starts = [r for r in rows if r["event"] == "start"]
    ends = [r for r in rows if r["event"] == "terminal"]
    summary = [r for r in rows if r["event"] == "lane_summary"]
    if len(summary) != 1 or not starts or not ends or len(ends) != len(starts):
        raise ValueError(f"Incomplete terminal lane {path.name}")
    return starts, ends, summary[0]


def read_console_lane(path):
    event = re.compile(r"(?P<utc>\S+Z) (?P<event>start|closed|terminal process failure) (?P<center>d3-\d{3})")
    rows = []
    trail = path.read_text()
    for line in trail.splitlines():
        if match := event.fullmatch(line):
            rows.append(match.groupdict())
    start = [r for r in rows if r["event"] == "start"]
    ends = [dict(r, state="closed" if r["event"] == "closed" else "process_failed") for r in rows if r["event"] != "start"]
    if not start or len(start) != len(ends) or not re.search(r"lane \d+ finished with \d+ process failures", trail):
        raise ValueError("Conservative lane has no complete terminal log")
    return start, ends


def lane(name, starts, ends, receipts, archive_failure):
    began = {r["center"]: r["utc"] for r in starts}
    ended = {r["center"]: r["utc"] for r in ends}
    if len(began) != len(starts) or len(ended) != len(ends) or set(began) != set(ended):
        raise ValueError(f"{name} repeated or missing center")
    start, finish = min(began.values()), max(ended.values())
    entries = {}
    for e in ends:
        c = e["center"]
        record = dict(status=e["state"], start_utc=began[c], finish_utc=ended[c])
        path = receipts/f"{c}-axes.json"
        if e["state"] == "closed":
            pin = digest(path)
            if e.get("axis_receipt_sha256", pin) != pin:
                raise ValueError(f"Receipt changed after {name}: {c}")
            values = read(path)
            record.update(axis_receipt_sha256=pin, axis_seconds=values["axis_seconds"],
                          wall_seconds=values["wall_seconds"], cpu_seconds=values["spent_cpu_seconds"],
                          axes_passed=values["axes_passed"])
        else:
            record.update(failure_trace=archive_failure(e))
        entries[c] = record
    return dict(name=name, start_utc=start, finish_utc=finish, centers=entries,
                denominator=len(entries), elapsed_wall_seconds=seconds(start, finish),
                closed=sum(e["state"] == "closed" for e in ends),
                process_failures=sum(e["state"] != "closed" for e in ends))


def seconds(start, finish):
    return (datetime.fromisoformat(finish) - datetime.fromisoformat(start)).total_seconds()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--conservative-log", type=Path, required=True)
    parser.add_argument("--work", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    output = []
    receipts = args.work/"axes"
    def archive_failure(entry):
        c = entry["center"]
        if "attempt" in entry:
            origin = args.logs/f"{c}-attempt{entry['attempt']:03d}.txt"
        else:
            origin = args.conservative_log.parent/f"{c}.fast.log"
        target = args.out.parent/"failure-logs"/origin.name
        target.parent.mkdir(exist_ok=True)
        if not target.exists():
            shutil.copyfile(origin, target)
        if digest(origin) != digest(target):
            raise ValueError("Archived failure trace changed")
        return dict(file=target.name, sha256=digest(target))

    for i in range(2):
        first, end, _ = read_json_lane(args.logs/f"lane-{i}.jsonl")
        output.append(lane(f"hybrid_{i}", first, end, receipts, archive_failure))
    first, end = read_console_lane(args.conservative_log)
    output.append(lane("conservative_projected", first, end, receipts, archive_failure))
    started = min(datetime.fromisoformat(r["start_utc"]) for r in output)
    stopped = max(datetime.fromisoformat(r["finish_utc"]) for r in output)
    already = []
    seen = set().union(*(line["centers"].keys() for line in output))
    count = sum(line["denominator"] for line in output)
    expected = read(CONFIG/"protocol.json")["total_centers"]
    if len(seen) != count:
        raise ValueError("Center shared by execution lanes")
    for candidate in sorted(receipts.glob("d3-*-axes.json")):
        c = candidate.name.removesuffix("-axes.json")
        if c not in seen:
            record = read(candidate)
            already.append(dict(center=c, elapsed_wall_seconds=record["wall_seconds"],
                                cpu_seconds=record["spent_cpu_seconds"], sha256=digest(candidate)))
    if len(already)+count != expected:
        raise ValueError("Missing overall denominator")
    result = dict(schema="tdcii-v1961-d3-axis-terminal-lanes-v1", report_utc=datetime.now(timezone.utc).isoformat(),
                  script_sha256=digest(Path(__file__)), registry_sha256=digest(args.work/"registry.json"),
                  expected_centers=expected, early_receipts=already, lanes=output,
                  first_time_in_continuation_utc=started.isoformat(),
                  last_time_in_continuation_utc=stopped.isoformat(),
                  continuation_elapsed_seconds=(stopped-started).total_seconds(),
                  physical_fit_started=False)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
