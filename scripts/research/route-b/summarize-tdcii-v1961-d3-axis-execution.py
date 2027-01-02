#!/usr/bin/env python3
"""Recompute D3 endpoint margins, verify execution receipts, and summarize cost."""

import argparse
from fractions import Fraction
from hashlib import file_digest
import json
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path("results/research/route-b/v1961-d3-admission")
PROTOCOLS = Path("configs/research/route-b/v1961-d3-admission")
GATES = {key: Fraction(value) for key, value in
         (("arithmetic", "4e-11"), ("whitening", "2e-11"), ("source", "4e-11"), ("total", "1e-10"))}


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def require(passed, reason):
    if not passed:
        raise ValueError(reason)


def fraction(number):
    return Fraction(float(number))


def endpoints(pack, limits):
    maxima = {key: (Fraction(0), None, None) for key in limits}
    failures = []
    smallest = None
    for axis, estimates in enumerate(zip(pack["phase"], pack["phase_arithmetic_radius"], pack["phase_white_radius"],
                                         pack["four_ray"], pack["four_ray_arithmetic_radius"],
                                         pack["four_ray_white_radius"], strict=True)):
        phase, arithmetic, white, ray, ray_arithmetic, ray_white = map(fraction, estimates)
        stop = abs(phase-ray) > arithmetic + ray_arithmetic
        for route, est, ar, wh in (("phase", phase, arithmetic, white), ("four_ray", ray, ray_arithmetic, ray_white)):
            lower = est-ar-wh
            if smallest is None or lower < smallest[0]:
                smallest = lower, axis, route
            if lower <= 0:
                stop = True
                continue
            for component, radius in (("arithmetic", ar), ("whitening", wh), ("source", Fraction(0)), ("total", ar+wh)):
                rel = radius/lower
                if maxima[component][1] is None or rel > maxima[component][0]:
                    maxima[component] = rel, axis, route
                stop |= rel > limits[component]
        if stop:
            failures.append(axis)
    return maxima, failures, smallest


def check_stage_registry(registered):
    old = read(PROTOCOLS/"axes-protocol.json")
    projected = read(PROTOCOLS/"projected-axes-protocol.json")
    hybrid = read(PROTOCOLS/"hybrid-axes-protocol.json")
    def satisfy(key, policy):
        return len(set(policy[key])) == len(policy[key])
    require(satisfy("pilots", old) and satisfy("prior_projected_roster", hybrid) and
            satisfy("projected_roster", hybrid) and
            set(old["pilots"]) | set(hybrid["prior_projected_roster"]) | set(hybrid["projected_roster"]) == registered
            and len(old["pilots"]) + len(hybrid["prior_projected_roster"]) + len(hybrid["projected_roster"]) == len(registered),
            "Numerical methods overlap or omit a registered center")
    return ({center: method for method, ids in (("dense_pilot", old["pilots"]),
             ("projected", hybrid["prior_projected_roster"]), ("hybrid", hybrid["projected_roster"])) for center in ids},
            {row["implementation_sha256"] for row in (old,)} |
            {row["projected_implementation_sha256"] for row in (projected, hybrid)})


def summarize(root):
    registry = read(root/"registry.json")
    labels = {row["id"]: row for row in registry["centers"]}
    assigned, approved = check_stage_registry(set(labels))
    policy = read(PROTOCOLS/"protocol.json")
    require(set(labels) and len(labels) == policy["total_centers"], "Wrong roster denominator")
    totals = {key: (Fraction(0), None, None, None) for key in GATES}
    sparse, numerics, missing = [], [], []
    min_lower = None
    for center, row in labels.items():
        path, pack = (root/"axes"/f"{center}-axes.{suffix}" for suffix in ("json", "npz"))
        if not path.exists():
            missing.append(center)
            continue
        receipt = read(path)
        require(receipt["center"] == row and receipt["registry_sha256"] == sha(root/"registry.json")
                and receipt["implementation_sha256"] in approved and receipt["axis_count"] == 256
                and receipt["coefficient_batches"] == 720 and receipt["source_count"] == 218_547
                and receipt["independent_projection_agreements"] == 4_096
                and receipt["payload_sha256"] == sha(pack) and receipt["source_relative_error"] == 0
                and not receipt["physical_fit_started"], "Per-center receipt has changed")
        with np.load(pack, allow_pickle=False) as population:
            ratios, failures, lower = endpoints(population, GATES)
        require(256-len(failures) == receipt["axes_passed"], "Independent exact endpoint result disagrees")
        for key, (value, axis, route) in ratios.items():
            if totals[key][1] is None or value > totals[key][0]:
                totals[key] = value, center, axis, route
        if min_lower is None or lower[0] < min_lower[0]:
            min_lower = lower[0], center, lower[1], lower[2]
        sparse.extend({"center": center, "axis": i} for i in failures)
        st = receipt["numerical"]
        numerics.append(dict(center=center, role=row["role"], layer=row["layer"], method=assigned[center],
                             anchor=st.get("anchor_method", "full_dense"),
                             compensation_retries=len(receipt.get("rejected_projected_attempts", ())),
                             dense_fallback=(root/"axes"/f"{center}-projected-attempts.json").exists(),
                             wall_seconds=receipt["wall_seconds"], cpu_seconds=receipt["spent_cpu_seconds"],
                             stages_seconds=st["timing_s"], content_sha256=sha(path)))
    methods = {}
    for method in sorted(set(assigned.values())):
        rows = [r for r in numerics if r["method"] == method]
        if not rows:
            continue
        stage_names = set().union(*(r["stages_seconds"].keys() for r in rows))
        wall = [r["wall_seconds"] for r in rows]
        methods[method] = dict(count=len(rows), median_wall_seconds=median(wall), min_wall_seconds=min(wall),
                               max_wall_seconds=max(wall), total_wall_seconds=sum(wall),
                               total_cpu_seconds=sum(r["cpu_seconds"] for r in rows),
                               median_seconds_by_original_stage={stage: median([r["stages_seconds"][stage] for r in rows
                                                                               if stage in r["stages_seconds"]])
                                                                 for stage in sorted(stage_names)})
    report = dict(schema="tdcii-v1961-d3-axis-execution-independent-cost-v1",
                  registry_sha256=sha(root/"registry.json"), verifier_sha256=sha(Path(__file__)),
                  expected_centers=len(labels), audited_centers=len(numerics), missing_centers=missing,
                  expected_axes=len(labels)*256, audited_axes=len(numerics)*256,
                  accepted_axes=len(numerics)*256-len(sparse),
                  failures=sparse, cost_by_registered_method=methods, centers=numerics,
                  highest_by_component={key: dict(relative=float(v), relative_as_fraction=str(v),
                      center=center, axis=axis, route=route, limit=float(GATES[key]),
                      fraction_of_budget=float(v/GATES[key])) for key,(v,center,axis,route) in totals.items()},
                  smallest_positive_lower=None if min_lower is None else dict(
                      lower=float(min_lower[0]), center=min_lower[1], axis=min_lower[2], route=min_lower[3]),
                  dense_fallback_count=sum(r["dense_fallback"] for r in numerics),
                  retained_compensation_retries=sum(r["compensation_retries"] for r in numerics),
                  physical_fit_started=False, full_coverage=not missing and not sparse)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    report = summarize(args.work)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Independent numerical-cost audit {report['accepted_axes']}/{report['expected_axes']}")


if __name__ == "__main__":
    main()
