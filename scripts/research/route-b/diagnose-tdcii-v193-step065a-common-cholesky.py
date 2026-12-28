#!/usr/bin/env python3
"""Separate source, covariance chart and Cholesky algorithm effects at selected cells."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np

from tdcii_v193_step062_gaussian import DenseGaussian
from tdcii_v193_step065_reference import blocked_factor


RESULTS = Path("results/research/route-b")
SCRIPTS = Path("scripts/research/route-b")
LEGACY = SCRIPTS / "verify-tdcii-v193-step065a-rebuild-canary.py"
PLAN = Path("configs/research/route-b/v193-step065a/triangle-forward-missing-only.json")
OLD_CONTROLS = RESULTS / "v193-step065a-spatial-whitening-recheck"
FAMILIES = ("diagonal", "strict_mixed")
ACTIONS = ("A_source_A_chart", "B_source_A_chart", "B_source_B_chart", "B_source_B_independent_chart")
PHASES = ((1., 0., .25), (1., 1., .0625), (0., 1., .25), (1., -1., .0625))


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def select_cells(center, new_canary):
    paths = {"prior_spatial": OLD_CONTROLS / f"canary-{center}.json"}
    if new_canary is not None:
        paths["new_triangle"] = new_canary
    picks = {}
    parents = {}
    for label, path in paths.items():
        report = read(path)
        if "observed_all_coordinate_discrepancy" not in report:
            report = report["candidate_replay"]
        cells = report["observed_all_coordinate_discrepancy"]
        for family in FAMILIES:
            pair = cells[family]["worst_coordinate"]
            if pair is not None:
                picks.setdefault(tuple(pair), []).append(f"{label}/{family}")
        parents[label] = digest(path)
    return picks, parents


def projected_powers(factors, columns, pull, rows, cols):
    cosine, sine = (factor @ pull[columns] for factor in factors)
    total = np.zeros(len(rows))
    for a, b, weight in PHASES:
        ray = (a*cosine + b*sine)**2
        total += weight * np.sum(ray[:, rows] * ray[:, cols], axis=0)
    return total


def sums_at_cells(roots, manifests, factors, weights, picks):
    unique = np.asarray(sorted({value for pair in picks for value in pair}))
    index = {int(value): i for i, value in enumerate(unique)}
    rows, cols = (np.asarray([index[pair[axis]] for pair in picks]) for axis in (0, 1))
    rhs = np.zeros((len(factors[0].scale), len(index)))
    rhs[unique, np.arange(len(index))] = 1
    pulls = tuple(factor.whiten_adjoint(rhs) for factor in factors)
    sums = np.zeros((len(ACTIONS), len(weights), len(picks)))
    samples = np.zeros(len(weights), dtype=int)
    for first, second in zip(*(m["coefficient_files"] for m in manifests), strict=True):
        if first["file"] != second["file"] or first["band_index"] != second["band_index"]:
            raise ValueError("Source grouping changed")
        with np.load(roots[0] / first["file"], allow_pickle=False) as a:
            raw_a = (a["cosine"], a["sine"])
            columns = a["columns"]
            with np.load(roots[1] / second["file"], allow_pickle=False) as b:
                for key in ("source_rows", "source_ids", "columns"):
                    if not np.array_equal(a[key], b[key]):
                        raise ValueError(f"Source layout changed: {first['file']}")
                raw_b = (b["cosine"], b["sine"])
            band = first["band_index"]
            samples[band] += len(raw_a[0])
            contribution = weights[band]**2
            for k, (raw, pull) in enumerate(zip((raw_a, raw_b, raw_b, raw_b), (pulls[0], *pulls), strict=True)):
                sums[k, band] += contribution * projected_powers(raw, columns, pull, rows, cols)
    if int(samples.sum()) != 218547:
        raise ValueError("Source denominator changed")
    return sums, samples


def contrasts(sums):
    values = sums.sum(axis=1)
    denominator = values[-1]
    if not (np.isfinite(values).all() and denominator > 0 and np.all(values >= 0)):
        raise ValueError("Invalid legacy contraction denominator")
    by_band = -np.diff(sums, axis=0) / denominator
    source, covariance, algorithm = by_band.sum(axis=1)
    return {
        "four_phase_contractions": dict(zip(ACTIONS, values.tolist(), strict=True)),
        "signed_total_legacy_relative_difference": float((values[0] - values[-1]) / denominator),
        "signed_source_factor_difference_same_chart": float(source),
        "signed_covariance_chart_difference_same_cholesky": float(covariance),
        "signed_cholesky_algorithm_difference_same_sources_and_covariance": float(algorithm),
        "relative_source_factor_difference_same_chart": float(abs(values[0] - values[1]) / values[1]),
        "relative_per_band": [{"band_index": i, "source": float(by_band[0, i]),
                               "covariance_chart": float(by_band[1, i]), "algorithm": float(by_band[2, i])}
                              for i in range(sums.shape[1])],
    }


def run(args):
    elapsed = perf_counter()
    plan = read(PLAN)
    if args.center not in plan["controls"]["centers"] or plan["new_observation_draws"]:
        raise ValueError("Center or declared scope was not pre-registered")
    if args.new_canary is not None and read(args.new_canary)["forward_missing_only_protocol_sha256"] != digest(PLAN):
        raise ValueError("New canary is from an unrelated protocol")
    picks, parents = select_cells(args.center, args.new_canary)
    if not picks:
        raise ValueError("At least one frozen recorded coordinate is required")
    legacy = runpy.run_path(str(LEGACY))
    reports = legacy["read"](legacy["FROZEN"])
    roots = (args.first, args.second)
    manifests = tuple(legacy["inputs"](reports, root)[0] for root in roots)
    old, _, _ = legacy["history"](int(args.center[-3:]))
    cfg = read(legacy["LEGACY_PROTOCOL"])
    cov_a, cov_b, cov_delta, weights = legacy["assemble"](
        args.first, manifests[0], args.second, manifests[1], np.asarray(old["center"]["theta"]), cfg)
    first, second = (DenseGaussian.factor(cov) for cov in (cov_a, cov_b))
    independent_factor, _ = blocked_factor(cov_b, second.scale, block_size=160)
    third = DenseGaussian(independent_factor, second.scale)
    equivariance = third.whiten(third.whiten(cov_delta).T).T
    whitened_covariance_difference = float(np.linalg.norm(equivariance))
    canonical_independent_factor_difference = legacy["relative"](second.lower, third.lower)
    del cov_a, cov_b, cov_delta, equivariance
    values, samples = sums_at_cells(roots, manifests, (first, second, third), weights, picks)
    return {
        "schema": "tdcii-v193-step065a-selected-cells-common-cholesky-diagnostic-v1",
        "protocol_sha256": digest(PLAN), "implementation_sha256": digest(Path(__file__)),
        "centers": [{"id": args.center, "source_count": int(samples.sum()), "band_counts": samples.tolist(),
                     "selection_from_receipts_sha256": parents,
                     "white_covariance_difference_relative_point_frobenius": whitened_covariance_difference,
                     "canonical_to_independent_factor_relative_l2": canonical_independent_factor_difference,
                     "coordinates": [{"packed_coordinate": cell, "original_selection": labels,
                                      **contrasts(values[:, :, i])}
                                     for i, (cell, labels) in enumerate(picks.items())]}],
        "source_bank_manifest_sha256": [digest(root / "source-bank.json") for root in roots],
        "factors": ACTIONS, "phase_rays": PHASES,
        "registered_relative_total_gate": plan["gates"]["total_relative"],
        "applies_original_acceptance_to_selected_diagnostics_only": True,
        "cannot_certify_forward_endpoint_error_or_all_coordinates": True,
        "runtime_s": perf_counter() - elapsed,
        **{k: plan[k] for k in ("original_sha256_gate_passed", "formal_52_started", "new_observation_draws",
                                "held_out_physical_confirmation_opened", "sealed_streams", "legacy_sampling")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("first", "second", "out"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    parser.add_argument("--center", required=True)
    parser.add_argument("--new-canary", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("Output receipt already exists")
    result = run(args)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
