#!/usr/bin/env python3
"""Summarize source tiers, stratified effects, and additional overlap checks."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

BASE = Path("results/research/route-b")
CONFIG = Path("configs/research/route-b/tdcii-v191-step024.json")


def read(path):
    return json.loads(path.read_text())


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quantiles(values):
    return np.quantile(values, [.05, .5, .95]).tolist()


def comparison_paths():
    return [
        (BASE / "p66-tdcii-lc58-lc4/lc4/lc4-grids.npz", "/theta"),
        (BASE / "p66-tdcii-lc59/G/continuous/checkpoint.npz", "draws"),
        (BASE / "p66-tdcii-lc59/P/continuous/checkpoint.npz", "draws"),
        (BASE / "p66-tdcii-lc59-g-retry/G/continuous/checkpoint.npz", "draws"),
    ]


def additional_overlap(theta, width):
    checks = []
    for path, key in comparison_paths():
        with np.load(path, allow_pickle=False) as z:
            points = np.concatenate([z[k].reshape(-1, 10) for k in z.files
                                     if k == key or k.endswith(key)])
        unique = np.unique(points, axis=0)
        if not len(unique) or not np.isfinite(unique).all():
            raise ValueError(f"Invalid archived parameters: {path}")
        dist = cKDTree(unique / width).query(theta / width, p=np.inf)[0]
        checks.append(dict(path=str(path), sha256=checksum(path), unique_rows=len(unique),
                           min_linf=float(dist.min()), matches=int(np.sum(dist <= 1e-10))))
    if any(row["matches"] for row in checks):
        raise ValueError("New centers overlap archived LC4 or LC5.9 parameters")
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Completed 02.4 run directory")
    args = parser.parse_args()
    cfg = read(CONFIG)
    root = args.directory
    receipt = read(root / "verification.json")
    archive = root / "pilot.npz"
    if checksum(archive) != receipt["data_sha256"]:
        raise ValueError("Pilot archive hash")
    with np.load(archive, allow_pickle=False) as result:
        data = dict(result)
    pilot = slice(cfg["design"]["cutpoint_centers"], None)
    widths = np.ptp(cfg["design"]["bounds"], axis=1)
    metrics = data["power_metrics"][pilot]
    tiers = cfg["strata"]["internal_source_tiers"]
    power = data["tier_power"][pilot]
    raw = data["tier_loss"][pilot]
    effects = data["loss"][pilot]
    fractions = 100 * raw / effects[:, :, None]
    cuts = np.asarray(receipt["coverage"]["cutpoints"])
    grouping = [("overall", np.ones(len(metrics), dtype=bool))]
    for j, name in enumerate(cfg["strata"]["columns"]):
        categories = np.searchsorted(cuts[:, j], metrics[:, j], side=cfg["strata"]["side"])
        grouping.extend((f"{name}:{label}", categories == k)
                        for k, label in enumerate(("low", "mid", "high")))
    rows = []
    for group, idx in grouping:
        if not idx.any():
            continue
        for i, tier in enumerate(tiers):
            fg_share = 100 * power[idx, i] / power[idx].sum(axis=1)
            for column, direction in enumerate(cfg["estimands"]["names"]):
                rows.append(dict(group=group, direction=direction, tier=tier,
                                 source_count=int(data["tier_count"][i]), n_centers=int(idx.sum()),
                                 power_share_pct_mean=float(fg_share.mean()),
                                 power_share_pct_median=float(np.median(fg_share)),
                                 loss_share_pct_mean=float(fractions[idx, column, i].mean()),
                                 loss_share_pct_median=float(np.median(fractions[idx, column, i]))))
    table = root / "source-tiers.csv"
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(
        scope="Descriptive summaries of the locked pilot and supplementary comparison with archived parameters.",
        source_tiers_sha256=checksum(table),
        power_metrics_5_50_95={
            k: quantiles(metrics[:, j]) for j, k in enumerate(cfg["strata"]["columns"])
        },
        phase_conditioning="Fixed TDC II source bank; analytic integration over independent phases.",
        additional_overlap=additional_overlap(data["theta"], widths),
    )
    (root / "source-summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
