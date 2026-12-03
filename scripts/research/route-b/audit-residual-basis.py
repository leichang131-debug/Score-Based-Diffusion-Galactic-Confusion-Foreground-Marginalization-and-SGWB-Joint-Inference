"""Measure the rank and fixed-basis approximation on the frozen P4 Gaussian probe."""
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
PROBE = Path("results/research/route-b/p4-tdcii-analytic-controls/probe-and-grid-fixtures.npz")
MATCHED = "_matched_probe_covariance"
CORRELATED = "_correlated_probe_covariance"


def main():
    path = ROOT / PROBE
    with np.load(path, allow_pickle=False) as fixture:
        labels = sorted(key.removesuffix(MATCHED) for key in fixture if key.endswith(MATCHED))
        matched = fixture[labels[0] + MATCHED]
        correlated = fixture[labels[0] + CORRELATED]
        identical = all(
            np.array_equal(fixture[label + MATCHED], matched)
            and np.array_equal(fixture[label + CORRELATED], correlated)
            for label in labels
        )
    if not identical:
        raise ValueError("The registered evidence expects one common covariance pair")

    size = len(matched)
    eye = np.eye(size)
    whiten = np.linalg.solve(np.linalg.cholesky(matched), eye)
    target = whiten @ correlated @ whiten.T
    precision_difference = np.linalg.solve(target, eye) - eye
    precision_difference = (precision_difference + precision_difference.T) / 2
    eigenvalues = np.linalg.eigvalsh(precision_difference)
    squared = np.sort(eigenvalues**2)[::-1]
    total = squared.sum()
    modes = np.cos(np.pi * (np.arange(size)[:, None] + 0.5) * np.arange(8) / size)
    modes /= np.linalg.norm(modes, axis=0)
    coefficients = np.diag(modes.T @ precision_difference @ modes)
    report = {
        "fixture": str(PROBE),
        "fixture_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "labels": labels,
        "distinct_covariance_pairs": 1,
        "real_coordinates": size,
        "metric": "fraction of squared Frobenius norm of the full clean precision difference in matched-whitened coordinates",
        "local_fit_removed": False,
        "covariance_rank_is_not_the_metric": True,
        "optimal_fraction_by_rank": {
            str(rank): round(float(squared[:rank].sum() / total), 10) for rank in (4, 8, 16)
        },
        "fixed_cosine_diagonal_rank_8_fraction": round(float(coefficients @ coefficients / total), 10),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
