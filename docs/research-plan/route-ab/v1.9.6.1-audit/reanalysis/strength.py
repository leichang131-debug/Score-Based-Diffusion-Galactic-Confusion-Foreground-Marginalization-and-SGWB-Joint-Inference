"""Preserve 2 lambda delta^4 per atom in a sensitivity calculation with no fitting."""
import csv
import json
from pathlib import Path

import numpy as np


def evaluate(rows):
    result = {}
    assert len(rows) == 4 * 280 * 7
    for c in sorted(set(r["center"] for r in rows)):
        by_model = result[c] = {}
        for name in sorted(set(r["candidate"] for r in rows)):
            by_model[name] = {}
            for tag, size in [("axes", 256), ("probes", 24)]:
                subset = [r for r in rows if (r["center"], r["candidate"], r["set"]) == (c, name, tag)]
                assert [int(r["zero_based_index"]) for r in subset] == list(range(size))
                P, B = [np.array([float(r[k]) for r in subset]) for k in ["physical_k6", "candidate_k6"]]
                assert (P @ P) > 0
                by_model[name][tag] = {
                    str(lam): float(np.sum((B * np.sqrt(.5 / lam) - P)**2) / (P @ P)) for lam in [.5, .75, 1.]
                }
        assert len(by_model) == 7
    assert len(result) == 4
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    folder = Path(__file__).resolve().parent
    with (folder / "moments.csv").open() as f:
        table = evaluate(list(csv.DictReader(f)))
    (folder / "strength.json").write_text(json.dumps(table, indent=2, allow_nan=False) + "\n")
