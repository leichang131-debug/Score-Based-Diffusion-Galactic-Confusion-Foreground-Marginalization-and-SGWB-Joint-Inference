"""Retain all physical fourth-moment contractions for the leave-one-out audit.

Run in the replay directory. The old fit is unchanged. The training fold
excludes the row where center == held_out in every fit.
"""
import csv
from pathlib import Path
import runpy

import numpy as np


def main():
    here = Path(__file__).resolve().parent
    run = runpy.run_path(str(here / "fit_contracted.py"))
    amplitudes = run["proj"]
    assert amplitudes.shape == (12, 12, 8)
    assert np.isfinite(amplitudes).all() and (amplitudes > 0).all()
    with (here / "fold_projections.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["held_out", "center", *[f"b{j+1}" for j in range(8)]])
        for held_out in range(12):
            for center in range(12):
                writer.writerow([held_out, center, *amplitudes[center, held_out]])


if __name__ == "__main__":
    main()
