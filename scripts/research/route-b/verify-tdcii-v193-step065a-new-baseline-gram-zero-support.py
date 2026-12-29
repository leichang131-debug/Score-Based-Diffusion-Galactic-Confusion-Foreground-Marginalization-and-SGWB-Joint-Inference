"""Check exact structural zeros within the seven enrolled covariance planes."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import numpy as np


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def run(bank, recomputed, receipt_path):
    start = perf_counter()
    receipt = load(receipt_path)
    manifest_path = bank / "source-bank.json"
    if receipt["bank_manifest_sha256"] != digest(manifest_path) or receipt["seven_bands_passed"] != 7:
        raise ValueError("Enrolled bank or independent Gram result differs")
    manifest = load(manifest_path)
    records = []
    for band in receipt["bands"]:
        structural = np.zeros((receipt["dimension"], receipt["dimension"]), dtype=bool)
        k = band["band"]
        for row in (r for r in manifest["coefficient_files"] if r["band_index"] == k):
            path = bank / row["file"]
            if digest(path) != row["sha256"]:
                raise ValueError(f"Coefficient bytes changed at {path.name}")
            with np.load(path, allow_pickle=False) as source:
                c, s, cols = [source[item] for item in ("cosine", "sine", "columns")]
            # Separate cosine and sine overlap. An exact Gram zero follows
            # whenever there is no simultaneous nonzero source quadrature.
            mask = (c != 0).T @ (c != 0)
            mask |= (s != 0).T @ (s != 0)
            structural[np.ix_(cols, cols)] |= mask
        files = {
            "stored": (bank / f"foreground-{k:02}.npy", band["stored_plane_sha256"]),
            "fine": (bank / "fine" / f"band-{k:02}.npy", band["fine_bundle_sha256"]),
            "independent": (recomputed / f"band-{k:02}.npy", band["independent_plane_sha256"]),
        }
        structural ^= True
        zero_failures = {}
        for label, (path, expected) in files.items():
            if digest(path) != expected:
                raise ValueError(f"Covariance bytes changed for {label} at {path.name}")
            mat = np.load(path, allow_pickle=False, mmap_mode="r")
            if label == "fine":
                zero_failures[label] = int(np.count_nonzero(mat[0][structural]) + np.count_nonzero(mat[1][structural]))
            else:
                zero_failures[label] = int(np.count_nonzero(mat[structural]))
        records.append({"band": k, "exact_no_source_overlap_entries": int(structural.sum()),
                        "nonzero_structural_midpoint_failures": zero_failures,
                        "full_plane_entries": band["entry_denominator"]})
    return {"schema":"tdcii-v193-step065a-new-baseline-gram-structural-support-v1",
            "gram_receipt_sha256": digest(receipt_path), "implementation_sha256": digest(Path(__file__)),
            "passed": all(all(r == 0 for r in row["nonzero_structural_midpoint_failures"].values()) for row in records),
            "bands": records, "wall_seconds": perf_counter() - start}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("bank", "recomputed", "receipt", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    args = p.parse_args()
    report = run(args.bank, args.recomputed, args.receipt)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
