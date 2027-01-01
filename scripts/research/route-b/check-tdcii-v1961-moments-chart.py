"""Optional open-bank cross-check of the two fixed y values in the XYZ2 chart."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular


def pinned(path, expected):
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == expected, path
    if path.suffix == ".json":
        return json.loads(path.read_bytes())
    return np.load(path, allow_pickle=False)


def audit(out):
    if not __debug__:
        raise RuntimeError("Assertions required")
    cfg = Path("configs/research/route-b/v1961-first-parallel/moments/protocol.json")
    p = pinned(cfg, "e6cf95a2dc62f98ad21b11235e3fa7f9dee95e34dd3d9afe5ae32bfc35e364d1")
    def archive(rel):
        full = "results/research/route-b/"+rel
        return pinned(Path(full), p["pins"][full])
    with archive("v193-step0604/density-conservation.npz") as a:
        y = a["new_gp_paired_observations"]
    cases = archive("v196-first-parallel/capacity/reachability.json")["controls"]
    pack = np.load(out/"projections.npz", allow_pickle=False)
    bank = Path(os.environ["BANK_ROOT"])
    result = {}
    for name in p["gates"]["centers"]:
        anchor = cases[name]["label_receipt"]["projection_report"]
        loc = bank/"charts"/name/"A"
        folder = bank/"whitening"/name/"A/combined/inverse"
        chart = pinned(loc/"chart/chart.json", anchor["chart_sha256"])
        original = pinned(folder/"receipt.json", anchor["inverse_sha256"])
        scale, axes = [pinned(loc/"chart"/(k+".npy"), chart["array_sha256"][k])
                       for k in ("scale", "axes")]
        high, low = [pinned(loc/"factor/combined"/k, original["input_arrays_sha256"][k])
                     for k in ("factor-hi.npy", "factor-lo.npy")]
        rhs = (y/scale).T
        sol = solve_triangular(high, rhs, lower=True)
        sol -= solve_triangular(high, low @ sol, lower=True)
        inverse = sum(pinned(folder/k, original["outputs"][k]) @ rhs
                      for k in ("inverse-hi.npy", "inverse-lo.npy"))
        log_j = -np.sum(np.log(high.diagonal()+low.diagonal()) + np.log(scale))
        density = log_j - .5*(np.sum(sol*sol, axis=0)+len(sol)*np.log(2*np.pi))
        white = np.linalg.norm(sol-inverse, axis=0)/np.linalg.norm(sol, axis=0)
        projection = abs(sol.T@axes.T-pack[name+"_projection"][:2]).max(axis=1)
        gap = abs(density-pack[name+"_logD"])
        assert white.max() <= 1e-10 and projection.max() <= 1e-8 and gap.max() <= .01
        result[name] = dict(white_relative=white.tolist(), projection_abs=projection.tolist(),
                            logpdf_abs_nat=gap.tolist())
    return result


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
