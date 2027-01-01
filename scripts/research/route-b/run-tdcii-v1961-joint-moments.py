"""M1. Interval checks on the opened charts and supporting lines at three strengths."""
import csv
import json
import sys
import time
from fractions import Fraction as F
from pathlib import Path

import numpy as np

CFG = Path("configs/research/route-b/v1961-first-parallel")
OLD = Path("docs/research-plan/route-ab/v1.9.6.1-audit/reanalysis")
sys.path.insert(0, str(OLD))
import bounds as dual


def label_check(arr, info, budget):
    radii = []
    audit = {}
    for prefix in ("", "independent_"):
        label, ar, wr = (arr[prefix + k] for k in ("label", "arithmetic_radius", "whitening_radius"))
        assert np.min(ar) >= 0 and np.min(wr) >= 0 and label.shape == (256,)
        lower = label - ar - wr
        assert np.min(lower) > 0
        radii.append(ar+wr)
        audit[prefix+"arithmetic"] = float(np.max(ar/lower))
        audit[prefix+"whitening"] = float(np.max(wr/lower))
        audit[prefix+"total"] = float(np.max((ar+wr)/lower))
        for tag, key in [("arithmetic", "contraction"), ("whitening", "white"), ("total", "total")]:
            assert audit[prefix+tag] <= budget["relative_"+key]
    assert np.all(abs(arr["label"]-arr["independent_label"]) <= sum(radii))
    assert info["independent_projection_count"] == 4096
    assert info["orthogonality_error_upper"] <= budget["relative_total"]
    assert len(info["known_cross_checks"]) == 2
    assert all(x["absolute_difference"] <= x["combined_radius"] for x in info["known_cross_checks"])
    audit.update(phase_intersections=256, prior_contractions=2, four_ray_projections=4096)
    return audit


def dual_rows(c, arr, strength_grid, references):
    # The physical label is -K4. Divide both targets by 2 lambda to use
    # the original homogeneous dual inequality, then undo that scaling.
    G, R = arr["gram"], arr["gram_radius"]
    D2 = dual.D2
    d, dr, b, ar, wr = (dual.vec(arr[k]) for k in
                       ("trace", "trace_radius", "label", "arithmetic_radius", "whitening_radius"))
    for i in range(len(b)):
        b_lo = b[i] - ar[i] - wr[i]
        unit_lo = b_lo/(d[i]+dr[i])
        sixth_hi = 10*dual.hi(((b[i]+ar[i]+wr[i])*F(2, 3))**3)
        caps, used = [], []
        for g, r in zip(dual.vec(G[i]), dual.vec(R[i]), strict=True):
            caps.append(D2*dual.hi(g+r))
            used.append(dual.lo(max(0, g-r)))
        length_bound = dual.hi(d[i]+dr[i])*(1+dual.EXTRA)
        unused = [max(F(), length_bound-sum(used[j:j+128])) for j in (0, 128)]
        for strength in strength_grid:
            lam = F(strength)
            scale = 2*lam
            line = dict(center=c, axis=i, strength=strength,
                        fourth=int(unit_lo > scale*D2**2),
                        joint=int(unit_lo > (10*lam*D2/4)**2 / F(3, 2)**3))
            for name, rem in (("fixed", [F(), F()]), ("nested", unused)):
                t, gaps = dual.exclude(caps, rem, b_lo/scale, sixth_hi/scale)
                line[name+"_milli"] = int(t*1000)
                for e, gap in zip(dual.EPS, gaps, strict=True):
                    line[f"{name}_{e}"] = int(gap > 0)
                    line[f"{name}_{e}_display"] = float(scale*gap)
                    if strength == .5:
                        old = references[c, i]
                        assert int(old[name+"_sigma_milli"]) == t*1000
                        assert int(old[f"{name}_exclude_{e}pct"]) == int(gap > 0)
            yield line


def main(out):
    if not __debug__:
        raise RuntimeError("Assertions required")
    start, cpu = time.monotonic(), time.process_time()
    cfg = CFG / "moments/protocol.json"
    assert dual.digest(cfg) == "e6cf95a2dc62f98ad21b11235e3fa7f9dee95e34dd3d9afe5ae32bfc35e364d1"
    p = json.loads(cfg.read_bytes())
    for name, h in p["pins"].items():
        assert dual.digest(Path(name)) == h
    assert (out / "replay.json").exists()
    with (OLD / "bounds.csv").open() as f:
        references = {(r["center"], int(r["axis"])): r for r in csv.DictReader(f)}
    gate = p["gates"]
    records = json.loads((dual.SOURCE/"reachability.json").read_bytes())["controls"]
    result, rows = {}, []
    for c in gate["centers"]:
        record = records[c]
        with np.load(dual.SOURCE / (c+"-labels.npz"), allow_pickle=False) as arr:
            audit = label_check(arr, record["label_receipt"]["projection_report"], p["numeric_budget"])
            data = list(dual_rows(c, arr, gate["strengths"], references))
            assert len(data) == 768
            rows.extend(data)
        bands = record["trace_bands"]
        assert [r["trace_relative_tolerance"] for r in bands] == gate["qp_trace_tolerances"]
        audit["trace_bands"] = []
        for r in bands:
            if r["status"] == "infeasible_by_group_cap":
                status = "infeasible"
            else:
                assert r["status"] == "enclosed" and r["lower"] <= r["upper"]
                assert r["upper"] < 0 or r["lower"] >= 0
                status = "better" if r["upper"] < 0 else "no_improvement"
            audit["trace_bands"].append(status)
        result[c] = audit
    with (out/"joint.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    keys = ["fourth", "joint"]+[f"{n}_{e}" for n in ("fixed", "nested") for e in dual.EPS]
    totals = {str(s): {k: sum(x[k] for x in rows if x["strength"] == s) for k in keys}
              for s in gate["strengths"]}
    report = dict(controls=result, counts=totals, wall_s=time.monotonic()-start, cpu_s=time.process_time()-cpu)
    (out/"joint.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(totals)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
