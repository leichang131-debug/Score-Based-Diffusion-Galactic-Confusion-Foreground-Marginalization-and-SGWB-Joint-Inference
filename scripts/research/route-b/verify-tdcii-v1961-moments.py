"""Portable audit of M1/M2 receipts. No runtime bank, project imports or RNG."""
import csv
import hashlib
import json
import sys
import time
from decimal import Decimal as D, getcontext
from itertools import combinations, product
from pathlib import Path

import numpy as np

getcontext().prec = 68
CFG = Path("configs/research/route-b/v1961-first-parallel")
QP = Path("results/research/route-b/v196-first-parallel/capacity")
OLD = Path("docs/research-plan/route-ab/v1.9.6.1-audit/reanalysis")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def close(x, ref, tol=1e-10, floor=1e-13):
    assert np.all(np.isfinite(x)) and np.all(np.isfinite(ref))
    np.testing.assert_allclose(x, ref, rtol=tol, atol=floor)


def joint(root, gates):
    by_strength = read(root/"joint.json")["counts"]
    lines = rows(root/"joint.csv")
    assert len(lines) == 3072
    assert len(set((r["center"], r["axis"], r["strength"]) for r in lines)) == len(lines)
    assignments = {(r["center"], int(r["axis"]), float(r["strength"])): r for r in lines}
    peak = 0.
    count = {str(k): dict.fromkeys(by_strength[str(k)], 0) for k in gates["strengths"]}
    cap = D("0.97")**2
    for c in gates["centers"]:
        with np.load(QP/(c+"-labels.npz"), allow_pickle=False) as f:
            G, R, b, a, w, d, r = [f[k] for k in ("gram", "gram_radius", "label", "arithmetic_radius",
                                                    "whitening_radius", "trace", "trace_radius")]
        for i in range(len(b)):
            lower = D(b[i])-D(a[i])-D(w[i])
            high = D(b[i])+D(a[i])+D(w[i])
            size = D(d[i])+D(r[i])
            phys = D(10)*((D(2)*high/3)**3).sqrt()
            limits = [cap*(D(g)+D(e)).sqrt() for g, e in zip(G[i], R[i])]
            used = [max(D(0), D(g)-D(e)).sqrt() for g, e in zip(G[i], R[i])]
            rem = [max(D(0), size.sqrt()*D("1.00000001")-sum(used[j:j+128])) for j in (0, 128)]
            for lam in gates["strengths"]:
                row = assignments[c, i, lam]
                tally = count[str(lam)]
                for tag, limit in (("fourth", 2*D(lam)*cap**2), ("joint", (10*D(lam)*cap/4)**2/D("1.5")**3)):
                    assert int(row[tag]) == (lower/size > limit)
                    tally[tag] += int(row[tag])
                for domain in ("fixed", "nested"):
                    t = D(row[domain+"_milli"])/1000
                    assert D(0)<t<D("1.5")
                    costs = [min(x, 2*t/3)**2*(t-min(x, 2*t/3)) for x in limits]
                    extremum = max(sum(costs[j*128:(j+1)*128]) +
                                   (cap*t**2*rem[j]/4 if domain=="nested" else 0) for j in range(2))
                    for e in (0, 1, 5, 10):
                        name = f"{domain}_{e}"
                        gap = 8*t*lower*(100-e)/100 - 16*D(lam)*extremum - phys*(100+e)/100
                        # The rounded display is not used to choose a sign.
                        assert abs(gap)>D("1e-34") and (gap>0) == int(row[name])
                        err = abs(float(row[name+"_display"])-float(gap))
                        peak = max(peak, err)
                        tally[name] += int(row[name])
    assert peak < 1e-13 and count == by_strength
    return peak


def check_regression(root, g):
    report = read(root/"regression.json")
    records = rows(root/"regression.csv")
    assert report["cases"] == len(records) == 84 and report["pairs"] == 216
    assert len(report["toy"]) == 6
    for toy in report["toy"]:
        assert 0 <= toy["norm"] <= g["max_normalization"]
        assert max(toy["mean"], toy["covariance"]) <= g["max_orthogonality_mean_covariance"]
        assert (toy["K4_rel"] if any(toy["delta"]) else toy["K4_abs"]) <= g["max_relative_K4"]
    for k, v in report["maxima"].items():
        bound = g["max_relative_K4"]
        if k == "norm":
            bound = g["max_normalization"]
        elif k == "zero":
            bound = g["max_zero_logratio_nat"]
        elif k in ("score_abs", "tangent_abs"):
            bound = g["max_synthetic_gradient_absolute"]
        assert v == max(float(row[k]) for row in records)
        assert all(0 <= float(row[k]) <= bound for row in records), (k, v)
    return {(r["center"], r["model"], float(r["strength"])) for r in records}


def mixture(x, masses, lam):
    # Component probability ratio by direct N(+/-delta,1-delta^2) logpdf,
    # independent of the implementation's logcosh and VP code.
    p = np.array([masses[-1], 1.-masses[-1]])
    d = (masses[:-1].reshape(2, 128)/(2*lam*p[:, None]))**.25
    assert np.max(d) <= .97+1e-15
    v = 1-d*d
    x = x.reshape(-1, 2, 128)
    z = np.logaddexp(-(x-d)**2/(2*v), -(x+d)**2/(2*v))-.5*np.log(4*v)+.5*x*x
    alt = np.logaddexp.reduce(z.sum(axis=2)+np.log(lam*p), axis=1)
    return alt if lam==1 else np.logaddexp(np.log(1.-lam), alt)


def strengths(root, gates):
    reg = check_regression(root, gates)
    z = np.load(root/"projections.npz", allow_pickle=False)
    old = rows(OLD/"moments.csv")
    candidates = sorted(set(r["candidate"] for r in old))
    grid = list(product(gates["centers"], candidates, gates["strengths"]))
    assert len(grid)==84 and reg == set(grid)
    table = rows(root/"metrics.csv")
    metrics = {(r["center"], r["model"], float(r["strength"]), r["domain"]): r for r in table}
    assert len(metrics) == len(table) == 168
    peak = 0.
    for c, name, lam in grid:
        ref = [r for r in old if r["candidate"]==name and r["center"]==c]
        p4, p6, q4, q6 = [np.array([float(r[k]) for r in ref]) for k in
                           ("physical_minus_k4", "physical_k6", "candidate_minus_k4", "candidate_k6")]
        key = f"{c}_{name}_{lam}"
        masses = z[c+"_"+name+"_mass_pi0"]
        actual = z[key+"_moments"]
        scaled6 = q6*np.sqrt(.5/lam)
        close(actual, [q4, scaled6], floor=1e-29)
        u = z[c+"_u"]
        label = np.load(QP/(c+"-labels.npz"), allow_pickle=False)
        close(u[:256]**4, label["gram"])
        close(u**4 @ masses[:-1], q4, floor=1e-29)
        expected = mixture(z[c+"_projection"], masses, lam)
        peak = max(peak, float(np.max(abs(z[key+"_logr"]-expected))))
        for tag, sl in (("axes", slice(256)), ("probes", slice(256, None))):
            row = metrics[c, name, lam, tag]
            close(float(row["H_B"]), masses[:-1].sum())
            close(float(row["delta_full_R4"]), masses[:-1] @ (label["gram"]@masses[:-1]-2*label["label"]))
            for order, target, est in [(4, p4[sl], q4[sl]), (6, p6[sl], scaled6[sl])]:
                close(float(row[f"denom_{order}"]), sum(target**2), floor=0)
                close(float(row[f"R{order}"]), sum((target-est)**2)/sum(target**2))
                close(float(row[f"max_abs_{order}"]), max(abs(target-est)), floor=1e-29)
    assert peak <= 1e-7
    pairs = rows(root/"same-y.csv")
    idx = {(r["left"], r["right"], r["model"], float(r["strength"]), r["observation"]): r for r in pairs}
    assert len(idx)==len(pairs)==216
    for (a, b), name, lam, obs in product(combinations(gates["centers"], 2),
                                          set(candidates)-{"QP"}, gates["strengths"], "GP"):
        r = idx[a, b, name, lam, obs]
        i = "GP".index(obs)
        d = z[b+"_logD"][i]-z[a+"_logD"][i]
        diff = z[f"{b}_{name}_{lam}_logr"][i]-z[f"{a}_{name}_{lam}_logr"][i]
        close([float(r[k]) for k in ("delta_D", "delta_log_ratio", "delta_corrected")], [d, diff, d+diff])
    return peak


def run(root):
    if not __debug__:
        raise RuntimeError("Assertions required")
    start, cpu = time.monotonic(), time.process_time()
    cfg = CFG/"moments/protocol.json"
    assert sha(cfg) == "e6cf95a2dc62f98ad21b11235e3fa7f9dee95e34dd3d9afe5ae32bfc35e364d1"
    p = read(cfg)
    for name, h in p["pins"].items():
        assert sha(Path(name)) == h
    reruns = read(root/"replay.json")
    assert set(reruns) == {"moments", "bounds", "strength", "frontier", "verify", "verify-exact"}
    hashes = {k: v for task in reruns.values() for k, v in task["identical"].items()}
    assert len(hashes)==8
    for key, h in hashes.items():
        assert sha((QP if key.startswith("verification") else OLD)/key) == h
    reports = read(root/"split-replay.json")["controls"]
    assert [r["center"] for r in reports] == p["gates"]["centers"]
    chart = read(root/"chart.json")
    assert set(chart) == set(p["gates"]["centers"])
    for record in reports:
        c = record["center"]
        assert record["label_count"] == 256 and record["projection_receipt_equal"]
        fp = QP/(c+"-labels.npz")
        assert sha(fp) == record["npz_pin"]
        with np.load(fp, allow_pickle=False) as f:
            assert set(f.files)==set(record["identical_arrays"]) and f["passed"].all()
            radii = []
            for stem in ("", "independent_"):
                ar, wr = f[stem+"arithmetic_radius"], f[stem+"whitening_radius"]
                den = f[stem+"label"] - ar - wr
                assert np.all(den>0) and np.all(ar>=0) and np.all(wr>=0)
                assert max(ar/den)<=4e-11 and max(wr/den)<=2e-11 and max((ar+wr)/den)<=1e-10
                radii.append(ar+wr)
            assert np.all(abs(f["label"]-f["independent_label"])<=sum(radii))
        for key, bound in (("white_relative", 1e-10), ("projection_abs", 1e-8), ("logpdf_abs_nat", .01)):
            assert len(chart[c][key])==2 and all(0<=x<=bound for x in chart[c][key])
    decisions = [status for c in read(root/"joint.json")["controls"].values() for status in c["trace_bands"]]
    assert (decisions.count("infeasible"), decisions.count("better"), decisions.count("no_improvement")) == (3,5,12)
    dual_err = joint(root, p["gates"])
    log_err = strengths(root, p["gates"])
    return dict(scope="M1/M2 opened-chart regression only", passed=True, qp_verified=20,
                split_labels_reproduced=1024, fixed_chart_density_checks=8,
                infeasible=3, no_improvement=12, strict_improvement=5,
                decimal_checks=24576, max_dual_display_error=dual_err,
                max_direct_mixture_error_nat=log_err, model_strength_cases=84, pairs=216,
                strength_selected=None, new_064_signed=False, release_to_d3=False,
                restrictions=p["held"], verification_wall_s=time.monotonic()-start,
                verification_cpu_s=time.process_time()-cpu)


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2, allow_nan=False))
