"""M2. Frozen-head regression on opened A charts, with direct density integration."""
import csv
import hashlib
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import roots_legendre

from sgwb_diffusion.likelihoods.tdcii_grouped_normalized import GroupedNormalization as Model

OLD = Path("docs/research-plan/route-ab/v1.9.6.1-audit/reanalysis")
sys.path.insert(0, str(OLD))
import moments as m1

CFG = Path("configs/research/route-b/v1961-first-parallel")
BANK = Path(os.environ["BANK_ROOT"])
X, W = [12 * r for r in roots_legendre(512)]
STEP = 2.**-12


def maximum(x):
    return float(np.max(np.abs(x)))


def relative(x, ref):
    if np.linalg.norm(ref) == 0:
        raise ValueError("Undefined relative diagnostic")
    return float(np.linalg.norm(x-ref)/np.linalg.norm(ref))


def axis_quadrature(model):
    d = model.deltas[..., None]
    var = 1.-d*d
    p = .5*(np.exp(-.5*(X-d)**2/var)+np.exp(-.5*(X+d)**2/var))/np.sqrt(2*np.pi*var)
    raw = np.einsum("gnk,jk->jgn", p, np.array([W*X**i for i in (0, 1, 2, 4, 6)]))
    mass = raw[0]
    mu, v, m4, m6 = raw[1:]/mass
    b = 3*v*v-m4
    k = m6-15*v*m4+30*v**3
    norm = 1 + model.strength*(model.weights @ np.prod(mass, axis=1)-1)
    return dict(norm=abs(norm-1.), mean=maximum(mu), covariance=maximum(v-1),
                integrated_K4_rel=relative(b, 2*d[..., 0]**4),
                integrated_K6_abs=maximum(k-16*d[..., 0]**6))


def toy():
    # Full 2D integral, distinct non-orthogonal groups with one axis per group.
    dirs = np.array([[[.8, .6]], [[0., 1.]]])
    w = np.array([.37, .63])
    y = np.stack(np.meshgrid(X, X), axis=-1).reshape(-1, 2)
    base = np.outer(W, W).ravel()*np.exp(-.5*np.sum(y*y, axis=1))/(2*np.pi)
    u = np.array([[1., 0.], [0., 1.], [.6, -.8], [.8, .6], [2**-.5, 2**-.5]])
    proj = y @ u.T
    results = []
    for strength, pair in itertools.product([.5, .75, 1.], [(.97, .55), (0., 0.)]):
        mod = Model(dirs, np.array(pair)[:, None], w, strength)
        density = base*np.exp(mod.evaluate(y).log_ratio)
        prob = density/density.sum()
        mean = prob@y
        cov = (y.T*prob) @ y
        r2, r4, r6 = [prob @ (proj**n) for n in (2, 4, 6)]
        k4, k6 = mod.projected_cumulants(u)
        q4 = r4-3*r2**2
        results.append(dict(strength=strength, delta=pair, norm=abs(density.sum()-1),
                            mean=maximum(mean), covariance=maximum(cov-np.eye(2)),
                            K4_rel=relative(q4, k4) if k4.any() else None,
                            K4_abs=maximum(q4-k4), K6_abs=maximum(r6-15*r2*r4+30*r2**3-k6)))
    return results


def finite(f):
    return (-f(2*STEP)+8*f(STEP)-8*f(-STEP)+f(-2*STEP))/(12*STEP)


def chart(center, cfg, record, y):
    data = m1.operator(BANK, cfg, center, record)
    loc = BANK / "charts" / center / "A/chart"
    scale, axes, probes = (np.load(loc/(k+".npy")) for k in ("scale", "axes", "probes"))
    inv = BANK / "whitening" / center / "A/combined/inverse"
    hi, lo = [np.load(inv / f"inverse-{part}.npy", mmap_mode="r") for part in ("hi", "lo")]
    assert np.all(np.diag(hi)>0) and np.all(scale>0)
    z = (y/scale)@hi.T+(y/scale)@lo.T
    log_j = (np.log(hi.diagonal()+lo.diagonal())-np.log(scale)).sum()
    log_d = log_j-.5*(np.sum(z**2, axis=1)+z.shape[1]*np.log(2*np.pi))
    assert maximum(z@axes.T-y@data["A"][:256].T) <= 1e-8
    # Deterministic perturbation orthogonal to both groups, including any overlap.
    v = np.cos(np.arange(4740)*.127)
    Q = np.linalg.qr(axes.T, mode="reduced")[0]
    v -= Q @ (Q.T @ v)
    v /= np.linalg.norm(v)
    assert maximum(axes@v) < 1e-10
    dis = np.sin(.113*np.arange(4740))
    dis /= np.linalg.norm(dis)
    zz = np.vstack([z, dis, 32*axes[0], -32*axes[0], np.zeros_like(dis)])
    return data, axes.reshape(2, 128, -1), np.vstack([axes, probes]), log_d, zz, v, dis


def run_case(data, axes, probes, zz, v, dis, mass, pi, lam):
    pi = np.array([pi, 1.-pi])
    delta0 = (mass.reshape(2, 128)/pi[:, None])**.25
    assert np.max(delta0) <= np.nextafter(.97, 1.)
    delta = np.minimum(.97, delta0)*(.5/lam)**.25
    model = Model(axes, delta, pi, lam)
    b4, k6 = model.projected_cumulants(probes)
    calculated = -model.fourth_atoms()[1]
    dm = calculated-mass
    G = data["G"]
    tensor_error = np.sqrt(abs(dm@G@dm)/(mass@G@mass))
    assert np.isfinite(tensor_error)
    dd = np.cos(.29*np.arange(256)).reshape(2, 128)/16
    val = model.evaluate(zz, d_deltas=dd[None])
    score = val.white_score_correction @ dis
    # Perturb only the white point or the frozen displacement, never fit parameters.
    fz = finite(lambda h: model.evaluate(zz+h*dis).log_ratio)
    fd = finite(lambda h: Model(axes, delta+h*dd, pi, lam).evaluate(zz).log_ratio)
    tests = axis_quadrature(model)
    tests.update(orthogonality=maximum(axes@axes.transpose(0, 2, 1)-np.eye(128)),
                 mass_rel=relative(calculated, mass), K4_tensor_rel=float(tensor_error),
                 trace_rel=abs(model.fourth_trace()/mass.sum()-1.),
                 score_abs=maximum(score-fz), tangent_abs=maximum(fd-val.parameter_log_ratio_gradient[:, 0]),
                 complement=maximum(model.evaluate(zz+v).log_ratio-val.log_ratio),
                 even=abs(val.log_ratio[3]-val.log_ratio[4]),
                 zero=max(maximum(mod.evaluate(zz, alpha=alpha).log_ratio) for mod, alpha in
                          [(model, 0.), (Model(axes, delta, pi, 0.), 1.), (Model(axes, 0*delta, pi, lam), 1.)]))
    return tests, -b4, k6, val.log_ratio


def table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(out):
    if not __debug__:
        raise RuntimeError("Run without -O")
    start, cpu = time.monotonic(), time.process_time()
    p = m1.read(CFG/"moments/protocol.json", "e6cf95a2dc62f98ad21b11235e3fa7f9dee95e34dd3d9afe5ae32bfc35e364d1")
    for k, digest in {**p["pins"], **json.loads((CFG/"protocol.json").read_bytes())["inputs_sha256"]}.items():
        m1.check(Path(k), digest)
    assert (out/"replay.json").exists()
    with (OLD/"moments.csv").open() as f:
        raw = list(csv.DictReader(f))
    with np.load(m1.ROOT/"v193-step0604/density-conservation.npz") as f:
        y = f["new_gp_paired_observations"]
    cfg = json.loads((m1.D/"protocol.json").read_bytes())
    records = json.loads((m1.D/"reachability.json").read_bytes())["controls"]
    results, stats, arrays, pairs = [], [], {}, []
    for center in p["gates"]["centers"]:
        data, axes, probes, log_d, zz, v, dis = chart(center, cfg, records[center], y)
        rows = [r for r in raw if r["center"] == center and r["candidate"] == "QP"]
        p4, p6 = [np.array([float(r[key]) for r in rows]) for key in ("physical_minus_k4", "physical_k6")]
        assert len(rows) == 280 and maximum(p4[:256]/data["b"]-1) <= 1e-10
        arrays[center+"_projection"] = zz@axes.reshape(256, -1).T
        arrays[center+"_u"] = data["U"]
        arrays[center+"_logD"] = log_d
        for name, (mass, pi) in sorted(data["models"].items()):
            pref = center+"_"+name
            arrays[pref+"_mass_pi0"] = np.r_[mass, pi]
            for lam in p["gates"]["strengths"]:
                tests, b4, k6, lr = run_case(data, axes, probes, zz, v, dis, mass, pi, lam)
                if lam == .5:
                    base4, base6 = b4, k6
                tests.update(K4_projected_rel=relative(b4, base4),
                             K6_scaling_rel=relative(k6, base6*np.sqrt(.5/lam)))
                key = dict(center=center, model=name, strength=lam)
                results.append(dict(**key, **tests))
                group = pref+"_"+str(lam)
                arrays[group+"_moments"] = np.array([b4, k6])
                arrays[group+"_logr"] = lr
                for tag, sl in (("axes", slice(256)), ("probes", slice(256, None))):
                    entry = dict(**key, domain=tag, H_B=mass.sum(),
                                 delta_full_R4=mass@data["G"]@mass-2*mass@data["b"])
                    for k, x, ref in [(4, b4[sl], p4[sl]), (6, k6[sl], p6[sl])]:
                        entry[f"max_abs_{k}"] = maximum(x-ref)
                        entry[f"denom_{k}"] = ref@ref
                        entry[f"R{k}"] = relative(x, ref)**2 if np.any(ref) else None
                    stats.append(entry)
        print(center, "complete", flush=True)
    for a, b in itertools.combinations(p["gates"]["centers"], 2):
        for name in sorted(m1.MODELS):
            for lam in p["gates"]["strengths"]:
                for i, obs in enumerate("GP"):
                    dr = (arrays[f"{b}_{name}_{lam}_logr"]-arrays[f"{a}_{name}_{lam}_logr"])[i]
                    dD = (arrays[b+"_logD"]-arrays[a+"_logD"])[i]
                    pairs.append(dict(left=a, right=b, model=name, strength=lam, observation=obs,
                                      delta_D=dD, delta_log_ratio=dr, delta_corrected=dD+dr))
    table(out/"regression.csv", results)
    table(out/"metrics.csv", stats)
    table(out/"same-y.csv", pairs)
    np.savez_compressed(out/"projections.npz", **arrays)
    tests = toy()
    report = dict(cases=len(results), pairs=len(pairs), toy=tests,
                  maxima={k: max(r[k] for r in results) for k in results[0] if k not in key},
                  wall_s=time.monotonic()-start, cpu_s=time.process_time()-cpu)
    (out/"regression.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(report["maxima"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
