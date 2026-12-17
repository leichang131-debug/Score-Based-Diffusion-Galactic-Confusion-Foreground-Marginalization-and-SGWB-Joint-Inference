#!/usr/bin/env python3
"""Read-only, exploratory audit of the frozen 60-dimensional LC5.9 target.

Usage: python tdcii-review-nll.py --repo <repository>
Dependencies: Python 3.10+, numpy and scipy. No model imports or JAX required.
For per-observation LC5.8 log gains use --live <confirmation-run-dir> or
keep runs/research/route-b/tdcii-lc58-confirmation under the checkout.
The principal archive checks and fourth-cumulant envelope can run on GitHub
files alone. Prints JSON to stdout. No sampling, refitting or gate changes.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.fft import dct
from scipy.special import expit

FILES = {
    "57-shrink/screen-predictions.npz": "57bdff4cfae991c806f5f2b5cdeb3c923acc7a1d3fe0d5ee28c15f8f3661132c",
    "57-shrink/physical/observations.npz": "509d16fbdd7b787be55c3cc2f1faba2fc28b58886cac4c2a6aba017ba82412d3",
    "57-repair/fits/physical-moment-hybrid-261267571/ema-20000.npz": "7ad1530fa92e9f89e7c9c343d570a5a05a5e34183facebc574ca0461ffd0fa11",
    "57-repair/fits/physical-moment-hybrid-261267572/ema-20000.npz": "070d171239cae9614c5002a5c4975005597af8f98cd6974290fdd0a36fa6e243",
    "58-prep/pilot.npz": "d7e8850069ba7a7c487151c0b9b7b10d75739dbdc4cf1f0b5366717468dd5b0b",
    "58-prep/confirmation-plan.json": "01b7d8de08742ab4b490900ea9543230d6a393d4fe4ac9a1fd21684040a597ae",
    "58-lc3/lc3/lc3-scores.npz": "10ef53ae387bdf676759906525aa51a565602c15ed26f7df7e51ae9cf5bfbaf1",
    "58-lc4/lc4/lc4-grids.npz": "5cb5df2dc12c4b00d4ba94bb62c298ab13c6d031f75b7599ec8e31f4b94b7c09",
    "57/kernel/kernel.npz": "e7f2ee9e7ccc1e809549cba1ca489dfe9b336c07d7a90317fd4a7a4b2f42d06e",
    "58-lc2/lc2/lc2-values.npz": "7129a08382bcd130f6280561d1da11c27503f18989f61634df98203ef8acadff",
}
SEEDS = (261267571, 261267572)
BASIS = dct(np.eye(60), type=2, norm="ortho", axis=0).T[:, :8]


def read(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def displacement(theta, bounds, weights):
    q = 2*(theta-bounds[:, 0])/np.diff(bounds).ravel()-1
    def one(w):
        h = np.tanh(q@w["ema_encoder"] + w["ema_bias"])@w["ema_head"]+w["ema_offset"]
        return .97*expit(h)
    return np.stack([one(w) for w in weights])


def whiten(y, cov):
    sc = np.sqrt(np.diag(cov))
    c = cov/sc[:, None]/sc
    return np.linalg.solve(np.linalg.cholesky((c+c.T)*.5), (y/sc).T).T


def gains(y, cov, delta):
    # The common determinant and the remaining 52 coordinates cancel.
    x = whiten(y, cov) @ BASIS
    values = []
    for dx in delta:
        v = 1-dx**2
        a = x*dx/v
        log_mh_over_g = np.sum(.5*x**2-.5*((x**2+dx**2)/v+np.log(v))
                               + np.logaddexp(a, -a)-np.log(2), axis=1)
        values.append(np.logaddexp(log_mh_over_g, 0.)-np.log(2.))
    return np.stack(values, axis=1)


def foreground_variance(theta, cov, kernel):
    # Recover each band's DWD contribution to the 8 white DCT axes.
    a, b, c, d = theta[2:6]
    edges = np.log(kernel["band_edges_hz"])
    half = np.diff(edges)/2
    x, w = np.polynomial.legendre.leggauss(int(kernel["quadrature_order"]))
    lf = edges[:-1, None]+half[:, None]*(1+x)
    lx = lf-np.log(kernel["reference_frequency_hz"])
    lo = a*np.log(10.)+b*lx-np.logaddexp(0., c*np.log(10.)+d*lx)
    p = np.sum(np.exp(lo-2*lf)*w, axis=-1)*half*3*kernel["hubble_si"]**2/(4*np.pi**2)
    weights2 = p[kernel["populated_band_indices"]]/kernel["uncut_catalogue_power"]
    projection = whiten(np.eye(60), cov)@BASIS
    v = np.einsum("ai,bac,ci,b->bi", projection, kernel["band_covariance"], projection, weights2)
    check(v.min() > -1e-9 and v.sum(0).max() <= 1+1e-9, "band variances")
    return v


def cumulants(theta, cov, delta, kernel):
    # Uniform independent phases + independent Gaussian noise at fixed theta.
    # A cos(phi)+B sin(phi) has v=(A^2+B^2)/2 and kappa4=-3v^2/2.
    # Thus |kappa4| <= 1.5 sum_b (sum_{s in b} v_s)^2 <= 1.5 r^2.
    # Unit-variance symmetric pair with displacement d has kappa4=-2d^4.
    # Mixing it with the equal-variance normal at lambda=.5 gives -d^4.
    v = foreground_variance(theta, cov, kernel)
    r = v.sum(0)
    loose, band = 1.5*r**2, 1.5*(v**2).sum(0)
    model = delta**4
    return dict(foreground_fraction=r, absolute_kappa4_upper_loose=loose,
                absolute_kappa4_upper_band=band, model_absolute_kappa4=model,
                exceeds_loose_count=(model > loose+1e-8).sum(1),
                exceeds_band_count=(model > band+1e-8).sum(1))


def l57(o, pred, bounds, weights):
    c = o["center"]
    nll = np.stack([pred[f"primary/{k}/nll"] for k in SEEDS], axis=1)
    replay = np.zeros_like(nll)
    for i, cov in enumerate(o["C"]):
        s = c == i
        replay[s] = -gains(o["y"][s], cov, displacement(o["theta"][i], bounds, weights))/60
    err = float(np.max(np.abs(nll-replay)))
    check(err < 1e-10, "LC5.7 replay NLL")
    score = np.stack([pred[f"primary/{k}/score"] for k in SEEDS])
    risk = ((score-pred["teacher"])**2 - (pred["reference"]-pred["teacher"])**2).mean(0)
    p = o["is_p"].astype(bool)
    broad = ~o["stress"][c].astype(bool)
    pcenters = np.unique(c[broad])
    per_law = []
    for mask in (p, ~p):
        per_law.append(np.array([nll[mask & (c == i)].mean() for i in pcenters]))
    interaction = per_law[0]-per_law[1]
    return dict(max_abs_nll_replay_error=err, broad_P_count=int((broad&p).sum()),
                broad_P_acc_ast_excess_risk=risk[broad&p].mean(),
                excess_nll_nat_per_real_coord_P_G=np.mean(per_law, axis=1),
                excess_nll_P_minus_G=interaction.mean(),
                paired_center_se=interaction.std(ddof=1)/np.sqrt(len(pcenters)))


def mixture(a):
    s = a["mixture/stress"][a["mixture/center"]]
    exact = a["mixture/exact_delta"]
    result = {}
    for key, mask in (("pooled", s|~s), ("broad", ~s), ("stress", s)):
        null = np.sqrt(np.mean(exact[mask]**2))
        errors = [np.sqrt(np.mean((a[f"mixture/seed-{k}/delta"][mask]-exact[mask])**2)) for k in SEEDS]
        result[key] = dict(null_rmse=null, rmse=errors, rmse_over_null=np.asarray(errors)/null,
                           null_rmse_by_direction=np.sqrt(np.mean(exact[mask]**2, axis=(0, 2))))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=".", type=Path)
    ap.add_argument("--live", type=Path, help="Optional local LC5.8 raw confirmation directory")
    ap.add_argument("--archive-only", action="store_true", help="Use only committed GitHub data")
    args = ap.parse_args()
    base = args.repo/"results/research/route-b"
    live = args.live or args.repo/"runs/research/route-b/tdcii-lc58-confirmation"
    paths = {k:base/("p66-tdcii-lc"+k) for k in FILES}
    for name, path in paths.items():
        check(hashlib.sha256(path.read_bytes()).hexdigest() == FILES[name], f"SHA-256 {name}")
    plan = json.loads(paths["58-prep/confirmation-plan.json"].read_text())
    check(plan["lambda_value"] == .50, "lambda")
    bounds = np.array(plan["bounds"])
    weights = [read(paths[f"57-repair/fits/physical-moment-hybrid-{k}/ema-20000.npz"]) for k in SEEDS]
    result = dict(scope="Exploratory. No resampling or changes to registered tests.",
                  seed_order=SEEDS, source_sha256=FILES)
    result["lc57_shrink"] = l57(read(paths["57-shrink/physical/observations.npz"]),
                                read(paths["57-shrink/screen-predictions.npz"]), bounds, weights)
    result["lc58_lc2_mixture"] = mixture(read(paths["58-lc2/lc2/lc2-values.npz"]))
    pilot = read(paths["58-prep/pilot.npz"])
    kernel = read(paths["57/kernel/kernel.npz"])
    theta = pilot["theta"][:4]
    delta = [displacement(t, bounds, weights) for t in theta]
    result["lc58_physical_cumulant_limits"] = {
        str(i):cumulants(t, pilot["C"][i], delta[i], kernel) for i, t in enumerate(theta)}
    result["center_order"] = ["truth", "galactic_interior", "acc_ast_interior", "sw_interior"]
    if not args.archive_only and ((live/"chunks").is_dir() or args.live):
        grids = read(paths["58-lc4/lc4/lc4-grids.npz"])
        scores = read(paths["58-lc3/lc3/lc3-scores.npz"])
        cells = {}
        err, rows = 0., 0
        for law in ("G", "P"):
            values = []
            for i in range(4):
                chunks = sorted((live/"chunks").glob(f"{i}-{law}-*/data.npz"))
                check(bool(chunks), f"Missing {i}/{law} raw chunks")
                obs = [read(p) for p in chunks]
                y = np.concatenate([x["y"] for x in obs])
                hashes = np.array([hashlib.sha256(row.tobytes()).hexdigest() for row in y])
                prefix = f"center-{i}/{law}"
                check(np.array_equal(hashes, scores[prefix+"/observation_hash"]), "LC3 hash mismatch")
                rows += len(y)
                v = gains(y, pilot["C"][i], delta[i])
                raw = grids[prefix+"/raw"][0]
                check(np.max(abs(grids[prefix+"/theta"][0]-theta[i])) < 1e-12, "LC4 anchor")
                err = max(err, np.max(np.abs(raw[2:]-raw[1]-v[0])))
                values.append(v)
            means = np.array([a.mean(0) for a in values])
            se = np.array([a.std(0, ddof=1)/np.sqrt(len(a)) for a in values])
            cells[law] = dict(n_by_center=[len(a) for a in values], mean_by_center=means,
                              MCSE_by_center=se, fixed_equal_center_mean=means.mean(0),
                              fixed_equal_center_MCSE=np.sqrt(np.sum(se**2, axis=0))/4,
                              raw_row_mean=np.concatenate(values).mean(0))
        check(rows == 19200 and err < 1e-9, "LC3/LC4 replay")
        result["lc58_log_gain"] = dict(measure="log B minus log dense G at generating theta, nat per observation",
                                        hashes_verified=rows, max_anchor_error=err, by_law=cells)
    else:
        result["lc58_log_gain"] = "Not evaluated. Full LC3 raw chunks required."
    print(json.dumps(result, indent=2, default=lambda x:x.tolist(), allow_nan=False))


if __name__ == "__main__":
    main()
