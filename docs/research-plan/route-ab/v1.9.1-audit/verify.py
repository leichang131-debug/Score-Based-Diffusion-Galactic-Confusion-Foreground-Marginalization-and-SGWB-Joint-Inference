"""Check v1.9.1 retrospective evidence from the repository root, using NumPy only.

This entry point never regenerates sources or runs a sampler. The external
replay supplies fresh per-source quantities for --data-dir to compare.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
BASE = Path("results/research/route-b")
STEP02 = BASE / "v19-step02"
DOC = Path("docs/research-plan/route-ab")
D, M = np.diag_indices(60), np.triu_indices(60, 1)
METRICS = ("diag", "mixed", "projection")
METHODS = ("dense", "first8", "best8", "rotated")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(condition, name):
    if not np.all(condition):
        raise ValueError(name)


def close(x, y, name, rtol=1e-8, atol=0.0):
    check(np.shape(x) == np.shape(y) and np.isfinite(x).all() and np.isfinite(y).all(), name)
    np.testing.assert_allclose(x, y, rtol=rtol, atol=atol, equal_nan=False, err_msg=name)


def compare(x, y, name):
    if isinstance(y, dict):
        check(x.keys() == y.keys(), name)
        for key in y:
            compare(x[key], y[key], name + "/" + key)
    elif isinstance(y, list):
        check(len(x) == len(y), name)
        for i, item in enumerate(y):
            compare(x[i], item, f"{name}/{i}")
    elif isinstance(y, (float, np.floating)):
        close(x, y, name)
    else:
        check(x == y, name)


def digest(path, expected):
    check(hashlib.sha256(path.read_bytes()).hexdigest() == expected, str(path))


def inputs():
    cfgfile = Path("configs/research/route-b/tdcii-v19-step02.json")
    cfg = read(cfgfile)
    receipt = read(STEP02 / "verification.json")
    digest(cfgfile, receipt["protocol_sha256"])
    digest(Path("scripts/research/route-b/verify-tdcii-v19-step02.py"), receipt["runner_sha256"])
    for name, expected in cfg["pinned_sha256"].items():
        digest(Path(name), expected)
    dev = STEP02 / "development-cumulants.npz"
    all_data = STEP02 / "cumulants.npz"
    check(read(dev.with_name("development.json")) == receipt["development"], "development receipt")
    digest(dev, receipt["development"]["data_sha256"])
    digest(all_data, receipt["cumulants_sha256"])
    check(receipt["physical_identity_passed"] and not receipt["formal_step_03_admitted"]
          and not receipt["comparison"]["all_four_pass"] and all(receipt["sampling"].values()),
          "step 02 decision")
    with np.load(all_data) as archive, np.load(dev) as train:
        z = dict(archive)
        for key in train.files:
            np.testing.assert_array_equal(train[key], z[key])
    for key, data in (("dev_centers", cfg["design"]["development_centers"]),
                      ("evaluation_centers", cfg["design"]["evaluation_centers"]),
                      ("directions", cfg["coordinates"]["independent_directions"])):
        np.testing.assert_array_equal(z[key], data)
    check(z["physical_dev"].shape == (12, 60, 60) and z["physical_eval"].shape == (64, 60, 60)
          and z["directions"].shape == (24, 60), "input dimensions")
    check((HERE / "statistics.json").read_bytes() == (DOC / "v1.9-statistics.json").read_bytes(),
          "v1.9 statistics")
    return cfg, z, receipt["comparison"]


def pilot():
    path = BASE / "p66-tdcii-lc59/P/continuous/checkpoint.npz"
    digest(path, read(DOC / "v1.9-audit/manifest.json")["sha256"][str(path)])
    with np.load(path) as pilot_data:
        accepted = pilot_data["actions"][3] == 2
        local = pilot_data["local"][3].astype(bool)
        draws = pilot_data["draws"][3]
    global_accept = accepted & ~local
    last = int(np.flatnonzero(global_accept)[-1]) + 1
    check(len(draws) == 1024 and last == 443, "P4 history")

    def trailing(mask):
        return [int((mask & accepted)[last:].sum()), int(mask[last:].sum())]

    return dict(last_global=last, global_after=trailing(~local), local_after=trailing(local),
                retained_half_global_accepts=[int(v.sum()) for v in np.split(global_accept[128:], 2)],
                medians_after_443=np.median(draws[last:], axis=0).tolist())


def tensor_stats(values):
    return dict(mean=values.mean(), min=values.min(), max=values.max(),
                worse=int((values > 0).sum()), better=int((values < 0).sum()))


def history(cfg, z, receipt):
    k = z["physical_eval"]
    x, y = (k[:, i, j] for i, j in (D, M))
    p = z["evaluation_centers"]
    dev = z["physical_dev"]
    top = np.argsort(-np.sum(np.diagonal(dev, axis1=1, axis2=2)**2, axis=0))[:8]
    share = np.sum(x[:, :8]**2) / np.sum(x**2)
    h = -k.sum(axis=(1, 2))
    sources = read(BASE / "v19-step01/verification.json")["source_and_phase"]
    check(sources["projected_unique_source_count"] == 126308, "projected source count")
    report = dict(axis_indices_1based=(top+1).tolist(), old_axes_share=share,
                  retrospective_dev_best8_share=np.sum(x[:, top]**2)/np.sum(x**2),
                  dominant_axis13_count=int((np.argmax(abs(x), axis=1) == 12).sum()),
                  mixed_Frob_share=2*np.sum(y**2)/np.sum(k**2),
                  H_min_mean_max=[h.min(), h.mean(), h.max()], variance_fraction=h.mean()/120,
                  physical_control_delta_range=[h.min()**.25, h.max()**.25],
                  physical_control_count=8*sources["projected_unique_source_count"],
                  old_max_diagonal_RMSE_drop=1-np.sqrt(1-share),
                  eval_min=p.min(axis=0).tolist(), eval_max=p.max(axis=0).tolist(), P4=pilot())
    for name, data in [("diag", x), ("mixed", y)]:
        energy = np.sum(data**2, axis=1)
        report[name+"_top5_share"] = np.sort(energy)[-5:].sum()/energy.sum()
        report[name+"_corr_with_ACC_log_energy"] = np.corrcoef(p[:, 0], np.log(energy))[0, 1]

    design = cfg["design"]
    bounds = np.array(design["bounds_code"])
    q = (p-bounds.mean(axis=1))*2/np.ptp(bounds, axis=1)
    rng = np.random.default_rng([design["streams"]["evaluation"], design["tags"]["center_bootstrap"]])
    check(cfg["metric"]["n_bootstrap"] == 16000, "bootstrap size")
    samples = rng.integers(64, size=(16000, 64))
    excess = {}
    for index, seed in enumerate(cfg["model"]["seeds"]):
        with np.load(cfg["model"]["physical_weights"][str(seed)]) as weights:
            hidden = np.tanh(q @ weights["ema_encoder"] + weights["ema_bias"])
            logits = hidden @ weights["ema_head"] + weights["ema_offset"]
        diag = -(.97/(1+np.exp(-logits)))**4
        model = np.zeros_like(k)
        model[:, np.arange(8), np.arange(8)] = diag
        extra = diag @ (z["directions"][:, :8]**4).T
        close(model, z["model_eval"][:, index], "frozen EMA diagonal", 1e-12)
        close(extra, z["model_extra_eval"][:, index], "frozen EMA projections", 1e-12)
        ip = np.sum(x[:, :8]*diag)
        row = dict(projection_ratio=np.linalg.norm(extra-z["physical_extra_eval"])
                   / np.linalg.norm(z["physical_extra_eval"]),
                   global_rescale_post_hoc_max_diag_MSE_reduction=ip**2/np.sum(diag**2)/np.sum(x**2))
        for j, (name, (a, b)) in enumerate(zip(METRICS, (D, M))):
            target = k[:, a, b]
            loss = (target-model[:, a, b])**2
            diff = (loss-target**2).mean(axis=1)/np.mean(dev[:, a, b]**2)
            upper = np.quantile(diff[samples].mean(axis=1), 1-.05/4)
            endpoint = receipt["tests"][2*index+j]
            check(endpoint["seed"] == seed, "seed order")
            close([upper, diff.mean()], [endpoint["simultaneous_upper_95"], endpoint["mean"]],
                  "step 02 bootstrap")
            row[name] = dict(B_to_D_ratio=np.sqrt(loss.sum()/np.sum(target**2)), upper=upper,
                             centers_worse=int((diff > 0).sum()))
        report[str(seed)] = row
        excess[str(seed)] = tensor_stats((diag**2-2*diag*x[:, :8]).sum(axis=1))
    return report, excess


def table(root, filename, labels, fields):
    """Check the complete ordered key set and all finite columns, including replay."""
    def load(path):
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.reader(stream)
            header = next(reader)
            keys = list(labels)
            check(header == ["center", *keys, *fields], str(path))
            rows = list(reader)
        values = next(iter(labels.values())) if labels else [None]
        expected = [[str(i)] + ([str(v)] if keys else []) for i in range(12) for v in values]
        check([r[:1+len(keys)] for r in rows] == expected, f"{path} keys")
        data = np.array([r[1+len(keys):] for r in rows], dtype=float)
        check(data.shape == (len(expected), len(fields)) and np.isfinite(data).all(), str(path))
        return data.reshape(12, len(values), len(fields))

    data = load(root / filename)
    if root != HERE:
        ref = load(HERE / filename)
        if filename == "score_variances.csv":
            # Central differences for weak directions amplify BLAS roundoff.
            close(data[:, :, :-1], ref[:, :, :-1], filename, 5e-5)
            close(data[:, :, -1], ref[:, :, -1], "step sensitivity", 0, 5e-6)
        else:
            close(data, ref, filename)
    return data


def rotated_fit(train):
    """Use the normal equations on each possible active set, independent of SciPy NNLS."""
    mean = train.mean(axis=0)
    axes = np.linalg.eigh(mean)[1][:, -1:-9:-1]
    gram, rhs = np.zeros((8, 8)), np.zeros(8)
    for i, j in (D, M):
        x = (axes[i]*axes[j])**2
        scale2 = np.sum(train[:, i, j]**2)/len(train)
        gram += (x.T @ x)/scale2
        rhs += (x.T @ mean[i, j])/scale2
    # A feasible solution with nonnegative gradient on inactive axes is optimal.
    for mask in range(255, 0, -1):
        active = (mask & (1 << np.arange(8))) != 0
        a = np.zeros(8)
        a[active] = np.linalg.solve(gram[np.ix_(active, active)], rhs[active])
        if (a >= 0).all() and (gram @ a-rhs >= -1e-10).all():
            check(a.max() < .97**4, "amplitude limit")
            return axes, a
    raise ValueError("No feasible rotated fit")


def pooled(values, dense):
    return dict(rmse=np.sqrt(values.mean()), ratio_to_dense=np.sqrt(values.mean()/dense.mean()),
                better=int((values < dense).sum()), worse=int((values > dense).sum()),
                fold_ratio_min=np.sqrt((values/dense).min()), fold_ratio_max=np.sqrt((values/dense).max()))


def folds(root, z):
    loss_fields = [name+"_mse" for name in METRICS]
    losses = table(root, "loo.csv", {"method": METHODS}, loss_fields)
    own = table(root, "own_axes.csv", {"axis": range(1, 9)},
                ["phys_abs_k4", "rot_abs_k4", "ratio4", "phys_k6", "rot_k6", "matched4_ratio6"])
    tensor = table(root, "tensor.csv", {"model": METHODS[1:]},
                   ["excess_frobenius_squared", "model_norm", "abs_overlap", "physical_norm_lb",
                    "physical_norm_ub", "error_ratio_lower_bound"])
    alt = table(root, "fit_contracted.csv", {},
                loss_fields+["own_mse", "own_D_mse", "tensor_excess"])[:, 0]
    check((losses > 0).all() and (alt[:, :5] > 0).all(), "positive losses")
    b, a, ratio, k6, fitted6, matched = np.moveaxis(own, -1, 0)
    check((b > 0) & (k6 > 0) & (a >= 0), "own axis signs")
    close(ratio, a/b, "k4 ratio")
    close(fitted6, 8*a**1.5, "fitted k6")
    close(matched, 8*b**1.5/k6, "matched k6")
    check(((a == 0).sum(axis=1) == 1) & ((a > 2*b).sum(axis=1) == 7), "per-fold overfit")
    k = -z["physical_dev"]
    eye = np.eye(60)
    rotations = []
    for i, test in enumerate(k):
        train = np.delete(k, i, axis=0)
        diag = np.diagonal(train, axis1=1, axis2=2)
        top = np.argsort(-np.sum(diag**2, axis=0))[:8]
        u, coeff = rotated_fit(train)
        rotations.append(u)
        close(coeff, a[i], f"rotated amplitudes {i}")
        lb2 = np.sum(test[D]**2) + 6*np.sum(test[M]**2)
        h = test.sum()
        check(lb2 <= h*h, "physical norm bounds")
        fits = [(eye[:, :8], np.zeros(8), None),
                (eye[:, :8], diag.mean(axis=0)[:8], test[D][:8]),
                (eye[:, top], diag.mean(axis=0)[top], test[D][top]), (u, coeff, b[i])]
        for j, (axes, amp, target) in enumerate(fits):
            prediction = (axes**2*amp) @ (axes**2).T
            diff = test-prediction
            extra = z["physical_extra_dev"][i] + (z["directions"] @ axes)**4 @ amp
            close(losses[i, j], [np.mean(diff[D]**2), np.mean(diff[M]**2), np.mean(extra**2)],
                  f"held-out losses {i} {METHODS[j]}")
            if j:
                delta = np.sum((amp-target)**2-target**2)
                lower = np.sqrt(max(0., 1+delta/(h*h if delta >= 0 else lb2)))
                close(tensor[i, j-1], [delta, np.linalg.norm(amp), amp @ target,
                                      np.sqrt(lb2), h, lower], f"tensor {i} {METHODS[j]}")
    # Refit using the 11 training centers and test on the excluded row.
    # Recomputing the supplied contractions themselves requires source replay.
    def contractions(folder):
        with (folder / "fold_projections.csv").open(newline="") as stream:
            reader = csv.reader(stream)
            check(next(reader) == ["held_out", "center", *[f"b{j+1}" for j in range(8)]],
                  "fold projection header")
            rows = list(reader)
        check([r[:2] for r in rows] == [[str(i), str(j)] for i in range(12) for j in range(12)],
              "fold projection order")
        values = np.array([r[2:] for r in rows], dtype=float).reshape(12, 12, 8)
        check(np.isfinite(values) & (values > 0), "fold projection labels")
        return values

    projections = contractions(root)
    if root != HERE:
        close(projections, contractions(HERE), "replayed contractions")
    for i, axes in enumerate(rotations):
        target = projections[i, i]
        close(target, b[i], f"held-out projection {i}")
        amp = np.delete(projections[i], i, axis=0).mean(axis=0)
        check(np.max(amp) < .97**4, "physical amplitude cap")
        projected = (axes**2 * amp) @ (axes**2).T
        diff = projected-k[i]
        extra = z["physical_extra_dev"][i] + (z["directions"] @ axes)**4 @ amp
        close(alt[i], [np.mean(diff[D]**2), np.mean(diff[M]**2), np.mean(extra**2),
                       np.mean((amp-target)**2), np.mean(target**2), amp @ (amp-2*target)],
              f"contracted fit {i}")
    # The full tensor difference cancels the unknown physical norm.
    own_d = np.mean(b**2, axis=1)
    own_rot = np.mean((a-b)**2, axis=1)
    close(alt[:, 4], own_d, "contracted baseline")
    close(alt[:, 5], 8*(alt[:, 3]-own_d), "contracted tensor excess")
    close(tensor[:, 2, 0], 8*(own_rot-own_d), "rotated tensor excess")
    out = {method: {m: pooled(losses[:, j, t], losses[:, 0, t]) for t, m in enumerate(METRICS)}
           for j, method in enumerate(METHODS)}
    out["contracted"] = {m: pooled(alt[:, t], losses[:, 0, t]) for t, m in enumerate(METRICS)}
    for method, loss in (("dense", own_d), ("rotated", own_rot), ("contracted", alt[:, 3])):
        out[method]["own"] = pooled(loss, own_d)
    for j, method in enumerate(METHODS[1:]):
        out[method]["tensor_excess"] = tensor_stats(tensor[:, j, 0])
    out["contracted"]["tensor_excess"] = tensor_stats(alt[:, 5])
    axis_summary = dict(count=a.size, zero=int((a == 0).sum()), worse=int((a > 2*b).sum()),
                        ratio4_quartiles=np.quantile(ratio, [0, .25, .5, .75, 1]).tolist(),
                        matched4_ratio6_min_median_max=np.quantile(matched, [0, .5, 1]).tolist())
    return out, axis_summary, rotations, a


def score_tangents(kernel, t, width, registered):
    """Differentiate the archived band powers and spectra analytically.

    This is independent of the finite differences in audit_dev.py. The
    projection kernel and the definition of the observation remain fixed.
    """
    log10 = np.log(10.)
    edges = np.log(kernel["band_edges_hz"])
    half = np.diff(edges)[:, None]/2
    nodes, weights = np.polynomial.legendre.leggauss(int(kernel["quadrature_order"]))
    log_f = edges[:-1, None] + half*(1+nodes)
    log_x = log_f - np.log(kernel["reference_frequency_hz"])
    ratio = 10**t[4]*np.exp(t[5]*log_x)
    gb = (weights*half*3*kernel["hubble_si"]**2/(4*np.pi**2)
          * 10**t[2]*np.exp(t[3]*log_x-2*log_f)/(1+ratio))
    num = np.stack((log10*gb, log_x*gb))
    band = np.concatenate((gb[None], num, -num*ratio/(1+ratio)), axis=0).sum(axis=2)
    scales = band[:, kernel["populated_band_indices"]]/kernel["uncut_catalogue_power"]
    galaxy = np.einsum("kb,bij->kij", scales, kernel["band_covariance"])

    f = kernel["freq"]
    ast = 10**t[6]*(f/.001)**t[7]
    x = f/10**t[9]
    sw = 10**t[8]*x**3*(7/(4+3*x*x))**3.5
    transfer = kernel["transfer"]

    def project(omega):
        result = np.empty((60, 60))
        for i in range(3):
            for j in range(i, 3):
                spectrum = omega*kernel["gw"][:, i, j]
                block = (transfer.conj() @ (transfer*spectrum.conj()).T).real
                result[i::3, j::3] = block
                result[j::3, i::3] = block.T
        return result/(kernel["n"]*kernel["dt"])

    acc, oms = kernel["acc"], kernel["oms"]
    cov = t[0]**2*acc + t[1]**2*oms + galaxy[0] + project(ast+sw)
    grad = np.stack((2*t[0]*acc, 2*t[1]*oms, *galaxy[1:],
                     project(log10*ast), project(ast*np.log(f/.001)), project(log10*sw),
                     project(log10*sw*(21*x*x/(4+3*x*x)-3))))
    pos = np.arange(60)
    basis = np.cos(np.pi*(pos[:, None]+.5)*pos/60)/np.sqrt(30)
    basis[:, 0] /= np.sqrt(2)
    transform = np.linalg.solve(np.linalg.cholesky((cov+cov.T)/2).T, basis)
    white = transform.T @ ((grad+grad.swapaxes(1, 2))/2) @ transform
    flat = white.reshape(10, -1)
    scaled = width[:, None]*flat
    nuisance = scaled[:6].T
    sgwb = scaled[6:].T
    coefs = np.linalg.lstsq(nuisance, sgwb, rcond=1e-12)[0]
    return np.vstack((registered @ flat, sgwb.T, (sgwb-nuisance @ coefs).T)).reshape(11, 60, 60)


def scores(root, cfg, z, rotations, amplitudes):
    reg = read(BASE / "p66-tdcii-lc58-prep/confirmation-plan.json")
    sgwb = ["AST_amp", "AST_slope", "SW_amp", "SW_peak"]
    names = reg["direction_names"] + sgwb + ["nuisance_projected_"+s for s in sgwb]
    check(len(names) == len(set(names)) == 11, "score directions")
    fields = ["variance_D", "phys_minus_D", "relative_reduction_physical",
              "relative_reduction_rot", "relative_step_change"]
    data = table(root, "score_variances.csv", {"direction": names}, fields)
    dense, shift, phys, rot, step = np.moveaxis(data, -1, 0)
    check((dense > 0) & (shift < 0) & (rot >= 0) & (step >= 0) & (step < 1e-5), "score ranges")
    close(-shift/dense, phys, "physical variance decrease")
    # The physical fourth cumulant is a negative mixture of unit rank-one
    # fourth powers with total mass H. For unit Frobenius norm |u' A u| <= 1.
    check(phys <= -z["physical_dev"].sum(axis=(1, 2))[:, None]/2, "physical score bound")
    width = np.ptp(cfg["design"]["bounds_code"], axis=1)
    with np.load(BASE / "p66-tdcii-lc57/kernel/kernel.npz") as source:
        kernel = dict(source)
    for i, theta in enumerate(z["dev_centers"]):
        tangent = score_tangents(kernel, theta, width, np.array(reg["directions"]))
        norm = .5*np.sum(tangent**2, axis=(1, 2))
        diagonal = np.diagonal(rotations[i].T @ tangent @ rotations[i], axis1=1, axis2=2)
        predicted = .25*(diagonal**2 @ amplitudes[i])/norm
        close(norm, dense[i], f"Gaussian score variance {i}", 5e-5)
        close(predicted, rot[i], f"rotated score reduction {i}", 5e-5)

    def percent(v):
        return np.quantile(100*v, [0, .5, 1]).tolist()

    return {name: dict(physical_pct_min_median_max=percent(phys[:, j]),
                       rotated_pct_min_median_max=percent(rot[:, j]),
                       max_relative_step_change=step[:, j].max()) for j, name in enumerate(names)}


def numerical_checks(root):
    unit = read(root / "tensor_unit.json")
    check(set(unit) == {"orthogonal", "nonorthogonal", "max_control_error"}, "unit test keys")
    check(all(0 <= v < 1e-14 for v in unit.values()), "small tensor test")
    quad = read(root / "quadrature.json")
    labels = ["dev_center", "max_abs_k4_error", "max_abs_k6_error",
              "max_relative_score_variance_delta_error_3_registered_directions"]
    check(set(quad) == {"keys", "rows"} and quad["keys"] == labels, "phase check keys")
    rows = np.array(quad["rows"], dtype=float)
    check(rows.shape == (12, 4) and np.array_equal(rows[:, 0], np.arange(12)), "phase centers")
    errors = rows[:, 1:]
    check((errors >= 0) & (errors < [1e-12, 1e-12, 1e-7]), "eight-phase residuals")
    return dict(zip(labels[1:], errors.max(axis=0)))


def evaluate(root, cfg, z, archive, historical_excess):
    compare(read(root / "archive.json"), archive, "archive.json")
    metrics, own, rotations, amplitudes = folds(root, z)
    score = scores(root, cfg, z, rotations, amplitudes)
    residuals = numerical_checks(root)
    return dict(historical_tensor_excess=historical_excess, loo=metrics, own_axes=own,
                scores=score, quadrature_maxima=residuals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write-summary", action="store_true",
                       help="Rebuild summary.json in the archive after checking stored tables")
    modes.add_argument("--data-dir", type=Path, metavar="DIR",
                       help="Also validate a separate replay against the archived tables")
    args = parser.parse_args()
    cfg, z, receipt = inputs()
    archive, historical_excess = history(cfg, z, receipt)
    summary = evaluate(HERE, cfg, z, archive, historical_excess)
    print("PASS step 02 inputs, 64 historical centers, two EMAs, 16000 bootstraps and P4")
    print("PASS 12 LOO folds, 96 axes, tensor excess and amplitude comparison")
    print("PASS 11 score directions, stored eight-phase residuals for three directions and tensor unit checks")
    target = HERE / "summary.json"
    if args.write_summary:
        target.write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        print("WROTE", target)
    compare(summary, read(target), "summary.json")
    print("PASS archived summary")
    if args.data_dir:
        root = args.data_dir.resolve()
        check(root != HERE, "Use a separate replay directory")
        # Tables are compared entry by entry. Numerical residuals are checked
        # against the same absolute tolerances on each implementation of BLAS.
        evaluate(root, cfg, z, archive, historical_excess)
        print("PASS replay comparison", root)


if __name__ == "__main__":
    main()
