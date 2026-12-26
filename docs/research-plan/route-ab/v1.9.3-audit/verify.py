"""Read-only cross-check of published CW90 diagnostics. Run at repository root."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path("results/research/route-b")
INPUTS = [ROOT / "v191-step04-confirmation/probe-physical.npz",
          ROOT / "v191-step028-redo/physical.npz",
          ROOT / "p66-tdcii-lc54/known-answer.npz",
          Path("docs/research-plan/route-ab/v1.9.2-audit/spectral_information.py"),
          Path("src/sgwb_diffusion/physics/tdcii_finite_window.py")]
ORIGINAL = "e2ddff6855f715e602f8d901f28f0d84d34e2f00b7a86b63f7ca2efc47a3065e"
RANKS = [24, 48, 96]


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(name, folder=HERE):
    with (folder / name).open(newline="") as f:
        return list(csv.DictReader(f))


def original():
    manifest = HERE / "SHA256SUMS.original"
    require(digest(manifest) == ORIGINAL, "Unexpected source manifest")
    files = {}
    for line in manifest.read_text().splitlines():
        sha, filename = line.split("  ")
        if filename == "README.md":
            filename = "README.original.md"
        require(sha == digest(HERE / filename), filename)
        files[filename] = sha
    require(len(files) == 22, "Source package incomplete")
    return len(files)


def check_60():
    # Use precision cross terms for the flip, independent of the archived logpdf path.
    doc = json.loads((HERE / "probes.json").read_text())
    with np.load(INPUTS[0]) as d, np.load(INPUTS[1]) as basis:
        y = d["obs"].reshape(8, 60).T
        rr = basis["raw_basis"].T
        require(rr.shape == (60, 64), "template count")
        flips, errors = [], []
        for i, c in enumerate(d["covariance"]):
            precision = np.linalg.solve(c, np.eye(60))
            flips.append(2 * np.sum(y[:30] * (precision[:30, 30:] @ y[30:]), axis=0))
            target = y[:, 2*i:2*i+2]
            sign, logdet = np.linalg.slogdet(c)
            require(sign > 0, "covariance determinant")
            ll = (-30*np.log(2*np.pi) - np.log(d["scale"]).sum() - logdet/2
                  - np.sum(target * (precision @ target), axis=0)/2)
            np.testing.assert_allclose(ll, d["base_loglike"][i, 0], rtol=0, atol=1e-8)
            u = np.linalg.solve(np.linalg.cholesky(c), np.column_stack([rr, target]))
            axes = u[:, :64] / np.linalg.norm(u[:, :64], axis=0)
            g = rr.T @ precision
            x = (g @ target) / np.sqrt(np.sum(g * rr.T, axis=1))[:, None]
            errors.append(float(np.max(np.abs(axes.T @ u[:, 64:] - x))))
    span = np.ptp(flips, axis=0)
    flip = abs(flips[0][3] - flips[1][3])
    np.testing.assert_allclose(span, doc["sign_flip_max_delta_per_observation"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(flip, doc["sign_flip_center_index_1_P_galaxy_0_vs_1"], atol=1e-10, rtol=0)
    require(max(errors) < 1e-10 and doc["max_template_projection_error_512"] < 1e-10, "projection")
    return dict(observations=8, projection_count=512, projection_check_max=max(errors),
                galaxy_P_flip=float(flip), largest_flip=float(max(span)))


def check_4740():
    with np.load(INPUTS[2]) as d:
        y = d["G_observations"]
        require(y.shape == (64, 4740) and d["full_reference"].shape == (26, 64), "LC5.4 layout")
        require(np.isfinite(y).all() and len(np.unique(y, axis=0)) == 64, "G rows")
        np.testing.assert_array_equal(d["far"], np.arange(19, 25).reshape(3, 2))
        nrows = rows("full_pairs.csv")
        require(len(nrows) == 29, "two-block count")
        for r in nrows:
            worst = max(float(r[k]) for k in ["galaxy_max", "acc_ast_max", "sound_max"])
            require(worst == float(r["all_max"]) and float(r["full_abs_check"]) < .001,
                    "single-cut reference")
            if int(r["rank"]) == 0 and r["cut"] == "days":
                e = d["full_within_day_dense"] - d["full_reference"]
                np.testing.assert_allclose(abs(np.diff(e[d["far"]], axis=1)).max(), worst,
                                           atol=1e-5, rtol=0)
        results = {}
        for method in ["tree", "fixed", "hann"]:
            nodes = rows(method + "_nodes.csv")
            require(len(nodes) == 21 and {(int(r["rank"]), int(r["index"])) for r in nodes}
                    == {(k, i) for k in RANKS for i in range(19, 26)}, method)
            for r in nodes:
                require(0 <= float(r["max_rho"]) < 1 and int(r["iterations_completed"]) == 15
                        and np.isfinite(float(r["abs_logL_error"])), method)
            table = rows(method + "_pairs.csv")
            require([int(r["rank"]) for r in table[:3]] == RANKS, method)
            for r in table:
                require((int(r["points"]), int(r["n_observations"]), int(r["comparisons"]))
                        == (7, 64, 21*64), "all 7-point pairs")
                require(0 <= float(r["rms_delta_logL"]) <= float(r["max_delta_logL"]), "rms")
            results[method] = [float(r["max_delta_logL"]) for r in table[:3]]
        controls = {}
        for r in rows("tree_pairs.csv")[3:]:
            mode = r["rank"]
            err = (d["full_" + mode] - d["full_reference"])[19:26]
            # Pairwise variance identity sums all unordered pairs without a pair loop.
            peak = float(np.ptp(err, axis=0).max())
            rms = float(np.sqrt(7*np.sum((err - err.mean(axis=0))**2)/(21*64)))
            np.testing.assert_allclose([peak, rms], [float(r["max_delta_logL"]), float(r["rms_delta_logL"])],
                                       atol=1e-10, rtol=0)
            controls[mode] = peak
    require(len(controls) == 3, "missing controls")
    return dict(unique_G=64, single_cut_pairs=3, single_cut_comparisons=192,
                tree_pairs=21, tree_comparisons=1344, ranks=RANKS,
                archived_maxima=results, recomputed_control_maxima=controls)


def check_fft(folder):
    obj = json.loads((folder / "fft90.json").read_text())
    m = obj["small_dense"]
    require(m["dimension"] == 126 and m["min_eigenvalue"] > 0
            and m["adjoint_absolute_error"] < 1e-9 and m["symmetry_relative"] < 1e-11
            and m["covariance_relative_frobenius"] < 1e-11, "FFT reference")
    require(len(obj["benchmark"]) == 2, "FFT count")
    res = {}
    for result, F in zip(obj["benchmark"], (395, 946)):
        times = np.asarray(result["wall_seconds"])
        require(times.shape == (5,) and np.isfinite(times).all() and times.min() > 0, "timing")
        require(result["days"] == 90 and result["bins"] == [87, 86+F]
                and result["bins_per_day"] == F and result["dimension"] == 6*90*F
                and result["bilinear_relative_error"] < 1e-11 and result["one_rayleigh_quotient"] > 0,
                "FFT settings")
        require(result["median_s"] == np.median(times), "FFT median")
        res[str(F)] = result["median_s"]
    return dict(cpu_synthetic_matvec_seconds=res, small_dense=m)


def replay(folder):
    require(folder.resolve() != HERE, "Use a separate directory")
    differences = {}
    for name in sorted(HERE.glob("*.csv")):
        archived, fresh = rows(name.name), rows(name.name, folder)
        require(len(archived) == len(fresh), name.name)
        peak = 0.
        for a, b in zip(archived, fresh):
            require(a.keys() == b.keys(), name.name)
            for k in a:
                if k == "elapsed_s" or a[k] == b[k]:
                    continue
                err = abs(float(a[k])-float(b[k]))
                require(err < 1e-5, f"{name.name} {k} {err}")
                peak = max(peak, err)
        differences[name.name] = dict(rows=len(fresh), max_abs_difference_excluding_time=peak)
    old = json.loads((HERE / "probes.json").read_text())
    new = json.loads((folder / "probes.json").read_text())
    require(old.keys() == new.keys(), "probe keys")
    for k in old:
        np.testing.assert_allclose(old[k], new[k], rtol=0, atol=1e-10)
    raw = np.load(folder / "anchor.npy", mmap_mode="r")
    ids = np.arange(4740).reshape(2, 395, 6)[:, [0, 1, 197, 198, 394]].ravel()
    with np.load(INPUTS[0]) as d:
        scale, expected = d["scale"], d["covariance"][0]
        overlap = raw[np.ix_(ids, ids)] / scale[:, None] / scale[None, :]
        rel = float(np.linalg.norm(overlap - expected) / np.linalg.norm(expected))
        require(rel < 1e-10, "Anchor projection")
    return dict(csv=differences, probes_checked=True, fresh_fft=check_fft(folder),
                anchor_projection_relative_frobenius=rel)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--replay", type=Path, help="outputs freshly rebuilt outside the archive")
    args = cli.parse_args()
    report = dict(scope="Historical development diagnostics only. No production gate.",
                  input_sha256={str(f): digest(f) for f in INPUTS}, original_files=original(),
                  probes=check_60(), full=check_4740(), fft=check_fft(HERE))
    receipt = HERE / "verification.json"
    if receipt.exists():
        previous = json.loads(receipt.read_text())
        require(report["input_sha256"] == previous["input_sha256"], "Reference inputs changed")
    if args.replay:
        report["replay"] = replay(args.replay)
    print(json.dumps(report, indent=2, allow_nan=False))
