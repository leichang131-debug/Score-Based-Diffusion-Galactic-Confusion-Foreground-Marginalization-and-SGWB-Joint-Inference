"""Exploratory LC5.9 audit. Run from the repository root with full local inputs.

Requires the Triangle environment and canonical archives in data/raw and runs.
No draws, fitting, chain continuation or model selection. Results are written
to an explicitly requested empty directory. See source code at 2ae542b7.
The statistic is the marginal fourth cumulant in whitened DCT coordinates.
It is not a scientific acceptance gate, a joint KL statistic or a posterior test.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np
from scipy.special import expit

from sgwb_diffusion.physics.foreground import frequency_band_indices
from sgwb_diffusion.physics.tdcii_convergence import complex_envelope, windowed_branches
from sgwb_diffusion.physics.tdcii_detector import xyz2_p_strings
from sgwb_diffusion.physics.tdcii_gb import tdifly_parameters
from Triangle.TDIFly import TDIFlyGB


BASE = Path("results/research/route-b")
R = runpy.run_path("scripts/research/route-b/run-tdcii-p66-lc57.py")
J = R["J"]
M = R["LC56"]["M"]



def read(p):
    return json.loads(p.read_bytes())


def check(condition, why):
    if not condition:
        raise ValueError(why)


def verify(path, digest):
    check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, str(path))


def tsv(out, name, records):
    with (out / name).open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def sources(ctx, cache, positions):
    """Deterministic part of LC5.6 phase_library, no RNG calls."""
    _, _, layout, _, driver, orbit, _, rows, _, engine, pilot, _, _ = ctx
    bins = layout["rfft_bin_indices"][positions]
    nfft, dt, count = (layout[k] for k in ("fft_samples", "cadence_s", "raw_samples_per_segment"))
    crop = (count - nfft) // 2
    bands = cache["populated_band_indices"]
    labels = frequency_band_indices(rows[:, 1], cache["band_edges_hz"])
    group_bin = np.rint(rows[:, 1] * nfft * dt).astype(int)
    grouped = np.lexsort((labels, group_bin))
    table = np.column_stack((group_bin[grouped], labels[grouped]))
    groups = np.split(grouped, np.flatnonzero(np.any(np.diff(table, axis=0), axis=1)) + 1)
    half = engine["half_period_harmonics"]
    harmonics = np.arange(-half, half + 1)
    generators = [
        TDIFlyGB(orbit, xyz2_p_strings(), driver.time_tcb_s[d*count+crop:d*count+crop+nfft],
                 Nsparse=engine["envelope_samples"], drop_points=pilot["waveform_drop_points"])
        for d in range(2)
    ]
    band_index = {int(b): i for i, b in enumerate(bands)}
    dimension = len(bins) * 12
    slots = np.arange(dimension).reshape(2, len(bins), 6)
    for group in groups:
        active = np.flatnonzero(np.abs(bins-group_bin[group[0]]) <= engine["radius_bins"])
        if not len(active):
            continue
        indices = slots[:, active].ravel()
        b = band_index[labels[group[0]]]
        for begin in range(0, len(group), engine["batch_size"]):
            subset = rows[group[begin:begin+engine["batch_size"]]]
            params = tdifly_parameters(subset)
            branches = [windowed_branches(complex_envelope(gen(params, domain="frequency"), gen,
                         subset[:, 1], harmonics), subset[:, 1], bins[active][None], harmonics, nfft, dt)
                        for gen in generators]
            plus, minus = (np.stack(pair, axis=1) for pair in zip(*branches, strict=True))
            co, si = (M["LC5"]["pack"](v).reshape(len(subset), -1)
                      for v in (plus+minus, 1j*(plus-minus)))
            yield b, indices, co, si


def fisher(fn, t, widths, factor, c):
    """Local covariance Fisher matrix in [0,1] prior fractions, per observation."""
    records = []
    for step in [1e-3, 1e-4, 1e-5]:
        directions = np.diag(widths)
        d = np.stack([J.whiten_covariance((fn(t+v*step)-fn(t-v*step))/(2*step), *factor).ravel()
                      for v in directions]) / np.sqrt(2)
        # F = d @ d.T, using singular values to avoid squaring the condition first.
        u, singular, _ = np.linalg.svd(d, full_matrices=False)
        records.append(dict(center=c, step=step, condition_F=(singular[0]/singular[-1])**2,
                            sqrt_F_eigenvalues=json.dumps(singular.tolist()),
                            weakest_eigenvector=json.dumps(u[:, -1].tolist()),
                            next_weakest=json.dumps(u[:, -2].tolist())))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    out = parser.parse_args().out
    if not out.is_dir() or any(out.iterdir()):
        raise ValueError('Use an existing empty output directory')

    plan = read(BASE / "p66-tdcii-lc59/plan.json")
    tem = read(BASE / "p66-tdcii-lc58-prep/confirmation-plan.json")
    cfg = read(Path("configs/research/route-b/tdcii-p5-fresh-pair.json"))
    arc = Path(cfg["convergence_archive_path"])
    verify(arc, cfg["convergence_archive_sha256"])
    row_ids = np.load(arc)["recommended_guarded_row_ids"]
    row_hash = hashlib.sha256(row_ids.astype("<i8").tobytes()).hexdigest()
    check(row_hash == read(BASE / "p66-tdcii-lc5/generator.json")["source_rows_sha256"], "source IDs")
    ctx = runpy.run_path("scripts/research/route-b/run-tdcii-p6-pn.py")["load_context"](point_index=1)
    positions = np.asarray(plan["positions"])
    layout, rows, engine = ctx[2], ctx[7], ctx[9]
    bins = layout["rfft_bin_indices"][positions]
    near = np.rint(rows[:, 1] * layout["fft_samples"] * layout["cadence_s"]).astype(int)
    keep = np.abs(bins[:, None] - near) <= engine["radius_bins"]
    info = dict(ids_sha256=row_hash, guarded=len(rows), radius_bins=engine["radius_bins"],
                bins=bins.tolist(), frequency_mHz=(ctx[3][positions] * 1000).tolist(),
                contributing_union=int(keep.any(0).sum()), per_bin=keep.sum(axis=1).tolist(),
                per_group=[int(keep[g].any(0).sum()) for g in ([0, 1], [2, 3], [4])])
    print(info)
    path = BASE / "p66-tdcii-lc57/kernel/kernel.npz"
    verify(path, read(path.with_suffix(".json"))["archive_sha256"])
    cache = R["numpy_archive"](path)
    fn = R["covariance_kernel"](cache)
    basis = R["bases"]()
    np.testing.assert_allclose(basis.T@basis, np.eye(60), atol=1e-12)
    bounds = np.asarray(plan["prior"]["bounds_code"])
    widths = bounds[:, 1] - bounds[:, 0]
    grid = BASE / "p66-tdcii-lc58-lc4/lc4/lc4-grids.npz"
    verify(grid, plan["hashes"][str(grid)])
    data = np.load(grid)
    frozen = {}
    for seed, filename in tem["weights"]["physical"].items():
        path = Path(filename)
        ledger = read(BASE / "p66-tdcii-lc57-repair/fits/fits.json")
        job, = [e for e in ledger["jobs"] if e["domain"] == "physical"
                and str(e["seed"]) == seed and e["arm"] == "moment-hybrid"]
        verify(path, job["saves"]["20000"]["sha256"])
        frozen[seed] = R["ema"](path)
    centers = []
    local_info = []
    for c in range(4):
        t = data[f"center-{c}/P/theta"][0]
        np.testing.assert_array_equal(t, data[f"center-{c}/G/theta"][0])
        check(np.max(np.abs(data[f"center-{c}/P/delta"][0])) == 0, "anchor")
        slug = f"{c}-P-00000-00001"
        probe = Path("runs/research/route-b/tdcii-lc58-confirmation/probes") / slug / "data.npz"
        verify(probe, read(BASE / "p66-tdcii-lc58-lc1/probes" / slug / "receipt.json")["data_sha256"])
        raw = np.load(probe)
        cov = raw["C"]
        factor = J.covariance_factor(cov)
        err = np.max(np.abs(J.whiten_covariance(cov-fn(t), *factor)))
        check(err < 1e-7, "held-out projected total covariance")
        local_info.extend(fisher(fn, t, widths, factor, c))
        centers.append(dict(t=t, factor=factor, y=raw["y"], err=err, w=M["foreground_weights"](cache, t)[0],
                            k4=np.zeros(60), mixed=np.zeros((60,60)), var=np.zeros(60)))
    gram = np.zeros_like(cache["band_covariance"])
    nrow = 0
    for b, idx, co, si in sources(ctx, cache, positions):
        gram[b][np.ix_(idx, idx)] += (co.T@co + si.T@si)*.5
        x = np.zeros((2*len(co), 60))
        x[:, idx] = np.vstack((co, si))
        nrow += len(co)
        for center in centers:
            v = J.whiten_rows(x*center["w"][b], center["factor"])@basis
            # One U[0,2pi) phase per source across both days and all bins.
            # Var_s = (a_s^2+b_s^2)/2 and kappa4_s = -1.5 Var_s^2.
            a, b1 = np.split(v, 2)
            v_s = (a*a + b1*b1)*.5
            center["k4"] -= 1.5*np.sum(v_s**2, axis=0)
            center["var"] += np.sum(v_s, axis=0)
            # For one phase source, c_ij=(a_i a_j+b_i b_j)/2.
            # kappa_iijj = -(v_i v_j + 2 c_ij^2)/2; includes the diagonal.
            aa,bb,ab = a*a,b1*b1,a*b1
            center["mixed"] -= .5*(v_s.T@v_s) + .25*(aa.T@aa+bb.T@bb+2*ab.T@ab)
    check(nrow == info["contributing_union"], "source counts")
    rel = np.abs(gram-cache["band_covariance"]).max()/np.abs(cache["band_covariance"]).max()
    check(rel < 1e-10, "source response covariance mismatch")
    info["band_max_relative"] = float(rel)
    info["empty_response_bands"] = cache["populated_band_indices"][np.max(np.abs(gram), axis=(1, 2)) == 0].tolist()
    (out / "physical-sources.json").write_text(json.dumps(info, indent=2)+"\n")
    print("Reconstructed band covariance relative max", rel)
    summary, modes, mixed = [], [], []
    for i, center in enumerate(centers):
        cov_dwd = np.einsum("b,bij->ij", center["w"]**2, cache["band_covariance"])
        expected = np.diag(basis.T@J.whiten_covariance(cov_dwd, *center["factor"])@basis)
        var_gap = np.max(np.abs(expected - center["var"]))
        check(var_gap < 1e-8, "mode variance check")
        target = center["k4"]
        np.testing.assert_allclose(center["mixed"].diagonal(), target, atol=1e-14)
        for a,b in zip(*np.triu_indices(60,1)):
            mixed.append(dict(center=i, axis1=a+1,axis2=b+1, P_k4_iijj=center["mixed"][a,b], B_k4_iijj=0, G_k4_iijj=0))
        q = 2*(center["t"]-bounds[:, 0])/widths-1
        z = (J.whiten_rows(center["y"], center["factor"])@basis)[0, :8]
        for k, (seed, weight) in enumerate(frozen.items()):
            h = np.tanh(q@weight["encoder"] + weight["bias"])@weight["head"]+weight["offset"]
            delta = .97 * expit(h)
            # Recheck the chosen rotation, weight normalization and the shrinkage mixture
            # against the archived center's log-p/normal log-p difference.
            within = 1-delta**2
            r = z*delta/within
            ratio = np.sum(.5*(z*z-(z*z+delta**2)/within-np.log(within)) + np.logaddexp(r, -r) - np.log(2))
            lam = plan["lambda_value"]
            observed = np.logaddexp(np.log1p(-lam), np.log(lam)+ratio)
            reference = data[f"center-{i}/P/raw"][0]
            log_gap = abs(observed - (reference[k+2]-reference[1]))
            check(log_gap < 1e-8, "LC4 log density difference")
            # Density mixture retains the same zero mean and unit variance in each component.
            model = np.zeros(60)
            model[:8] = -2*lam*delta**4
            stat = dict(center=i, seed=seed, truth_code=json.dumps(center["t"].tolist()),
                        max_abs_P60=np.max(abs(target)), max_abs_P8=np.max(abs(target[:8])),
                        max_abs_B60=np.max(abs(model)), max_abs_B8=np.max(abs(model[:8])),
                        error_G8=np.linalg.norm(target[:8]), error_B8=np.linalg.norm((model-target)[:8]),
                        error_G60=np.linalg.norm(target), error_B60=np.linalg.norm(model-target),
                        covariance_error=center["err"], mode_variance_error=var_gap, LC4_log_gap=log_gap)
            summary.append(stat)
            print("center, seed, k4(P, mode 1), k4(B, mode 1), max |P|, max |B|, err G8, err B8",
                  i, seed, target[0], model[0], stat["max_abs_P60"], stat["max_abs_B60"],
                  stat["error_G8"], stat["error_B8"])
            for j in range(60):
                modes.append(dict(center=i, seed=seed, mode_one_based=j+1, active=j<8,
                                  DWD_variance_fraction=center["var"][j], P_k4=target[j], B_k4=model[j],
                                  G_k4=0, abs_error_B=abs(model[j]-target[j]), abs_error_G=abs(target[j])))
    tsv(out, "physical-summary.tsv", summary)
    tsv(out, "physical-modes.tsv", modes)
    tsv(out, "physical-fisher.tsv", local_info)
    tsv(out, "physical-mixed.tsv", mixed)


if __name__ == "__main__":
    main()
