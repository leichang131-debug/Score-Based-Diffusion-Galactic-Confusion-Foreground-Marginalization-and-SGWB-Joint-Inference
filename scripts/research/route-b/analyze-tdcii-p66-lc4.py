"""Same-observation attribution from the retained P A-matched and B-linear chains."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

from sgwb_diffusion.inference.p66_evidence import digest, read, write_receipt
from sgwb_diffusion.likelihoods.gaussian import spectrum_components

METHODS = ("A-matched", "B-linear")
COLORS = {"A-matched": "#156585", "B-linear": "#c45127"}
CURVES = {"delta_log_a": ("A-matched", "#156585"), "delta_log_b": ("B-linear", "#c45127"),
          "delta_log_r": ("Correction", "#3b4556")}


def save(fig, path):
    fig.savefig(path, bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def scan_deltas(rows, names, anchor_name):
    anchor = rows[anchor_name]
    return {name: {f"delta_{quantity}": rows[name][quantity] - anchor[quantity]
                   for quantity in ("log_a", "log_b", "log_r")} for name in names}


def plot_profiles(probes, rows, labels, out):
    fig, panels = plt.subplots(2, 5, figsize=(16, 6), constrained_layout=True)
    for ax, label in zip(panels.flat, labels, strict=True):
        for method, style in zip(METHODS, ("-", "--"), strict=True):
            prefix = f"{method}/joint-direction/{label}/"
            keys = [k for k in probes if k.startswith(prefix)]
            zero, = [k for k in keys if probes[k]["realized_coordinate"] == 0]
            delta = scan_deltas(rows, keys, zero)
            axis = [probes[k]["realized_coordinate"] for k in keys]
            for k, (name, color) in CURVES.items():
                ax.plot(axis, [delta[key][k] for key in keys], style, color=color,
                        label=f"{name}, {method} anchor")
        ax.axhline(0, color=".55", lw=.6)
        ax.set_title(label)
    handles, names = panels[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=3, fontsize=8)
    for ax in panels[-1]:
        ax.set_xlabel("Joint displacement (0 at anchor)")
    fig.supylabel("Log likelihood / correction change (nat)")
    fig.suptitle("000001/P · Joint likelihood scans")
    save(fig, out / "joint-scans.pdf")

    keys = [k for k in probes if k.startswith("between-method-centers/")]
    delta = scan_deltas(rows, keys, keys[0])
    fig, ax = plt.subplots(figsize=(6, 3.6), constrained_layout=True)
    for k, (name, color) in CURVES.items():
        ax.plot([float(key.rsplit("/",1)[1]) for key in keys],
                [delta[key][k] for key in keys], "o-", label=name, color=color)
    ax.set(xlabel="Fraction from A median vector to B median vector",
           ylabel="Change relative to A median vector (nat)", title="000001/P · Same ten-dimensional path")
    ax.legend()
    save(fig, out / "between-centers.pdf")
    return delta[keys[-1]]


def plot_marginals(draws, truth, order, out):
    pairs = (("log_Omega_ast", "alpha_ast"), ("log_Omega_0", "log_fp"),
             ("log_Omega_ast", "log_Omega_0"), ("delta_x_amp", "log_Omega_ast"),
             ("N_acc_amp", "log_Omega_0"), ("log_A1", "log_Omega_ast"),
             ("alpha1", "alpha_ast"), ("log_A2", "log_Omega_0"), ("alpha2", "log_fp"))
    fig, panels = plt.subplots(3, 3, figsize=(11, 9), constrained_layout=True)
    for ax, (x, y) in zip(panels.flat, pairs, strict=True):
        i, j = order.index(x), order.index(y)
        both = np.vstack([*draws.values(), truth[None]])
        bounds = [(both[:, k].min(), both[:, k].max()) for k in (i, j)]
        for method, sample in draws.items():
            hist, xe, ye = np.histogram2d(sample[:, i], sample[:, j], bins=38, range=bounds)
            hist = gaussian_filter(hist, sigma=1., mode="reflect")
            x_edges = np.r_[xe[0], (xe[:-1]+xe[1:])/2, xe[-1]]
            y_edges = np.r_[ye[0], (ye[:-1]+ye[1:])/2, ye[-1]]
            levels = []
            ordered = np.sort(hist.ravel())[::-1]
            mass = np.cumsum(ordered) / ordered.sum()
            for quantile in (.95, .68):
                levels.append(ordered[min(np.searchsorted(mass, quantile), len(ordered)-1)])
            ax.contour(x_edges, y_edges, np.pad(hist.T, 1),
                       levels=np.unique(levels), colors=[COLORS[method]], linewidths=[.8, 1.4])
            ax.plot([], [], color=COLORS[method], label=method)
        ax.plot(truth[i], truth[j], "+", color="black", ms=8, label="Injection")
        ax.set(xlabel=x, ylabel=y)
    panels[0, 0].legend(fontsize=8)
    fig.suptitle("000001/P · Marginal posterior mass contours (68%, 95% smoothed histogram estimates)")
    save(fig, out / "marginals.pdf")


def noise_inputs(fixture):
    with np.load(fixture, allow_pickle=False) as data:
        # A-matched has static PSD-normalized instrumental response tables.
        transfers = {name: np.real(np.trace(data[f"table_{name}_transfer"], axis1=-2, axis2=-1))
                     for name in ("acc", "oms")}
    return transfers["acc"] * 1e-30, transfers["oms"] * 1e-24


def plot_spectra(draws, truth, frequency, transfers, levels, out):
    def families(f, theta, acc, oms):
        n_acc = theta[0]**2 * acc
        n_oms = theta[1]**2 * oms
        return np.concatenate((spectrum_components(f, theta), np.stack((n_acc, n_oms, n_acc+n_oms))))

    fig, panels = plt.subplots(2, 3, figsize=(13, 6), constrained_layout=True)
    quantities = ("Galactic GB template", "Astrophysical SGWB", "Sound-wave SGWB",
                  "ACC XYZ trace", "OMS XYZ trace", "Total instrumental XYZ trace")
    true = families(frequency, truth, *transfers)
    quantiles = {}
    for method, x in draws.items():
        blocks = []
        for sl in np.array_split(np.arange(len(frequency)), 28):
            band = families(frequency[sl][None,:], x.T[:,:,None], *(v[sl][None,:] for v in transfers))
            blocks.append(np.quantile(band, levels, axis=1))
        quantiles[method] = np.concatenate(blocks, axis=-1)
    for i, ax in enumerate(panels.flat):
        ax.plot(frequency * 1000, true[i], "k--", lw=1, label="Injection")
        for method, a in quantiles.items():
            color = COLORS[method]
            ax.fill_between(frequency * 1000, a[0,i], a[-1,i], color=color, alpha=.15)
            ax.fill_between(frequency * 1000, a[1,i], a[-2,i], color=color, alpha=.26)
            ax.plot(frequency * 1000, a[2,i], color=color, lw=1, label=method)
        ax.set(xscale="log", yscale="log", xlabel="Frequency (mHz)", title=quantities[i],
               ylabel=r"$\Omega_{\rm GW}$" if i < 3 else "XYZ trace PSD (Hz$^{-1}$)")
    panels[0, 0].legend(fontsize=8)
    fig.suptitle("000001/P · Joint-draw posterior spectra (median, 68% and 95% intervals)")
    save(fig, out / "spectra-noise.pdf")
    return dict(frequency_hz=frequency.tolist(), labels=list(quantities), injection=true.tolist(),
                quantiles={method: q.tolist() for method, q in quantiles.items()})


def plot_boundary(stats, labels, out):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=True, constrained_layout=True)
    for ax, side in zip(axes, ("lower", "upper"), strict=True):
        for method, offset in zip(METHODS, (-.18, .18), strict=True):
            ax.bar(np.arange(len(labels))+offset, stats[method][f"boundary_{side}_mass"],
                   width=.36, color=COLORS[method], label=method)
        ax.set_xticks(np.arange(len(labels)), labels, rotation=45, ha="right")
        ax.set_title(f"{side.title()} 5% of prior interval")
    axes[0].set_ylabel("Retained posterior mass")
    axes[0].legend()
    save(fig, out / "boundary-mass.pdf")


def lc4(cfg, registered, targets, chains, matrix, frequency, out, bind_target):
    lc1_path = out / "lc1.json"
    num = read(lc1_path)
    if num["probes_sha256"] != digest(out / "probes.json") or "passed" not in num:
        raise ValueError("LC4 requires the completed LC1 record for these registered coordinates")
    rows = num["targets"]["P"]["rows"]
    probes = registered["points"]["P"]
    if set(probes) != set(rows):
        raise ValueError("P scan does not match the registered grid")
    if num["targets"]["P"]["failed_probe_ids"]:
        raise ValueError("P has numerical failures; retain LC1 evidence and revisit LC4 evaluation")

    labels = matrix["prior"]["parameter_order"]
    low, high = np.asarray(matrix["prior"]["bounds_code"]).T
    width = high - low
    group, = [group for group in read(targets / "registry.json")["observations"] if group["id"] == cfg["observation_id"]]
    truth = np.asarray(matrix["fixed_registered_points"][group["index"]])
    draws = {method: chains[f"P/{method}"].reshape(-1, len(labels)) for method in METHODS}
    levels = cfg["credible_quantiles"]
    stats = {}
    for method, sample in draws.items():
        q = np.quantile(sample, levels, axis=0)
        stats[method] = dict(draws=len(sample), quantiles=q.tolist(),
            signed_error=(q[2]-truth).tolist(), absolute_error=abs(q[2]-truth).tolist(),
            width_95=(q[-1]-q[0]).tolist(), within_95=((q[0]<=truth)&(truth<=q[-1])).tolist(),
            boundary_lower_mass=np.mean(sample <= low+cfg["edge_fraction"]*width, axis=0).tolist(),
            boundary_upper_mass=np.mean(sample >= high-cfg["edge_fraction"]*width, axis=0).tolist(),
            pearson=np.corrcoef(sample.T).tolist())

    _, gaussian, _ = bind_target(targets, registered["chain_bindings"]["P/A-matched"], "P", "A-matched")
    evidence = {}
    for name, point in probes.items():
        result = rows[name]["production"]
        log_a = float(gaussian(np.asarray(point["theta"])))
        np.testing.assert_allclose(log_a, result["log_a"], atol=1e-7, rtol=0)
        np.testing.assert_allclose(result["log_b"] - log_a, result["log_r"], atol=1e-7, rtol=0)
        evidence[name] = dict(theta=point["theta"], log_a=log_a,
                              log_b=result["log_b"], log_r=result["log_r"])
    center = plot_profiles(probes, evidence, labels, out)
    plot_marginals(draws, truth, labels, out)
    handoff = Path(__file__).resolve().parents[3] / "results/research/route-b/p4-tdcii-b2-handoff/p5-interface.json"
    fixture = handoff.parents[4] / read(handoff)["observation"]["paths"]["engineering_fixture"]
    if digest(fixture) != registered["chain_bindings"]["P/A-matched"]["qualification"]["reference_context"]["expected_fixture_sha256"]:
        raise ValueError("Instrumental transfer fixture checksum changed")
    spectra = plot_spectra(draws, truth, frequency, noise_inputs(fixture), levels, out)
    plot_boundary(stats, labels, out)

    write_receipt(out / "lc4-spectra.json", spectra)
    write_receipt(out / "lc4.json", dict(observation_id=cfg["observation_id"], observation_pairs=1,
        config_sha256=registered["config_sha256"], attribution_script_sha256=digest(Path(__file__)),
        lc1_sha256=digest(lc1_path), parameter_order=labels, truth=truth.tolist(),
        quantile_levels=levels, boundary_fraction=cfg["edge_fraction"],
        parameter_results=stats, center_path_delta_nat=center,
        maximum_same_coordinate_log_a_difference_nat=max(
            abs(evidence[name]["log_a"]-rows[name]["production"]["log_a"]) for name in evidence),
        scan_rows=evidence))
    print("P center path A, B, correction", center, flush=True)
