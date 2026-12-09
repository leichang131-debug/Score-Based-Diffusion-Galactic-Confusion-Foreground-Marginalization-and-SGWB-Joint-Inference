#!/usr/bin/env python3
"""Audit the frozen 000001 B-linear solver and explain the matched P pair."""
import argparse
from dataclasses import replace
from importlib.metadata import version
import json
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np

from sgwb_diffusion.inference.p66_evidence import digest, read, require_receipt, write_receipt
from sgwb_diffusion.likelihoods.gaussian import spectrum_components

HERE = Path(__file__).resolve()
P = runpy.run_path(str(HERE.with_name("prepare-tdcii-p66.py")))
ROOT = P["ROOT"]
CONFIG = ROOT / "configs/research/route-b/tdcii-p66-lc1-lc4.json"


def archive(cfg):
    """Load historical draws with identity and original acceptance checks."""
    targets = ROOT / cfg["target_archive"]
    admission_path = targets / "admission.json"
    admission = read(admission_path)
    chains, bindings = {}, {}
    for cell, methods in cfg["chains"].items():
        for method, stem in methods.items():
            key = f"{cell}/{method}"
            folder = ROOT / cfg["chain_archive"] / stem / "formal"
            audit = folder / "audit.json"
            rec = require_receipt(audit)
            chain = folder / "checkpoint.npz"
            target = targets / "targets" / f"{cell}-{method}.json"
            qualification = read(target)["contract"]
            dataset = targets / "observation" / f"{cell}-{method}.npz"
            if (rec["passed"] != (key not in cfg["failed_chains_for_development_probes_only"])
                    or rec["stage"] != "formal" or rec["identity"]["id"] != cfg["observation_id"]
                    or rec["identity"]["admission_sha256"] != digest(admission_path)
                    or rec["identity"]["receipt_sha256"] != digest(target)
                    or rec["target_contract"] != qualification
                    or rec["observation_sha256"] != digest(dataset)
                    or admission["receipt_sha256"][f"{cell}-{method}"] != digest(target)):
                raise ValueError(f"Unexpected frozen inputs for {key}")
            with np.load(chain, allow_pickle=False) as data:
                chains[key] = data["draws"][:, read(audit)["warmup"]:]
            bindings[key] = dict(checkpoint_sha256=digest(chain), audit_sha256=digest(audit),
                                 verifier_receipt_sha256=digest(folder / "verification-receipt.json"),
                                 target_receipt_sha256=digest(target),
                                 qualification=qualification, passed=rec["passed"])
        with np.load(targets / "observation" / f"{cell}-A-matched.npz") as a, \
                np.load(targets / "observation" / f"{cell}-B-linear.npz") as b:
            for field in ("fft_xyz", "frequency_hz"):
                np.testing.assert_array_equal(a[field], b[field])
        if bindings[f"{cell}/A-matched"]["qualification"]["prior"] != bindings[f"{cell}/B-linear"]["qualification"]["prior"]:
            raise ValueError("Inconsistent priors across methods")
    return targets, chains, bindings


def register(cfg, chains, bindings, matrix):
    rng = np.random.default_rng(cfg["seed"])
    low, high = np.asarray(matrix["prior"]["bounds_code"]).T
    width = high - low
    labels = matrix["prior"]["parameter_order"]
    quant = cfg["points_per_stratum"]
    points = {}

    def add(cell, name, theta, **extra):
        if not np.isfinite(theta).all() or (theta < low).any() or (theta > high).any():
            raise ValueError(f"Invalid registered point: {cell}/{name}")
        points[cell][name] = dict(theta=theta.tolist(), **extra)

    def samples(cell, name, flat, ids, source):
        for k, i in enumerate(ids):
            add(cell, f"{name}/{k:02}", flat[i], source=source, retained_flat_index=int(i))

    for cell in cfg["chains"]:
        points[cell] = {}
        flat = {method: chains[f"{cell}/{method}"].reshape(-1, 10)
                for method in cfg["chains"][cell]}
        for k, x in flat.items():
            q = (x - low) / width
            middle = np.median(q, axis=0)
            scale = np.subtract(*np.quantile(q, [.75, .25], axis=0))
            z = (q - middle) / np.maximum(scale, 1e-12)
            radius = np.linalg.norm(z, axis=1)
            order = np.argsort(radius, kind="stable")
            for stratum, candidates in (
                ("central", order[:len(x) * cfg["central_radius_percentile"] // 100]),
                ("radial-tail", order[len(x) * cfg["tail_radius_percentile"] // 100:]),
            ):
                _, distinct = np.unique(x[candidates], axis=0, return_index=True)
                selected = rng.choice(candidates[np.sort(distinct)], quant, replace=False)
                samples(cell, f"{k}/{stratum}", x, selected, k)
            for i, label in enumerate(labels):
                samples(cell, f"{k}/boundary/{label}", x, [q[:, i].argmin(), q[:, i].argmax()], k)
            bins = np.digitize(x[:, 9], cfg["peak_cuts"])
            medoids = {}
            for band in range(len(cfg["peak_cuts"]) + 1):
                ids = np.flatnonzero(bins == band)
                if not ids.size:
                    continue
                zband = z[ids]
                medoids[band] = ids[np.argmin(np.linalg.norm(zband - np.median(zband, axis=0), axis=1))]
                _, distinct = np.unique(x[ids], axis=0, return_index=True)
                samples(cell, f"{k}/peak-band/{band}", x,
                        rng.choice(ids[np.sort(distinct)], min(quant, len(distinct)), replace=False), k)
            for i, j in zip(sorted(medoids), sorted(medoids)[1:]):
                for f in cfg["bridge_fractions"]:
                    add(cell, f"{k}/peak-bridge/{i}-{j}/{f}", (1-f)*x[medoids[i]] + f*x[medoids[j]],
                        endpoint_indices=[int(medoids[i]), int(medoids[j])], source=k)

        centers = {k: np.median(x, axis=0) for k, x in flat.items()}
        for f in [0., *cfg["bridge_fractions"], 1.]:
            add(cell, f"between-method-centers/{f}", (1-f)*centers["A-matched"]+f*centers["B-linear"])

        # Average within-chain-method covariance in prior-scaled coordinates.
        # Each conditional linear direction contains all ten coefficients.
        cov = np.mean([np.cov(((x-low)/width).T) for x in flat.values()], axis=0)
        for method, anchor in centers.items():
            for i, label in enumerate(labels):
                direction = cov[:, i] / np.sqrt(cov[i, i])
                direction *= min(1., cfg["scan_max_prior_fraction"]/max(abs(direction)))
                for t in cfg["axis_scan_coordinates"]:
                    step = width * direction * t
                    room = np.where(step > 0, high-anchor, anchor-low)
                    mask = step != 0
                    factor = min(1., float(np.min(.999 * room[mask]/abs(step[mask])))) if mask.any() else 1.
                    add(cell, f"{method}/joint-direction/{label}/{t}", anchor + step*factor,
                        direction_in_prior_units=direction.tolist(), realized_coordinate=t*factor)
    return dict(config_sha256=digest(CONFIG), script_sha256=digest(HERE), seed=cfg["seed"],
                chain_bindings=bindings, points=points)


def bind_target(targets, binding, cell, method):
    spec = binding["qualification"]
    actual, ref, likelihood, _, model = P["bind"](targets / "observation", spec["run"]["id"], cell, method,
                                                    spec["generation_sha256"], spec["weight_index"])
    if actual != spec:
        raise ValueError(f"Current numerical target differs from registered {cell}/{method}")
    return ref, likelihood, model


def lc1(registered, targets, matrix, output):
    limit = matrix["acceptance"]["fast_parameter_pair_error_nat_max"]
    inherited = read(ROOT / matrix["sources"]["solver"]["path"])["gates"]
    terminal_limit = inherited["physical_terminal_pair_sensitivity_max_abs_nat_lt"]
    strict_limit = inherited["strict_pair_max_abs_nat_lt"]
    result = dict(probes_sha256=digest(output / "probes.json"), threshold_nat=limit,
                  p5_terminal_threshold_nat_strict=terminal_limit,
                  p5_mid_vs_tight_threshold_nat_strict=strict_limit,
                  versions={k: version(k) for k in ("numpy", "scipy", "jax", "jaxlib")}, targets={})
    for cell in sorted(registered["points"]):
        _, _, target = bind_target(targets, registered["chain_bindings"][f"{cell}/B-linear"], cell, "B-linear")
        middle = replace(target.fast, **matrix["solver"]["strict"])
        earlier = replace(target.tight, terminal_time=matrix["solver"]["terminal_sensitivity_time"])
        solvers = dict(production=target.fast, strict=middle, strict_comparison=target.tight, earlier=earlier)
        metrics = dict(settings={k: vars(v) for k,v in solvers.items()}, rows={})
        memo = {}
        for name, point in registered["points"][cell].items():
            t = tuple(point["theta"])
            if t not in memo:
                values = {}
                for label, settings in solvers.items():
                    start = perf_counter()
                    try:
                        a = target.evaluate(np.asarray(t), settings)
                        values[label] = dict(log_a=a.log_g, log_b=a.log_b, log_r=a.log_r, nfe=a.nfe)
                    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as error:
                        values[label] = dict(failure=f"{type(error).__name__}: {error}")
                    values[label]["elapsed_seconds"] = perf_counter()-start
                memo[t] = values
            metrics["rows"][name] = memo[t]
        failures = [name for name, t in metrics["rows"].items() if any("failure" in v for v in t.values())]
        good = {name: t for name, t in metrics["rows"].items() if name not in failures}
        comparisons = {"production_vs_tight": ("production", "strict_comparison", limit, False),
                       "strict_vs_tight": ("strict", "strict_comparison", strict_limit, True),
                       "terminal_095_vs_1": ("earlier", "strict_comparison", terminal_limit, True)}
        metrics.update(failed_probe_ids=failures, unique_points=len(memo), registered_count=len(metrics["rows"]),
                       comparisons={}, direction_max_error_nat={})
        for label,(a,b,threshold,exclusive) in comparisons.items():
            errors = {k:t[a]["log_r"]-t[b]["log_r"] for k,t in good.items()}
            if errors:
                imin, imax = min(errors, key=errors.get), max(errors, key=errors.get)
                span = errors[imax]-errors[imin]
                metrics["comparisons"][label] = dict(errors_nat=errors, min_id=imin, max_id=imax,
                    pair_error_nat=span, passed=not failures and (span < threshold if exclusive else span <= threshold))
            else:
                metrics["comparisons"][label] = dict(passed=False)
        e = metrics["comparisons"]["production_vs_tight"].get("errors_nat", {})
        for method in ("A-matched", "B-linear"):
            for parameter in matrix["prior"]["parameter_order"]:
                stem = f"{method}/joint-direction/{parameter}/"
                vals = [v for k, v in e.items() if k.startswith(stem)]
                metrics["direction_max_error_nat"][f"{method}/{parameter}"] = float(np.ptp(vals)) if vals else None
        metrics["nfe"] = {label: dict(minimum=min(row[label]["nfe"] for row in good.values()),
                                    median=float(np.median([row[label]["nfe"] for row in good.values()])),
                                    maximum=max(row[label]["nfe"] for row in good.values()))
                          for label in solvers} if good else {}
        metrics["passed"] = all(c["passed"] for c in metrics["comparisons"].values())
        print(cell, {k: v.get("pair_error_nat") for k,v in metrics["comparisons"].items()},
              "failures",len(failures),"passed",metrics["passed"],flush=True)
        result["targets"][cell] = metrics
        write_receipt(output / "lc1.json", result)
    result["passed"] = all(v["passed"] for v in result["targets"].values())
    write_receipt(output / "lc1.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "lc1", "lc4"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = read(CONFIG)
    targets, chains, bindings = archive(cfg)
    _, matrix, frequency, _ = P["registry"]()
    out = args.output
    if args.stage == "register":
        out.mkdir(parents=True, exist_ok=True)
        path = out / "probes.json"
        values = register(cfg, chains, bindings, matrix)
        with path.open("x") as stream:
            json.dump(values, stream, indent=2, allow_nan=False)
            stream.write("\n")
        print({k: len(v) for k,v in values["points"].items()}, flush=True)
        return
    registered = read(out / "probes.json")
    if (registered["config_sha256"] != digest(CONFIG) or registered["script_sha256"] != digest(HERE)
            or registered["chain_bindings"] != bindings):
        raise ValueError("Frozen probe inputs changed")
    if args.stage == "lc1":
        lc1(registered, targets, matrix, out)
    else:
        module = runpy.run_path(str(HERE.with_name("analyze-tdcii-p66-lc4.py")))
        module["lc4"](cfg, registered, targets, chains, matrix, frequency, out, bind_target)


if __name__ == "__main__":
    main()
