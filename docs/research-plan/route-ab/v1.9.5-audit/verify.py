"""Recompute the v1.9.5 engineering evidence from disclosed archives. No new draws."""
import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
from scipy.special import expit

from benchmark import (CONFIGS, RESULTS, ROOT, checked, compare, field, fused_cases,
                       head, load_models, test_cases)

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def equal(actual, expected, label):
    if isinstance(expected, dict):
        require(actual.keys() == expected.keys(), label + " fields changed")
        for name in expected:
            equal(actual[name], expected[name], label + "." + name)
    elif isinstance(expected, list):
        for j, (a, b) in enumerate(zip(actual, expected, strict=True)):
            equal(a, b, f"{label}[{j}]")
    elif isinstance(expected, (str, int)):
        require(actual == expected, label)
    else:
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-13,
                                   equal_nan=False, err_msg=label)


def audit_chains():
    root = RESULTS / "v193-step0607"
    sha = {line.split()[1]: line.split()[0] for line in (root / "SHA256SUMS").read_text().splitlines()}
    spec = read(CONFIGS / "v193-step0607/protocol.json")["physical"]
    bounds = np.array(read(ROOT / spec["target_config"])["prior_bounds"])
    trace = read(HERE / "trace.json")

    def physical(z):
        return bounds[:, 0] + expit(z) * np.ptp(bounds, axis=1)

    totals = {}
    for method in ("direct", "delayed"):
        counts = np.zeros(3, dtype=int)
        for law in ("G", "P"):
            name = f"physical/formal/{law}/{method}/step-12288.npz"
            with np.load(checked(root / name, sha[name])) as f:
                x, y = f["eta"], f["proposal_eta"]
                accepted, full = f["accepted"], f["stage_one"]
                require(x.shape == y.shape == (4, 12288, 10), name)
                before = np.concatenate([f["starts"][:, None, :], x[:, :-1]], axis=1)
                require(np.array_equal(x, np.where(accepted[..., None], y, before)), name)
                require(np.array_equal(full, np.isfinite(f["proposal_target"])), name)
                require(not np.any(accepted & ~full), name)
                nchange = np.count_nonzero(y[..., [7, 9]] != before[..., [7, 9]], axis=-1)
                hit = np.all(physical(before)[..., 6:] == physical(y)[..., 6:], axis=-1)
                require(np.array_equal(hit, nchange == 0), name)
                require(np.array_equal(hit, np.isin(f["branch"], [3, 6])), name)
            a, b, c = bins = np.bincount(nchange[full], minlength=3)
            counts += bins
            z = physical(x[:, 256:]).reshape(-1, 10)
            record = dict(sha=sha[name], attempts=full.size, full_evals=full.sum(),
                          neither_changed=a, one_changed=b, both_changed=c,
                          hits_among_proposals=hit.sum(), accepted=accepted.sum(),
                          post_eps_ast_corr=np.corrcoef(z[:, 6:8].T)[0, 1],
                          post_fp_sw_corr=np.corrcoef(z[:, 8:].T)[0, 1],
                          hit_share=a/full.sum(), split_proj_per_evaluation=(2*c+b)/full.sum())
            equal(record, trace[method + "_" + law], name)
        a, b, c = counts.tolist()
        n, h = a+b+c, a/(a+b+c)
        equal(dict(evaluations=n, hits=a, hit_rate=h, naive_projection_count=2*c+b,
                   break_even_hit_only_if_unequal_slow_cost="c_miss < (c_ref-h*c_hit)/(1-h)",
                   ideal_if_misses_cost_old_direct=1/(1-h+h*.758609/10.999463)),
              trace[method + "_pooled"], method)
        totals[method] = counts.tolist()
    return totals


def audit_curvature():
    archive = RESULTS / "v193-step062/solver-witness.npz"
    with np.load(archive) as f:
        c = f["f395-0__dense__relative_cholesky"][:, :64]
        u = f["f395-0__dense__relative_lu"][:, :64]
        hann = f["f395-0__hann_exact__logpdf"]
        lo, hi = f["near"].transpose(2, 0, 1)
        steps = f["steps"]
        theta = f["theta"][:26]
    prior = field(RESULTS / "p66-tdcii-lc54/curvature.npz", "full_stable_reference")

    def curve(x):
        return ((x[hi]-x[0]) + (x[lo]-x[0])) / steps[None, :, None]**2

    scale = np.maximum(1., abs(curve(c)))
    floor = (abs(curve(u-c)) + abs(curve(prior-prior[0]-c))) / scale

    def measure(values):
        require(values.shape == (30, 66) and np.isfinite(values).all(), "curve input")
        raw = abs(curve(values[:26, :64]-values[0, :64]-c)) / scale
        i = np.unravel_index((raw+floor).argmax(), raw.shape)
        return dict(combined_max=(raw+floor).max(), raw_max=raw.max(),
                    argmax=list(i), raw_at_max=raw[i], ref_at_max=floor[i])

    report = dict(reference_curvature_max=floor.max(),
                  archived_full_rank_Hann_for_comparison=measure(hann))
    with np.load(HERE / "curvature-inputs.npz") as old:
        for method in ("hybrid", "stable", "split"):
            require(sorted(old[method + "_order"]) == list(range(30)), method)
            report[method] = measure(old[method])
            report[method]["median_s"] = median(old[method + "_seconds"])
            require(report[method]["combined_max"] > .01, method + " changed verdict")
        hits = np.flatnonzero((theta[:, [7, 9]] == theta[0, [7, 9]]).all(axis=1))
        require(np.array_equal(hits, old["pilot_cached_ids"]), "pilot fixed shapes")
        require(np.array_equal(old["pilot_direct_ids"], [0, 21, 25]), "pilot direct")
        report["cache_fixed_shape"] = dict(median_s=median(old["pilot_cached_s"]),
                                           direct_median_s=median(old["pilot_direct_s"]),
                                           setup_s=old["pilot_setup_s"].item())
    equal(report, read(HERE / "curvature.json"), "curvature")
    return float(report["split"]["combined_max"])


def check_repeat():
    # The two archived runs on this host used the same FP64 stack.
    # Wall-clock values may differ. Other platforms need their own numerical tests.
    times = {"eval_D_s", "B_two_heads_extra_s", "cache_total_D_s", "rebuild_s", "direct_D_s",
             "projection_s", "total_d_s", "extra_two_B_s", "setup_s"}

    def without_times(entry):
        if isinstance(entry, dict):
            return {k: without_times(v) for k, v in entry.items() if k not in times}
        if isinstance(entry, list):
            return [without_times(v) for v in entry]
        return entry

    for name in ("matched", "fused"):
        first = read(HERE / f"{name}.json")
        second = read(HERE / f"{name}-repeat.json")
        require(without_times(first) == without_times(second), name + " repeat")
    return audit_points(HERE, suffix="-repeat")


def audit_points(folder, suffix=""):
    m = read(folder / f"matched{suffix}.json")
    fused = read(folder / f"fused{suffix}.json")
    f = fused["cases"]
    nets = load_models()
    require(fused["setup_s"] > 0, "setup time")
    with np.load(folder / "whitened.npz") as data:
        white = dict(data)
    for row, (tag, pt) in zip(m, test_cases(), strict=True):
        require(tag == row["tag"] and np.array_equal(pt, row["theta"]), tag)
        equal(row["cache_total_D_s"], row["rebuild_s"]+row["eval_D_s"], tag)
        stale = head(nets, pt, white["original_cache"])
        equal(stale, row["head_at_input_with_original_whitening"], tag + " stale control")
        for key in ("cache", "reference"):
            item = row["cached_values" if key == "cache" else "reference_values"]
            z = white[tag + "_" + key]
            require(z.shape == (2, 4740) and np.isfinite(z).all(), tag)
            quad = np.sum(z**2, axis=1)
            ll = -.5*(4740*np.log(2*np.pi) + item["logdet"] + quad) + 1580*np.log(6.)
            rho = head(nets, pt, z)
            equal(quad, item["quad"], tag + " quad")
            np.testing.assert_allclose(ll, item["D"], rtol=0., atol=1e-9)
            equal(rho, item["rho"], tag + " head")
            np.testing.assert_allclose(ll+rho, item["B"], rtol=0., atol=1e-9)
        equal(abs(stale-row["cached_values"]["rho"]).max(), row["max_stale_z_error_nat"], tag)
        err = compare(row["cached_values"], row["reference_values"])
        err["white"] = abs(white[tag+"_cache"] - white[tag+"_reference"]).max()
        equal(err, row["match_after_rebuild" if tag == "return" else "max_abs_fast_vs_direct"], tag)
    require(m[-1]["cached_values"] == m[1]["cached_values"], "split restore")
    require(np.array_equal(white["return_cache"], white["all_eight_cache"]), "restore z")
    slot = None
    for row, (tag, pt, commit, idx) in zip(f, fused_cases(), strict=True):
        require(tag == row["tag"] and np.array_equal(pt, row["theta"]), tag)
        key = pt[6:].tobytes()
        require(row["hit"] == (key == slot) and row["commit"] == commit, tag)
        item = row["result"]
        ll = -.5*(4740*np.log(2*np.pi) + item["logdet"] + np.array(item["quad"])) + 1580*np.log(6.)
        np.testing.assert_allclose(ll, item["D"], rtol=0., atol=1e-9)
        np.testing.assert_allclose(np.add(item["D"], item["rho"]), item["B"], atol=0., rtol=0.)
        if idx is not None:
            equal(compare(item, m[idx]["reference_values"]), row["max_abs_vs_direct"], tag)
        if tag in ("reject_then_return", "restore"):
            require(item == f[1]["result"] and not any(row["max_abs_vs_hit_origin"].values()), tag)
        if commit:
            slot = key
    return m, f


def summary(counts, m, f):
    hit, miss = [median(row["total_d_s"] for row in f if row["hit"] == flag)
                 for flag in (True, False)]
    base = median(row["direct_D_s"] for row in m[:4])
    costs = {}
    for method, (a, b, c) in counts.items():
        n = a+b+c
        h = a/n
        costs[method] = dict(full_calls=n, hits=a, one_change=b, both_change=c, hit_rate=h,
                             split_matrices=b+2*c, merged_matrices=b+c,
                             projection_work_ratio_before_after=n/(b+c),
                             D_only_if_miss_same_as_baseline=base/(h*hit+(1-h)*base),
                             D_only_using_measured_miss=base/(h*hit+(1-h)*miss),
                             D_only_hit_fraction_needed_for_2x_assuming_no_miss_saving=.5/(1-hit/base))
    scenarios = []
    for t, k in ((.25, 8), (.10, 16), (.05, 8)):
        serial = 30*4*(1024 + 3*12288)*t/86400
        ensemble = 450*8*4*12288*t/(k*86400)
        scenarios.append(dict(effective_s=t, parallel_groups=k, representative_days=serial,
                              ensemble_days=ensemble, combined_days=serial+ensemble))
    return dict(engineering_only=True, commit="1a29e95dae27", counts=costs,
                direct_s_4_points=base, merged_hit_s_3_calls=hit, merged_miss_s_3_calls=miss,
                same_point_hot_ratio=m[1]["direct_D_s"]/m[1]["cache_total_D_s"],
                stale_z_negative_control_nat=m[1]["max_stale_z_error_nat"],
                max_B_merged_vs_direct_nat=max(row["max_abs_vs_direct"]["B"] for row in f
                                              if "max_abs_vs_direct" in row),
                illustrations_only=scenarios)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, help="Additional benchmark output to summarize")
    args = parser.parse_args()
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        fingerprint, filename = line.split()
        checked(HERE / filename, fingerprint)
    curves = audit_curvature()
    counts = audit_chains()
    report = summary(counts, *audit_points(HERE))
    equal(report, read(HERE / "summary.json"), "summary")
    equal(summary(counts, *check_repeat()), read(HERE / "summary-repeat.json"), "repeat")
    print("Verified archived diagnostics only. Split curvature", curves, "exceeds 0.01.")
    if args.replay:
        report = summary(counts, *audit_points(args.replay))
    print(json.dumps(report, indent=2, allow_nan=False))
