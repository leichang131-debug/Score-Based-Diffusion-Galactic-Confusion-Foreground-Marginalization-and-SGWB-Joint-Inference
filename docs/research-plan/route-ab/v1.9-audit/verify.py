"""Verify the post-hoc audit at 2ae542b7 without training or running a sampler."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


HERE = Path(__file__).resolve().parent
BASE = Path("results/research/route-b")
CHUNKS = Path("runs/research/route-b/tdcii-lc58-confirmation/chunks")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def match(actual, expected, name):
    if isinstance(expected, dict):
        verify(actual.keys() == expected.keys(), f"{name}: keys differ")
        for key, value in expected.items():
            match(actual[key], value, name + "/" + key)
    elif isinstance(expected, list):
        verify(len(actual) == len(expected), f"{name}: length")
        for i, value in enumerate(expected):
            match(actual[i], value, f"{name}/{i}")
    elif isinstance(expected, float):
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-8,
                                   equal_nan=False, err_msg=name)
    else:
        verify(actual == expected, f"{name}: {actual} vs {expected}")


def replay(script, output, archive_only=False):
    cmd = [sys.executable, "-B", str(HERE / script)]
    if archive_only:
        cmd.append("--archive-only")
    actual = json.loads(subprocess.check_output(cmd))
    expected = read(HERE / output)
    if archive_only and output == "pilot.json":
        for field in ("fisher_at_injection", "P_chain4_replay"):
            del expected[field]
        for law in "GP":
            for field in ("conditional_correction_range", "conditional_seed_max_abs_diff",
                          "unique_retained_states"):
                del expected[law][field]
    if archive_only and output == "nll.json":
        expected["lc58_log_gain"] = "Not evaluated. Full LC3 raw chunks required."
    if archive_only and output == "compare.json":
        for field in ("comparisons", "G", "P"):
            del expected[field]
    match(actual, expected, output)
    print("PASS", *cmd[2:], flush=True)


def check_inputs(local):
    manifest = read(HERE / "manifest.json")
    for path, value in manifest["sha256"].items():
        verify(sha(Path(path)) == value, path)
    if local:
        receipts = read(BASE / "p66-tdcii-lc58-lc3/custody.json")["bindings"]["chunk_receipts"]
        verify(len(receipts) == 40 and set(receipts) ==
               {p.parent.name for p in CHUNKS.glob("*/data.npz")}, "LC3 chunk set")
        for key, value in receipts.items():
            path = CHUNKS / key / "receipt.json"
            verify(sha(path) == value, key)
            verify(sha(CHUNKS / key / "data.npz") == read(path)["data_sha256"], key)
    print("PASS input hashes", len(manifest["sha256"]), "local chunks", 40 if local else 0)


def check_stored():
    # These checks include published summaries even when raw local data are absent.
    hand = read(BASE / "p66-tdcii-lc59-g-retry/handoff.json")
    verify(hand["paired_pilot_passed"] and hand["p66_long_chains_paused"] and
           not hand["formal_chain_started"], "handoff at audit snapshot")
    pilot = read(HERE / "pilot.json")
    with np.load(BASE / "p66-tdcii-lc59/P/continuous/checkpoint.npz") as chain:
        accepted = chain["actions"][3] == 2
        local = chain["local"][3].astype(bool)
        last = np.flatnonzero(accepted & ~local)[-1] + 1
        late = chain["draws"][3, last:]
    tail = pilot["P_chain4_replay"]
    verify(last == tail["last_accepted_global_step"] == 443 and
           len(late) == tail["trailing_steps"] == 581, "P4 tail")
    np.testing.assert_allclose(np.median(late, axis=0), tail["trailing_medians"])
    outside = (late < pilot["train_min"]) | (late > pilot["train_max"])
    np.testing.assert_allclose(outside.mean(0), tail["trailing_fraction_outside"])
    for branch, mask in [("global", ~local), ("local", local)]:
        row = tail["trailing_attempts"][branch]
        verify(mask[last:].sum() == row["attempts"] and
               (accepted & mask)[last:].sum() == row["accepted"][1], "P4 " + branch)
    compare = read(HERE / "compare.json")
    gain = read(HERE / "nll.json")["lc58_log_gain"]["by_law"]
    for law in "GP":
        cell = compare[law]
        x = np.asarray(cell["by_center"])
        np.testing.assert_allclose(x.mean(0), cell["mean"], atol=1e-10)
        np.testing.assert_allclose(x[:, 1] + x[:, 2], x[:, 4], atol=1e-10)
        np.testing.assert_allclose(x[:, 0] + x[:, 4], x[:, 5], atol=1e-10)
        np.testing.assert_allclose(x[:, 2:4], gain[law]["mean_by_center"], atol=1e-10)
        np.testing.assert_allclose(cell["se"][2:4], gain[law]["fixed_equal_center_MCSE"])
        verify(cell["n"] == gain[law]["n_by_center"], "LC3 counts")
    print("PASS stored P4 trace and log-density decomposition")


def rows(root, name):
    with (root / ("physical-" + name + ".tsv")).open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def check_tables():
    info = read(HERE / "physical-sources.json")
    verify(info["guarded"] == 218547 and sum(info["per_group"]) ==
           info["contributing_union"] == 126308 and info["bins"] == [87, 88, 284, 285, 481],
           "source counts")
    limits = read(HERE / "nll.json")["lc58_physical_cumulant_limits"]
    modes = rows(HERE, "modes")
    summary = rows(HERE, "summary")
    mixed = rows(HERE, "mixed")
    fisher = rows(HERE, "fisher")
    verify([len(x) for x in (modes, summary, mixed, fisher)] == [480, 8, 7080, 12],
           "physical table sizes")
    for i in range(4):
        center = str(i)
        lim = limits[center]
        for k, seed in enumerate(("261267571", "261267572")):
            def selected(table):
                return [r for r in table if r["center"] == center and r["seed"] == seed]
            sub = selected(modes)
            verify([int(r["mode_one_based"]) for r in sub] == list(range(1, 61)) and
                   [r["active"] for r in sub] == ["True"]*8 + ["False"]*52, "modes")
            p, b, g, err_b, err_g, frac = np.array([[float(r[key]) for r in sub] for key in
                ("P_k4", "B_k4", "G_k4", "abs_error_B", "abs_error_G", "DWD_variance_fraction")])
            verify(np.all(p <= 0) and np.all(b <= 0) and not g.any() and not b[8:].any(),
                   "mode signs")
            np.testing.assert_allclose(err_b, abs(b-p))
            np.testing.assert_allclose(err_g, abs(p))
            np.testing.assert_allclose(frac[:8], lim["foreground_fraction"])
            np.testing.assert_allclose(abs(b[:8]), lim["model_absolute_kappa4"][k])
            verify(np.all(abs(p[:8]) <= np.asarray(lim["absolute_kappa4_upper_band"])+1e-12),
                   "physical upper bound")
            stat, = selected(summary)
            for n in (8, 60):
                for name, values in [("error_B", err_b), ("error_G", err_g)]:
                    np.testing.assert_allclose(np.linalg.norm(values[:n]), float(stat[name+str(n)]))
        xy = [r for r in mixed if r["center"] == center]
        verify({(int(r["axis1"]), int(r["axis2"])) for r in xy} ==
               {(a, b) for a in range(1, 61) for b in range(a+1, 61)} and
               all(float(r["P_k4_iijj"]) <= 0 and float(r["B_k4_iijj"]) ==
                   float(r["G_k4_iijj"]) == 0 for r in xy), "mixed cumulants")
    for row in fisher:
        s = json.loads(row["sqrt_F_eigenvalues"])
        np.testing.assert_allclose(float(row["condition_F"]), (s[0]/s[-1])**2)
    print("PASS stored physical tables and model cumulants")


def physical(python):
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([python, "-B", str(HERE / "tdcii-review-physical.py"), "--out", tmp],
                       check=True, env={**os.environ, "PYTHONPATH": os.environ.get(
                           "TRIANGLE_PYTHONPATH", "src:scripts/research/route-a:external/triangle-simulator")})
        match(read(Path(tmp) / "physical-sources.json"), read(HERE / "physical-sources.json"),
              "sources")
        for name in ("summary", "modes", "mixed", "fisher"):
            for a, b in zip(rows(Path(tmp), name), rows(HERE, name), strict=True):
                verify(a.keys() == b.keys(), name)
                for field, expected in b.items():
                    if a[field] == expected:
                        continue
                    x, y = json.loads(a[field]), json.loads(expected)
                    if field in ("weakest_eigenvector", "next_weakest") and np.dot(x, y) < 0:
                        x = (-np.asarray(x)).tolist()
                    match(x, y, name + "/" + field)
    print("PASS per-source physical replay")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true", help="Require archived LC5.8 raw files")
    parser.add_argument("--triangle-python", help="Also rerun the DWD source calculation")
    args = parser.parse_args()
    verify(__debug__ and not os.environ.get("PYTHONOPTIMIZE"), "Do not disable assertions")
    verify(not args.triangle_python or args.local, "Use --local with --triangle-python")
    verify((Path.cwd() / "docs/research-plan/route-ab/v1.9-audit").resolve() == HERE,
           "Run in the repository root")
    check_inputs(args.local)
    check_stored()
    check_tables()
    replay("recheck.py", "results.json")
    replay("kl.py", "kl.json")
    replay("tdcii-review-nll.py", "nll.json", not args.local)
    replay("tdcii-review-pilot.py", "pilot.json", not args.local)
    replay("compare.py", "compare.json", not args.local)
    if args.triangle_python:
        physical(args.triangle_python)
    else:
        print("SKIP per-source physical replay (requires --local --triangle-python)")
    if not args.local:
        print("SKIP raw LC3 gains, LC1 probe replay and counterfactual actions (requires --local)")
