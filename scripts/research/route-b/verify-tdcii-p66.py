#!/usr/bin/env python3
"""Replay P6.6 generation and audit inference isolation and Gaussian probe controls."""
import argparse
import copy
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import logit

from sgwb_diffusion.likelihoods.tdcii_correlated import load_tdcii_correlated

P = runpy.run_path(str(Path(__file__).with_name("prepare-tdcii-p66.py")))
ROOT, S = P["ROOT"], P["S"]


def rejected(check):
    try:
        check()
    except ValueError:
        return True
    raise AssertionError("Invalid input was accepted")


def max_relative(a, b):
    return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(a))), np.finfo(float).tiny))


def verify(args):
    cfg, plan, frequencies, reg = P["registry"]()
    primary, replay = [json.loads((p / "generation.json").read_bytes()) for p in (args.primary, args.replay)]
    rows = [x for x in reg["observations"] if x["role"] == "gp_development"]
    valid = rows[cfg["order"][0]]
    assert primary["stream_keys"] == replay["stream_keys"] == valid["stream_keys"]
    assert primary["realization_id"] == replay["realization_id"] == valid["id"]
    assert primary["stream_keys"] != rows[0]["stream_keys"]
    pairs = {}
    for folder, manifest in [(args.primary, primary), (args.replay, replay)]:
        expected = [x for x in reg["posterior_runs"] if x["id"] == valid["id"]]
        assert [x["run"] for x in manifest["bundles"]] == expected
        assert manifest["truth_is_separate"] and not manifest["p5_locked_read"]
        assert {p.name for p in folder.iterdir()} == {"generation.json"} | {x["archive"] for x in manifest["bundles"]}
        observations = {}
        for x in manifest["bundles"]:
            run = x["run"]
            fft = S["read_fft_bundle"](folder / x["archive"], x["sha256"], run, frequencies,
                                       plan["observation"]["shape"])
            previous = observations.setdefault(run["cell"], fft)
            np.testing.assert_array_equal(previous, fft)
        pairs[folder] = observations
    limit = plan["acceptance"]["component_closure_relative_max"]
    relative = {law: max_relative(pairs[args.primary][law], pairs[args.replay][law]) for law in ("G", "P")}
    assert max(relative.values()) <= limit
    for folder, evaluation, manifest in [(args.primary,args.evaluation,primary),
                                         (args.replay,args.replay_evaluation,replay)]:
        assert S["digest"](evaluation) == manifest["evaluation_sha256"]
        with np.load(evaluation, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["theta"], plan["fixed_registered_points"][valid["index"]])
            shared = sum(data[k] for k in ("ACC", "AST", "SW", "OMS"))
            for i, law in enumerate(("G", "P")):
                np.testing.assert_array_equal(pairs[folder][law], shared + data["foreground"][i, 0])
            difference = pairs[folder]["P"] - pairs[folder]["G"]
            closure = np.max(np.abs(difference - (data["foreground"][1, 0] - data["foreground"][0, 0])))
            assert closure / max(np.max(abs(x)) for x in pairs[folder].values()) <= limit

    shape = plan["observation"]["shape"]
    item = primary["bundles"][0]
    run, path = item["run"], args.primary / item["archive"]
    fft = pairs[args.primary][run["cell"]]
    read = S["read_fft_bundle"]
    negatives = {"sha256": rejected(lambda: read(path, "0"*64, run, frequencies, shape)),
                 "frequency": rejected(lambda: read(path, item["sha256"], run, frequencies + 1e-6, shape)),
                 "run_token": rejected(lambda: read(path, item["sha256"], primary["bundles"][1]["run"], frequencies, shape))}
    with TemporaryDirectory() as temp:
        temp = Path(temp)
        contaminated = temp / "contaminated.npz"
        from sgwb_diffusion.data.tdcii_p6_contract import content_id
        np.savez(contaminated, fft_xyz=fft, frequency_hz=frequencies, run_token=np.array(content_id(run)), theta=np.zeros(10))
        negatives["truth_field"] = rejected(lambda: read(contaminated,S["digest"](contaminated),run,frequencies,shape))
        wrong = copy.deepcopy(plan["models"]["B-linear"][0])
        wrong["path"] = plan["models"]["Hybrid"][0]["path"]
        negatives["weight_identity"] = rejected(lambda: S["verify_file"](ROOT, wrong))
    generation_sha = S["digest"](args.primary / "generation.json")
    negatives["generation_sha"] = rejected(lambda: P["bind"](args.primary, valid["id"], "G", "A-matched", "0"*64))

    reports = {}
    for x in primary["bundles"]:
        row = x["run"]
        name = f"{row['cell']}-{row['method']}"
        report = args.targets / f"{name}.json"
        d = json.loads(report.read_bytes())
        if not d["qualified"]:
            raise ValueError(f"{name} did not qualify")
        posterior = P["load_posterior"](report, args.primary)
        low, high = np.array(plan["prior"]["bounds_code"]).T
        z = logit((np.array(d["probes"]["center"]["theta"]) - low) / (high - low))
        log_prior_jac = (np.log(high-low) - np.logaddexp(0,z) - np.logaddexp(0,-z)).sum() - np.log(high-low).sum()
        np.testing.assert_allclose(posterior(z), d["probes"]["center"]["log_likelihood"] + log_prior_jac,
                                   atol=1e-7, rtol=0)
        assert posterior(np.full(10, 1000.0)) == -np.inf
        reports[name] = S["digest"](report)

    ra = ROOT / "results/research/route-a/p3-tdcii-correlated"
    cache = ra / "finite-window-cache.npz"
    cache_sha = "ea9c3d1462bb88e0e96896b99dbcc9de996794e5a565b85944a214a0408c060a"
    matrix = ROOT / "configs/research/route-a/tdcii-p3-experiment-matrix.json"
    fixture, _ = P["reference_inputs"]()
    correlated = {}
    for law, experiment in [("G", "E5"), ("P", "E6")]:
        _, modes = load_tdcii_correlated(matrix, fixture, cache, experiment,
                                       expected_cache_sha256=cache_sha, observation=pairs[args.primary][law])
        assert all(m.covariance(np.mean(plan["prior"]["bounds_code"],axis=1)).shape == (60,60) for m in modes.values())
        correlated[law] = {name: {mode: float(m.loglike(t)) for mode,m in modes.items()}
                           for name,t in P["probes"](np.array(plan["prior"]["bounds_code"]),cfg).items()}
        assert all(np.isfinite(list(v.values())).all() for v in correlated[law].values())
    S["write"](args.output, dict(qualified=True, observation=valid["id"], generation_sha256=generation_sha,
                               relative_replay_error=relative, closure=primary["pair_closure_relative"],
                               fft_shape=shape, fft_dtype="complex128", frequency_dtype="float64",
                               fft_units=plan["observation"]["representation"], negative_controls=negatives,
                               target_reports=reports, correlated_dimension=60, correlated_cache_sha256=cache_sha,
                               correlated=correlated))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("primary", "replay", "evaluation", "replay-evaluation", "targets", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    verify(parser.parse_args())
