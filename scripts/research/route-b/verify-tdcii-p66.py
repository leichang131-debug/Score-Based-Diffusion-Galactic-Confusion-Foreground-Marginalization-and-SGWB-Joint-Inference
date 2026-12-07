#!/usr/bin/env python3
"""Replay P6.6 generation and audit inference isolation and Gaussian probe controls."""
import argparse
import copy
import json
from pathlib import Path
import runpy
import subprocess
import sys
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
    valid, = [rows[i] for i in cfg["order"] if rows[i]["id"] == args.observation_id]
    assert primary["stream_keys"] == replay["stream_keys"] == valid["stream_keys"]
    assert primary["realization_id"] == replay["realization_id"] == valid["id"]
    assert all(primary["stream_keys"] != other["stream_keys"] for other in rows if other != valid)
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

    manifest = json.loads(args.admission.read_bytes())
    if manifest["generation_sha256"] != generation_sha:
        raise ValueError("Admission manifest does not match observation")
    jobs = {f"{x['run']['cell']}-{x['run']['method']}": x["run"] for x in primary["bundles"]}
    for cell in ("G", "P"):
        jobs[f"{cell}-B-linear-seed2"] = jobs[f"{cell}-B-linear"]
    if set(jobs) != set(manifest["receipt_sha256"]):
        raise ValueError("Missing or extra qualification receipts")
    reports, directional = {}, {}
    for name, row in jobs.items():
        report = args.targets / f"{name}.json"
        d = json.loads(report.read_bytes())
        if not d["qualified"]:
            raise ValueError(f"{name} did not qualify")
        assert d["contract"]["run"] == row
        assert d["contract"]["weight_index"] == int(name.endswith("-seed2"))
        posterior = P["load_posterior"](report, args.primary, expected_sha256=manifest["receipt_sha256"][name])
        low, high = np.array(plan["prior"]["bounds_code"]).T
        z = logit((np.array(d["probes"]["center"]["theta"]) - low) / (high - low))
        log_prior_jac = (np.log(high-low) - np.logaddexp(0,z) - np.logaddexp(0,-z)).sum() - np.log(high-low).sum()
        np.testing.assert_allclose(posterior(z), d["probes"]["center"]["log_likelihood"] + log_prior_jac,
                                   atol=1e-7, rtol=0)
        assert posterior(np.full(10, 1000.0)) == -np.inf
        reports[name] = S["digest"](report)
        points = d["probes"]
        directional[name] = {}
        for key, point in points.items():
            if key.startswith("axis-"):
                anchor = points["center"]
            elif key.startswith("boundary-") and not key.endswith("-anchor"):
                anchor = points[key.rsplit("-", 1)[0] + "-anchor"]
            else:
                continue
            delta = point["log_likelihood"] - anchor["log_likelihood"]
            delta_reference = point["reference_log_likelihood"] - anchor["reference_log_likelihood"]
            directional[name][key] = dict(anchor=anchor["theta"], point=point["theta"],
                                           log_likelihood_delta_nat=delta,
                                           delta_minus_reference_nat=delta-delta_reference)
        assert len(directional[name]) == 32

    with TemporaryDirectory() as temp:
        temp = Path(temp)
        name = "P-B-linear"
        receipt = json.loads((args.targets / f"{name}.json").read_bytes())
        bad = temp / "bad.json"
        receipt["pair_error_nat"] = 1.0
        S["write"](bad, receipt)
        negatives["receipt_digest"] = rejected(lambda: P["load_posterior"](
            bad, args.primary, expected_sha256=manifest["receipt_sha256"][name]))
        negatives["receipt_summary"] = rejected(lambda: P["load_posterior"](
            bad, args.primary, expected_sha256=S["digest"](bad)))
        point = receipt["probes"]["center"]
        point["production_log_ratio"] += 1
        point["log_likelihood"] = point["reference_log_likelihood"] + point["production_log_ratio"]
        point["fast_minus_strict_nat"] = point["production_log_ratio"] - point["reference_log_ratio"]
        receipt["pair_error_nat"] = float(np.ptp([r["fast_minus_strict_nat"] for r in receipt["probes"].values()]))
        assert receipt["pair_error_nat"] > plan["acceptance"]["fast_parameter_pair_error_nat_max"]
        S["write"](bad, receipt)
        negatives["receipt_gate_with_consistent_summary"] = rejected(lambda: P["load_posterior"](
            bad, args.primary, expected_sha256=S["digest"](bad)))
        receipt["probes"].pop("center")
        S["write"](bad, receipt)
        negatives["missing_probe"] = rejected(lambda: P["load_posterior"](
            bad, args.primary, expected_sha256=S["digest"](bad)))
        generate = Path(__file__).with_name("generate-tdcii-p6-gp.py")
        command = [sys.executable, str(generate), "--output", str(temp / "inference")]
        for label, flags, message in (
            ("missing_evaluation", [], "required: --evaluation"),
            ("nested_evaluation", ["--evaluation", str(temp / "inference/truth.npz")],
             "evaluation must be outside"),
        ):
            result = subprocess.run(command + flags, capture_output=True, text=True)
            assert result.returncode == 2 and message in result.stderr
            assert not (temp / "inference").exists()
            negatives[label] = True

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
    roster = ROOT / "results/research/route-b/p66-tdcii/registry.json"
    frozen = json.loads(roster.read_bytes())
    keys = {(row["id"], row["cell"], row["method"]) for row in frozen["slots"]}
    assert len(keys) == len(frozen["slots"]) == 40
    assert frozen["observations"] == [rows[i] for i in cfg["order"]]
    for slot in frozen["slots"]:
        registered, = [r for r in reg["posterior_runs"] if
                       (r["id"], r["cell"], r["method"]) == (slot["id"], slot["cell"], slot["method"])]
        assert all(slot[k] == v for k, v in registered.items())
    main_reports = {name: reports[name] for name in reports if not name.endswith("-seed2")}
    slots = []
    for slot in frozen["slots"]:
        key = f"{slot['cell']}-{slot['method']}"
        eligible = slot["id"] == valid["id"]
        slots.append(dict(id=slot["id"], cell=slot["cell"], method=slot["method"],
                          target="qualified" if eligible else "pending",
                          short_chain="pending", formal_fit="pending",
                          target_receipt_sha256=main_reports[key] if eligible else None))
    S["write"](args.output.with_name("slot-status.json"),
               dict(roster_sha256=S["digest"](roster), admission_sha256=S["digest"](args.admission),
                    historical_development_id=rows[cfg["historical_development_index"]]["id"], slots=slots))
    S["write"](args.output, dict(qualified=True, observation=valid["id"], generation_sha256=generation_sha,
                               relative_replay_error=relative, closure=primary["pair_closure_relative"],
                               fft_shape=shape, fft_dtype="complex128", frequency_dtype="float64",
                               fft_units=plan["observation"]["representation"], negative_controls=negatives,
                               target_reports=reports, correlated_dimension=60, correlated_cache_sha256=cache_sha,
                               correlated=correlated))
    S["write"](args.output.with_name("directional-deltas.json"), directional)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("primary", "replay", "evaluation", "replay-evaluation", "targets", "admission", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    config, _, _, registry = P["registry"]()
    groups = [row for row in registry["observations"] if row["role"] == "gp_development"]
    ordered_ids = [groups[i]["id"] for i in config["order"]]
    parser.add_argument("--observation-id", choices=ordered_ids, default=ordered_ids[0])
    verify(parser.parse_args())
