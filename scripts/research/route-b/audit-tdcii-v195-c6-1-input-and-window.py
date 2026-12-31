"""Separate frozen-Hann control and fail-closed tests for the C6.1 replay."""
import argparse
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

import numpy as np


def load_runner():
    path = Path(__file__).with_name("run-tdcii-v195-c6-1.py")
    spec = importlib.util.spec_from_file_location("c61_replay_for_audit", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def rejection(call, expected):
    try:
        call()
    except ValueError as exc:
        if expected not in str(exc):
            raise
        return str(exc)
    raise ValueError(f"Malformed input accepted, expected {expected!r}")


def test_input_rejections(runner, context, continuous):
    negatives = {}
    checkpoint = runner.load_json(continuous / "combined-checkpoint.json")
    modified = {
        "schema": "unregistered-state",
        "scope": {"geometry": "wrong-geometry"},
    }
    position = context.protocol["checkpoint_after_proposal"]
    last = next(step[0] for step in reversed(
        context.protocol["same_input_replays"]["combined"][:position]) if step[1] == "commit")

    def expect_packet(payload, expected):
        return rejection(lambda: runner.Cache.restore(
            context, "combined", payload, position, last), expected)

    for field, replacement in modified.items():
        bad = copy.deepcopy(checkpoint)
        bad["payload"][field] = replacement
        bad["sha256"] = runner.fingerprint(bad["payload"])
        negatives["scope_schema" if field == "schema" else "scope"] = expect_packet(
            bad, "schema" if field == "schema" else "different context")
    for field in ("observation", "model", "geometry", "window", "backend"):
        bad = copy.deepcopy(checkpoint)
        bad["payload"]["scope"][field] = "incompatible"
        bad["sha256"] = runner.fingerprint(bad["payload"])
        negatives[field] = expect_packet(bad, "different context")
    bad = copy.deepcopy(checkpoint)
    bad["payload"]["current"]["D"][0] += 1.
    negatives["checkpoint_payload"] = expect_packet(bad, "payload fingerprint")
    bad = copy.deepcopy(checkpoint)
    bad["payload"]["keys"]["AST_SW"] = "00"
    bad["sha256"] = runner.fingerprint(bad["payload"])
    negatives["checkpoint_cache_keys"] = expect_packet(bad, "template keys")
    # Check the same early guard used by the loader without altering readonly inputs.
    pin = context.protocol["pinned_bank_inputs_sha256"]["foreground-00.npy"]
    with tempfile.TemporaryDirectory() as directory:
        wrong = Path(directory) / "foreground-00.npy"
        negatives["missing_bank_file"] = rejection(lambda: runner.checked(wrong, pin), "Missing")
        wrong.write_bytes(b"intentionally-wrong")
        negatives["wrong_bank_hash"] = rejection(lambda: runner.checked(wrong, pin), "fingerprint")
    invalid = context.points["anchor"].copy()
    invalid[7] = np.nan
    negatives["nonfinite_theta"] = rejection(lambda: runner.as_theta(invalid), "finite")
    runner.require(set(context.protocol["scope_and_checkpoint_negative_controls"]).issubset(negatives),
                   "Missing frozen negative control")
    return negatives


def audit_window(runner, context, continuous):
    from tdcii_v193_step062_gaussian import FixedHannGaussian, fixed_hann_layout

    layout = context.protocol["layout"]
    low, high = layout["full_fft_bin_inclusive"]
    fixed = fixed_hann_layout(layout["fft_samples"], np.arange(low, high + 1))
    archive = Path("results/research/route-b/v193-step0604/window-factors.npz")
    with np.load(archive, allow_pickle=False) as saved:
        check_layout = fixed.window.fingerprint == saved["fingerprint"].item()
        historical_jacobian = -3 * 2 * sum(np.log(saved[k].diagonal()).sum()
                                           for k in ("cosine_lower", "sine_lower"))
    y = context.physical.y.T
    archived = runner.load_json(continuous / "run.json")
    probes = {}
    for name in ("anchor", "registered_far_21", "registered_far_25"):
        cov = context.physical.direct(context.points[name])
        factor = FixedHannGaussian.factor(fixed, cov)
        result = factor.logpdf(y, raw_xyz_measure=True)
        value = np.asarray(archived["direct"][name]["value"]["D"])
        probes[name] = {"Hann_D": result.tolist(), "raw_D": value.tolist(),
                        "absolute_difference_nat": runner.maximum_difference(result, value),
                        "window_fingerprint": fixed.window.fingerprint}
    x, y = probes["registered_far_21"], probes["registered_far_25"]
    pair_error = runner.maximum_difference(np.subtract(x["Hann_D"], y["Hann_D"]),
                                          np.subtract(x["raw_D"], y["raw_D"]))
    jacobian_error = float(abs(fixed.window.logabsdet - historical_jacobian))
    return {"same_registered_chart": check_layout, "archived_jacobian_abs_error_nat": jacobian_error,
            "three_archived_points": probes, "far_pair_21_to_25_abs_error_nat": pair_error,
            "passed": check_layout and jacobian_error <= 1e-7
            and max(p["absolute_difference_nat"] for p in probes.values()) <= .01 and pair_error <= .01,
            "learning_white_rotation_certified": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--continuous", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    runner = load_runner()
    context = runner.ReplayContext(args.protocol, args.bank)
    negatives = test_input_rejections(runner, context, args.continuous)
    window = audit_window(runner, context, args.continuous)
    output = {"scope": "Frozen rounded-Gram two-day development scalar Gaussian only",
              "negatives": negatives, "registered_window_witness": window,
              "held_out_streams": context.protocol["held_out_streams"]}
    with args.out.open("x", encoding="utf-8") as fp:
        json.dump(output, fp, indent=2, allow_nan=False)
        fp.write("\n")
    if not window["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
