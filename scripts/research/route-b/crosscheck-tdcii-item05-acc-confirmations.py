#!/usr/bin/env python3
"""Cross-check final Item 05 terminal-chain statistics with NumPy and ArviZ only."""
import argparse
import hashlib
import json
from pathlib import Path

from matplotlib.style import core  # Load styles before ArviZ 0.21.
import arviz as az
import numpy as np

OUT = Path("results/research/route-b/v191-step05-acc-confirmations")
CONFIG = Path("configs/research/route-b/tdcii-v191-step05-acc-confirmations.json")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_close(actual, reported):
    if actual is None or reported is None:
        np.testing.assert_equal(actual, reported)
    else:
        np.testing.assert_allclose(actual, reported, rtol=2e-12, atol=2e-12)


def quantile_ess(values, q):
    return float(az.ess(values, method="quantile", prob=q))


def estimates(draws, plan):
    values = {}
    axes = {p: i for i, p in enumerate(plan["parameter_order"])}
    for p, axis in axes.items():
        x = draws[..., axis]
        for q in plan["quantiles"]:
            values[f"parameter/{p}/quantile/{q}"] = (
                float(np.quantile(x, q)),
                None if np.ptp(x) == 0 else float(az.mcse(x, method="quantile", prob=q)),
            )
    masks = {f"peak_probability/log_fp_lt/{t}": draws[..., axes["log_fp"]] < t for t in plan["fp_cuts"]}
    for event in plan["joint_events"]:
        event_mask = np.ones(draws.shape[:2], dtype=bool)
        for term in event["terms"]:
            x = draws[..., axes[term["parameter"]]]
            event_mask &= x < term["cut"] if term["op"] == "lt" else x >= term["cut"]
        masks[f"joint_probability/{event['name']}"] = event_mask
    for label, mask in masks.items():
        values[label] = (
            float(mask.mean()),
            float(az.mcse(mask.astype(float), method="mean")) if mask.any() and not mask.all() else None,
        )
    return values


def compare_record(root, configuration, data, stored):
    observations = data["comparison"]
    gates = data["formal_gates"]
    np.testing.assert_equal(az.__version__, "0.21.0")
    np.testing.assert_equal(stored["protocol_sha256"], digest(configuration))
    np.testing.assert_equal(stored["confirmation_streams_opened"], True)
    np.testing.assert_equal(stored["independent_replay_passed"], True)
    np.testing.assert_equal(stored["sampling"], data["sampling"])
    conclusions, endpoint_estimates, kernels = {}, {}, set()
    for batch in ("confirmation_1", "confirmation_2"):
        endpoint_estimates[batch] = {}
        for law in ("G", "P"):
            row = stored["batches"][batch]["laws"][law]
            steps = row["final_budget_steps"]
            work = root/batch/law
            terminal = work/f"checkpoint-{steps:05d}.npz"
            np.testing.assert_equal(digest(terminal), row["final_checkpoint_sha256"])
            with np.load(terminal, allow_pickle=False) as archive:
                theta = archive["theta"]
                np.testing.assert_equal(int(archive["next_step"]), steps)
                np.testing.assert_equal(int(archive["likelihood_calls"]), row["likelihood_calls"])
                np.testing.assert_equal(theta.shape, (4, steps, len(observations["parameter_order"])))
                np.testing.assert_equal(4 + np.isfinite(archive["proposal_target"]).sum(), row["likelihood_calls"])
                verify_close(float(archive["wall_seconds"]), row["wall_seconds"])
            keys = json.loads((work/"confirmation-registration.json").read_text())["transition_keys"]
            np.testing.assert_equal(keys, data["batches"][batch]["production_seeds"][law])
            np.testing.assert_equal(bool(kernels.intersection(keys)), False)
            kernels.update(keys)
            kept = theta[:, gates["discard"]:]
            scalar_diagnostics = {
                "rhat_rank": [float(az.rhat(x, method="rank")) for x in kept.transpose(2, 0, 1)],
                "ess_bulk": [float(az.ess(x, method="bulk")) for x in kept.transpose(2, 0, 1)],
                "ess_tail": [float(az.ess(x, method="tail")) for x in kept.transpose(2, 0, 1)],
            }
            for key, values in scalar_diagnostics.items():
                verify_close(values, row["diagnostics"][key])
            rank_max = max(scalar_diagnostics["rhat_rank"])
            bulk_min = min(scalar_diagnostics["ess_bulk"])
            tail_min = min(scalar_diagnostics["ess_tail"])
            for key, value in (("rhat", rank_max), ("bulk", bulk_min), ("tail", tail_min)):
                verify_close(value, row["extrema"][key]["value"])
            regional_pass = [True, True, True]
            for cut in observations["fp_cuts"]:
                low = kept[..., -1] < cut
                count = np.count_nonzero(low[:, :-1] != low[:, 1:], axis=1)
                old = row["regions"][str(cut)]
                np.testing.assert_array_equal(count, old["crossing_counts"])
                ess = float(az.ess(low.astype(float), method="mean")) if low.any() and not low.all() else np.nan
                mcse = float(az.mcse(low.astype(float), method="mean")) if low.any() and not low.all() else np.nan
                verify_close(ess, old["indicator_ess"])
                verify_close(mcse, old["indicator_mcse"])
                regional_pass[0] &= bool((count >= gates["region_crossings_per_chain"]).all())
                regional_pass[1] &= ess >= gates["region_ess_min"]
                regional_pass[2] &= mcse <= gates["region_mcse_max"]
            passed = (rank_max <= gates["rhat_rank_max"] and bulk_min >= gates["ess_bulk_min"]
                      and tail_min >= gates["ess_tail_min"] and all(regional_pass))
            np.testing.assert_equal(passed, row["passed"])
            x = kept[..., 0]
            q = .05 if law == "G" else .025
            qess = quantile_ess(x, q)
            mcse = float(az.mcse(x, method="quantile", prob=q))
            focus = row["acc_focus"]["accuracy"]
            verify_close(quantile_ess(x, .05), focus["acc_05_ess"])
            verify_close(quantile_ess(x, .025), focus["acc_025_ess"])
            verify_close(float(az.mcse(x, method="quantile", prob=.025)), focus["acc_025_mcse"])
            focus_passed = qess >= 200 if law == "G" else 0 < mcse <= .4
            np.testing.assert_equal(focus_passed, stored["acc_precision_pass_by_batch"][batch][law])
            conclusions[f"{batch}/{law}"] = dict(steps=steps, formal=passed, focus=focus_passed,
                                                  acc_quantile=q, acc_quantile_ess=qess, acc_quantile_mcse=mcse)
            endpoint_estimates[batch][law] = estimates(kept, observations)
    np.testing.assert_equal(len(kernels), 16)
    failed = {}
    maximum_relative = {}
    for law in ("G", "P"):
        first, second = (endpoint_estimates[b][law] for b in ("confirmation_1", "confirmation_2"))
        comparison = stored["comparisons"][law]["metrics"]
        np.testing.assert_equal(set(first), set(second))
        np.testing.assert_equal(set(first), set(comparison))
        np.testing.assert_equal(len(first), 38)
        failed[law] = []
        maximum_relative[law] = 0.
        for label, (x, sex) in first.items():
            y, sey = second[label]
            rec = comparison[label]
            verify_close(x, rec["first"]["estimate"])
            verify_close(y, rec["second"]["estimate"])
            for actual, side in ((sex, "first"), (sey, "second")):
                if actual is None:
                    assert rec[side]["mcse"] is None
                else:
                    verify_close(actual, rec[side]["mcse"])
            cap = (observations["quantile_absolute_criteria"][label.split("/")[1]]
                   if label.startswith("parameter/") else observations["probability_absolute_criteria"])
            valid = all(se is not None and np.isfinite(se) and se > 0 for se in (sex, sey))
            diff = abs(x-y)
            verify_close(diff, rec["difference"])
            combined = float(np.hypot(sex, sey)) if valid else None
            if valid:
                verify_close(combined, rec["combined_mcse"])
                maximum_relative[law] = max(maximum_relative[law], diff/combined)
            passed = (valid and diff <= observations["max_combined_mcse_multiple"]*combined
                      and diff <= cap["max_difference"] and max(sex, sey) <= cap["max_mcse_each"])
            np.testing.assert_equal(passed, rec["passed"])
            if not passed:
                failed[law].append(label)
        np.testing.assert_equal(failed[law], stored["comparisons"][law]["failed_metrics"])
    ready = not any(failed.values()) and all(x["formal"] and x["focus"] for x in conclusions.values())
    np.testing.assert_equal(ready, stored["eligible_for_item_06"])
    return dict(eligible_for_item_06=ready, results=conclusions, failed=failed,
                max_delta_per_combined_mcse=maximum_relative, metrics=76, distinct_streams=16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT, help="Confirmation archive directory")
    parser.add_argument("--config", type=Path, default=CONFIG, help="Frozen confirmation registry")
    parser.add_argument("--receipt", type=Path, help="Primary independent verification receipt")
    args = parser.parse_args()
    receipt = args.receipt if args.receipt is not None else args.out/"independent-verification.json"
    result = compare_record(args.out, args.config, json.loads(args.config.read_text()),
                            json.loads(receipt.read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
