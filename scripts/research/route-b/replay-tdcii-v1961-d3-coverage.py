#!/usr/bin/env python3
"""Restore the frozen head shape at the independent-to-forward evaluator boundary."""

from pathlib import Path
import runpy

import numpy as np

SCRIPT = Path("scripts/research/route-b/audit-tdcii-v1961-d3-coverage.py")
EVALUATOR = runpy.run_path(str(SCRIPT))
WORK = EVALUATOR["WORK"]
read, sha, require = (EVALUATOR[key] for key in ("read", "sha", "require"))


def with_forward_metadata(work, protocol):
    # The independent validator reconstructs each head without the redundant
    # axis_shape field. The original forward predictor uses that field.
    plan, fit, states, weak, axes, overlap = EVALUATOR["planned_inputs"](work, protocol)
    adapted = {}
    for model, state in states.items():
        pin = fit["model_states"][model]
        checkpoint = work / pin["file"]
        require(sha(checkpoint) == pin["sha256"], f"Frozen head bytes differ for {model}")
        with np.load(checkpoint, allow_pickle=False) as archive:
            shape = archive["axis_shape"]
        require(shape.shape == (3,) and tuple(shape) == axes.shape == (2, 128, 4740),
                f"Forward head does not use the frozen chart for {model}")
        adapted[model] = {**state, "axis_shape": shape}
    return plan, fit, adapted, weak, axes, overlap



def verified_lock_field(work, protocol, fit):
    # The frozen gate writer uses "passes". The lock-reader adapter maps that
    # name for its internal check without rewriting selection.json.
    check = EVALUATOR["verified_selection_lock"]
    bindings = check.__globals__
    original_read = bindings["read"]

    def read_lock_input(path):
        result = original_read(path)
        if path == work / "selection.json":
            result["summary"] = {
                name: {**gate, "passed": gate["passes"]}
                for name, gate in result["summary"].items()
            }
        return result

    bindings["read"] = read_lock_input
    try:
        return check(work, protocol, fit)
    finally:
        bindings["read"] = original_read


def main():
    receipt = read(WORK / "evaluation-adapter-lock.json")
    fit = WORK / "fit.json"
    require(receipt["schema"] == "tdcii-v1961-d3-coverage-evaluation-adapter-v1"
            and receipt["protocol_sha256"] == sha(EVALUATOR["PLAN"])
            and receipt["fit_sha256"] == sha(fit)
            and receipt["execution_lock_sha256"] == sha(WORK / "execution-lock.json")
            and receipt["frozen_evaluator_sha256"] == sha(SCRIPT)
            and receipt["adapter_sha256"] == sha(Path(__file__))
            and receipt["selection_panel_sha256"] == sha(WORK / "panel/selection-preparation.json"),
            "Adapter, weights or original frozen execution identity changed")
    entry = EVALUATOR["main"]
    entry.__globals__["planned_inputs"] = with_forward_metadata
    entry.__globals__["verified_selection_lock"] = verified_lock_field
    try:
        entry()
    finally:
        entry.__globals__["planned_inputs"] = EVALUATOR["planned_inputs"]
        entry.__globals__["verified_selection_lock"] = EVALUATOR["verified_selection_lock"]


if __name__ == "__main__":
    main()
