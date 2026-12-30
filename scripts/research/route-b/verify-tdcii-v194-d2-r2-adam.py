#!/usr/bin/env python3
"""Independent Adam/EMA recurrence, update envelope and restart on locked toys."""

from __future__ import annotations

import argparse
import copy
from decimal import Decimal, localcontext
import hashlib
import json
import math
import pickle
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch

from tdcii_v194_d2_r2_common import adam_bounds, digest, load_protocol, require, write_json


ROSTER = ("constant", "alternating", "zero_current_with_momentum", "near_bound",
          "cancellation", "tiny_gradients", "example_group")
INITIAL = ((0.125, -6.0, 3.0, -80.0), (0.5, -0.125, 2.0))
ABS_PART_LIMIT = 1e12


def vector_rows(settings):
    """Source-free fixture includes two parameter counters and a deliberate skip."""
    updates = settings["updates"]
    beta1, beta2 = settings["betas"]
    rows = []
    for step in range(1, updates + 1):
        lag = updates - step
        # A matched a_j/c_j profile approaches Cauchy equality at the last step.
        near_bound = 3. * (beta1 / beta2)**lag
        first = [0.4, 0.7 if step % 2 else -0.7, 1.0 if step == 1 else 0., near_bound]
        second = [math.ldexp(1., -(step % 20)) * (-1)**step, 1e-13 * (-1)**step, 0.1 + step / 100.]
        rows.append((first, None if step in (3, 7, 14) else second))
    return rows


def json_digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def values_group(params):
    return [list(map(float, p.detach().cpu().tolist())) for p in params]


def to_decimal(value):
    return Decimal.from_float(float(value))


class Oracle:
    """Use scalar Decimal from exact stored IEEE-754 input values."""

    def __init__(self, settings, initial):
        self.beta = tuple(map(to_decimal, settings["betas"]))
        self.rate = to_decimal(settings["learning_rate"])
        self.eps = to_decimal(settings["epsilon"])
        self.ema_alpha = to_decimal(1. - settings["ema_decay"])
        self.params = [[to_decimal(x) for x in group] for group in initial]
        self.ema = copy.deepcopy(self.params)
        self.m = [[Decimal(0) for _ in group] for group in initial]
        self.v = copy.deepcopy(self.m)
        self.steps = [0] * len(initial)

    def update(self, gradients):
        with localcontext() as context:
            context.prec = 90
            beta1, beta2 = self.beta
            for i, group_grad in enumerate(gradients):
                if group_grad is not None:
                    self.steps[i] += 1
                    step = self.steps[i]
                    for j, value in enumerate(group_grad):
                        g = to_decimal(value)
                        # Coefficients are the actual FP64 optimizer differences.
                        self.m[i][j] = beta1 * self.m[i][j] + to_decimal(float(1 - float(beta1))) * g
                        self.v[i][j] = beta2 * self.v[i][j] + to_decimal(float(1 - float(beta2))) * g * g
                        mu = self.m[i][j] / (1 - beta1**step)
                        second = self.v[i][j] / (1 - beta2**step)
                        self.params[i][j] -= self.rate * mu / (second.sqrt() + self.eps)
                for j, value in enumerate(self.params[i]):
                    self.ema[i][j] += self.ema_alpha * (value - self.ema[i][j])


def adam_objects(settings):
    require(settings["dtype"] == "float64" and settings["device"] == "cpu"
            and settings["weight_decay"] == 0.
            and not any(settings[k] for k in ("amsgrad", "maximize", "foreach", "fused")),
            "Frozen options differ from plain CPU FP64 Adam")
    params = [torch.nn.Parameter(torch.tensor(values, dtype=torch.float64, device="cpu"))
              for values in INITIAL]
    optimizer = torch.optim.Adam(
        params, lr=settings["learning_rate"], betas=tuple(settings["betas"]),
        eps=settings["epsilon"], weight_decay=0., amsgrad=False, maximize=False,
        foreach=False, capturable=False, differentiable=False, fused=False,
    )
    ema = [p.detach().clone() for p in params]
    return params, optimizer, ema


def param_record(params, optimizer, ema):
    steps, m, v = [], [], []
    for p in params:
        state = optimizer.state.get(p)
        if state:
            require(set(state) == {"exp_avg", "exp_avg_sq", "step"}, "Invalid Adam moment fields")
            require(state["step"].ndim == 0 and bool(torch.isfinite(state["step"])), "Invalid Adam counter")
            step = float(state["step"])
            require(step >= 1 and step.is_integer(), "Non-integral Adam counter")
            for key in ("exp_avg", "exp_avg_sq"):
                arr = state[key]
                require(arr.shape == p.shape and arr.dtype == torch.float64
                        and arr.device.type == "cpu" and bool(torch.isfinite(arr).all()),
                        f"Invalid Adam buffer {key}")
            require(bool((state["exp_avg_sq"] >= 0).all()), "Negative Adam second moment")
            steps.append(int(step))
            m.append(state["exp_avg"].tolist())
            v.append(state["exp_avg_sq"].tolist())
        else:
            steps.append(0)
            m.append([0.] * p.numel())
            v.append([0.] * p.numel())
    return {"parameter": values_group(params), "ema": values_group(ema), "steps": steps, "m": m, "v": v}


def compare_oracle(record, oracle, settings):
    require(record["steps"] == oracle.steps, "Adam counters disagree with independently tracked skips")
    unit = 2.**-53
    tolerance = settings["reference_diff_fp64_multiplier"] * unit
    errors = {}
    for label, reference in (("parameter", oracle.params), ("ema", oracle.ema),
                             ("m", oracle.m), ("v", oracle.v)):
        row_errors = []
        for observed_group, reference_group in zip(record[label], reference, strict=True):
            for observed, expected in zip(observed_group, reference_group, strict=True):
                value = float(expected)
                error = abs(observed - value) / max(1., abs(observed), abs(value))
                require(math.isfinite(observed) and error <= tolerance,
                        f"Decimal comparison failed for {label} at normalized error {error:.8g}")
                row_errors.append(error)
        errors[label] = max(row_errors)
    return errors


def initial_reference(settings, gradients, cursor):
    reference = Oracle(settings, INITIAL)
    for rows in gradients[:cursor]:
        reference.update(rows)
    return reference


def evaluate_update(params, optimizer, ema, reference, rows, settings, bounds):
    before = values_group(params)
    for p, g in zip(params, rows, strict=True):
        p.grad = None if g is None else torch.tensor(g, dtype=torch.float64)
    norm = math.sqrt(math.fsum(x * x for group in rows if group is not None for x in group))
    require(math.isfinite(norm) and norm <= settings.get("gradient_abs_norm_max", ABS_PART_LIMIT),
            "D2 Adam toy gradient is nonfinite or excessive")
    optimizer.step()
    with torch.no_grad():
        for average, p in zip(ema, params, strict=True):
            average.lerp_(p, 1. - settings["ema_decay"])
    reference.update(rows)
    after = param_record(params, optimizer, ema)
    error = compare_oracle(after, reference, settings)
    steps, ratios = [], []
    for i, group in enumerate(after["parameter"]):
        delta = [abs(a - b) for a, b in zip(group, before[i], strict=True)]
        if rows[i] is None:
            require(max(delta) == 0., "Adam moved a parameter with absent gradient")
        raw_bound = bounds[after["steps"][i]]
        for left, right, observed in zip(before[i], group, delta, strict=True):
            margin = settings["roundoff_multiplier"] * 2.**-53 * max(1., abs(left), abs(right))
            require(math.isfinite(observed) and observed <= raw_bound + margin, "Adam theoretical step envelope exceeded")
        steps.append(delta)
        ratios.extend([value / raw_bound for value in delta] if raw_bound else [0.] * len(delta))
    return {"delta_abs": steps, "parameter_step_counts": after["steps"],
            "state_sha256": json_digest(after), "recurrence_normalized_error": error, "max_update_over_theoretical_bound": max(ratios)}


def run(settings, gradients, limit, restore=None):
    params, optimizer, ema = adam_objects(settings)
    recipe = copy.deepcopy(optimizer.param_groups[0])
    initial_cursor = 0
    if restore is not None:
        provided, binding = restore
        initial_cursor = settings["interrupt_after"]
        restore_checkpoint(provided, binding, params, optimizer, ema, gradients, settings)
    reference = initial_reference(settings, gradients, initial_cursor)
    bounds = adam_bounds(settings)
    steps = [evaluate_update(params, optimizer, ema, reference, row, settings, bounds)
             for row in gradients[initial_cursor:limit]]
    require(all(optimizer.param_groups[0][key] == recipe[key] for key in recipe if key != "params"),
            "Adam mutated a frozen group option")
    return params, optimizer, ema, steps


def state_binding(protocol_path, settings, gradients):
    return {"protocol_sha256": digest(protocol_path), "schedule_sha256": json_digest(gradients),
            "settings_sha256": json_digest(settings), "cursor": settings["interrupt_after"],
            "dtype": "float64_cpu", "scope": "synthetic_adam_toy"}


def save_checkpoint(path, binding, params, optimizer, ema):
    payload = {"binding": binding, "parameters": [p.detach().clone() for p in params],
               "ema": ema, "optimizer": optimizer.state_dict()}
    with path.open("xb") as stream:
        torch.save(payload, stream)


def restore_checkpoint(path, expected, params, optimizer, ema, gradients, settings):
    with path.open("rb") as stream:
        state = torch.load(stream, map_location="cpu", weights_only=True)
    require(set(state) == {"binding", "parameters", "ema", "optimizer"}, "Invalid Adam checkpoint roster")
    require(state["binding"] == expected, "Adam checkpoint scope, cursor, or fingerprint differs")
    current = optimizer.state_dict()["param_groups"]
    require(state["optimizer"]["param_groups"] == current, "Adam checkpoint group options differ")
    with torch.no_grad():
        for target, saved in zip((*params, *ema), (*state["parameters"], *state["ema"]), strict=True):
            require(saved.shape == target.shape and saved.dtype == torch.float64
                    and saved.device.type == "cpu" and bool(torch.isfinite(saved).all()),
                    "Invalid Adam checkpoint parameter or EMA value")
            target.copy_(saved)
    optimizer.load_state_dict(state["optimizer"])
    oracle = initial_reference(settings, gradients, expected["cursor"])
    compare_oracle(param_record(params, optimizer, ema), oracle, settings)


def refused_checkpoint_tests(checkpoint, scratch, binding, gradients, settings):
    templates = {
        "foreign_scope": lambda s: s["binding"].update({"scope": "foreign"}),
        "wrong_schedule": lambda s: s["binding"].update({"schedule_sha256": "0" * 64}),
        "wrong_parameter_counter": lambda s: s["optimizer"]["state"][1]["step"].add_(1),
        "wrong_first_moment": lambda s: s["optimizer"]["state"][0]["exp_avg"].add_(1e-2),
        "wrong_second_moment": lambda s: s["optimizer"]["state"][0]["exp_avg_sq"].add_(1e-2),
        "wrong_decay_state": lambda s: s["ema"][0].add_(1e-2),
        "changed_beta": lambda s: s["optimizer"]["param_groups"][0].update({"betas": (.8, .999)}),
        "nonfinite_moment": lambda s: s["optimizer"]["state"][0]["exp_avg"].fill_(float("nan")),
    }
    verdicts = {}
    for name, change in templates.items():
        corrupted = scratch / f"{name}.pt"
        with checkpoint.open("rb") as stream:
            payload = torch.load(stream, map_location="cpu", weights_only=True)
        change(payload)
        with corrupted.open("xb") as stream:
            torch.save(payload, stream)
        params, optimizer, ema = adam_objects(settings)
        try:
            restore_checkpoint(corrupted, binding, params, optimizer, ema, gradients, settings)
        except ValueError as exc:
            verdicts[name] = str(exc)
        else:
            raise ValueError(f"Damaged checkpoint accepted: {name}")
    truncated = scratch / "truncated.pt"
    truncated.write_bytes(checkpoint.read_bytes()[:52])
    params, optimizer, ema = adam_objects(settings)
    try:
        restore_checkpoint(truncated, binding, params, optimizer, ema, gradients, settings)
    except (ValueError, EOFError, RuntimeError, pickle.UnpicklingError) as exc:
        verdicts["truncated"] = type(exc).__name__
    else:
        raise ValueError("Truncated checkpoint accepted")
    return verdicts


def validate_known_answers(steps, settings):
    lr = settings["learning_rate"]
    bounds = adam_bounds(settings)
    constant_steps = [row["delta_abs"][0][0] for row in steps]
    require(max(abs(t - lr * .4 / (.4 + settings["epsilon"])) for t in constant_steps) <= 1e-13,
            "Constant-gradient known answer failed")
    require(steps[1]["delta_abs"][0][2] > 0., "Zero current gradient lost retained momentum")
    require(steps[1]["delta_abs"][0][1] < steps[0]["delta_abs"][0][1] / 10,
            "Alternating-sign cancellation control failed")
    near = steps[-1]["delta_abs"][0][3]
    require(near > lr and near / bounds[-1] >= .99999,
            "Near-extremizer must legitimately exceed the legacy cap")
    require(steps[2]["parameter_step_counts"] == [3, 2]
            and steps[-1]["parameter_step_counts"] == [settings["updates"], settings["updates"]-3],
            "Skipped gradient did not preserve independent update clocks")
    return {"constant_gradient_updates": max(constant_steps),
            "alternating_gradient_maximum": max(x["delta_abs"][0][1] for x in steps),
            "zero_current_gradient_nonzero_momentum_step2": steps[1]["delta_abs"][0][2],
            "near_extremizer_terminal_step": near,
            "near_extremizer_ratio_to_theoretical_bound": near / bounds[-1],
            "near_extremizer_exceeds_legacy_cap": near > settings["former_hard_limit_diagnostic_only"],
            "independent_parameter_counters": steps[-1]["parameter_step_counts"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--worker", choices=("prefix", "resume"), help=argparse.SUPPRESS)
    parser.add_argument("--checkpoint", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    protocol = load_protocol(args.protocol)
    settings = protocol["adam"]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    gradients = vector_rows(settings)
    binding = state_binding(args.protocol, settings, gradients)
    limit = settings["updates"]

    if args.worker == "prefix":
        params, optimizer, ema, rows = run(settings, gradients, settings["interrupt_after"])
        save_checkpoint(args.checkpoint, binding, params, optimizer, ema)
        write_json(args.out, {"rows": rows})
    elif args.worker == "resume":
        params, optimizer, ema, rows = run(settings, gradients, limit, restore=(args.checkpoint, binding))
        write_json(args.out, {"rows": rows, "state": param_record(params, optimizer, ema)})
    else:
        params, optimizer, ema, rows = run(settings, gradients, limit)
        state = param_record(params, optimizer, ema)
        known = validate_known_answers(rows, settings)
        with TemporaryDirectory(prefix="tdcii-d2-r2-adam-") as temp:
            scratch = Path(temp)
            checkpoint = scratch / "checkpoint.pt"
            worker_results = {}
            for worker in ("prefix", "resume"):
                path = scratch / f"{worker}.json"
                subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--protocol", str(args.protocol),
                                "--out", str(path), "--worker", worker, "--checkpoint", str(checkpoint)],
                               check=True, capture_output=True)
                worker_results[worker] = json.loads(path.read_bytes())
            replay = worker_results["prefix"]["rows"] + worker_results["resume"]["rows"]
            require(replay == rows and worker_results["resume"]["state"] == state,
                    "Fresh-process Adam/EMA recovery did not exactly reproduce the trajectory")
            refused = refused_checkpoint_tests(checkpoint, scratch, binding, gradients, settings)

        axis_bound = adam_bounds(settings)
        write_json(args.out, {"schema": "tdcii-v194-d2-round2-adam-acceptance-v1", "scope": "synthetic_deterministic_toys",
                              "passed": True, "protocol_sha256": digest(args.protocol),
                              "implementation_sha256": digest(Path(__file__)), "dtype": "torch.float64_cpu",
                              "pytorch": str(torch.__version__), "channel_roster": ROSTER,
                              "exact_fresh_process_recovery": True, "resume_cursor": settings["interrupt_after"],
                              "checkpoint_binding": binding, "refused_checkpoints": refused,
                              "known_answers": known,
                              "maximum_recurrence_normalized_error": {k: max(r["recurrence_normalized_error"][k] for r in rows)
                                                                       for k in rows[0]["recurrence_normalized_error"]},
                              "step_envelope": [float(x) for x in axis_bound[1:]], "steps": rows,
                              "final_state_sha256": json_digest(state), "trace_sha256": json_digest(rows)})


if __name__ == "__main__":
    main()
