#!/usr/bin/env python3
"""Summarize supported fixed-observation comparisons by registered development stratum."""

import argparse
import json
from pathlib import Path

import numpy as np

CONFIG = Path("configs/research/route-b/tdcii-v191-step027.json")
MODELS = ("D", "E", "E1")
METRICS = ("k4_mse_24", "k6_mse_24", "tensor_excess", "tail_q95_mae",
           "tail_q99_mae", "tail_gt3_mae", "score_distance_G", "score_distance_P",
           "score_excess_G", "score_excess_P", "acc_ast_excess_G", "acc_ast_excess_P")


def extreme(values, max_fn=np.max):
    return float(max_fn(values)) if np.size(values) else None


def mean_by_center(panel, direction):
    """Use a common teacher per draw, and preserve both laws for paired comparisons."""
    score = panel["score"].reshape(-1, 3, 2, 2, 13)
    teacher = panel["teacher"].reshape(-1, 1, 2, 2, 13)
    distance = ((score-score[:, :1])**2).mean(axis=(2, 4))
    loss = (score-teacher)**2
    # Difference of squares on the same latent source and noise draws.
    excess = ((score-score[:, :1])*(score+score[:, :1]-2*teacher))
    direct = loss-loss[:, :1]
    np.testing.assert_allclose(excess, direct, rtol=3e-7, atol=1e-9)
    tail = np.abs(panel["tails"]-panel["tail_truth"][:, None]).mean(axis=2)
    return np.concatenate((
        np.stack([((panel[name][:, :, -24:]-panel[ref][:, None, -24:])**2).mean(axis=2)
                  for name,ref in (("k4","physical_k4"),("k6","physical_k6"))
                  ], axis=2),
        panel["tensor_excess"][:, :, None],
        tail, distance, excess.mean(axis=(2, 4)), excess[..., direction].mean(axis=2)), axis=2)


def group_result(mask, p, metrics, fd_error, fd_step):
    n = int(mask.sum())
    group = dict(centers=n, outside_training_box=int(p["train_box_excursion"][mask].any(axis=1).sum()),
                 max_normalized_training_distance=extreme(p["nearest_training_L2"][mask]),
                 min_normalized_training_distance=extreme(p["nearest_training_L2"][mask], np.min),
                 broad_stress_counts=p["jointly_stressed"][mask].sum(axis=0).tolist(), models={})
    required = np.arange(3) < p["fd_node_count"][mask, :, :, None]
    for j, model in enumerate(MODELS):
        local = mask & p["model_valid"][:, j]
        available = p["fd_valid"][mask, j]
        numbers = {}
        for i, metric in enumerate(METRICS):
            take = local & (p["split"] == 2) if metric.startswith("tail") else local
            x = metrics[take, j, i]
            numbers[metric] = dict(count=len(x), mean=extreme(x, np.mean), max=extreme(x))
        group["models"][model] = dict(
            valid_centers=int(local.sum()), cap_fail_centers=n-int(local.sum()),
            cap_fail_stencil_nodes=int((required & ~p["fd_node_valid"][mask, j]).sum()),
            max_center_delta=extreme(p["center_delta"][mask, j]),
            max_stencil_delta=extreme(p["fd_delta"][mask, j][required]),
            available_stencils=int(available.sum()),
            score_fd_error=extreme(fd_error[mask, j][available]),
            half_step_score_change=extreme(fd_step[mask, j][available.all(axis=-1)]),
            relative_fourth_tensor_error=extreme(p["relative_tensor_error"][local, j]),
            metrics=numbers,
        )
    return group


def compression(p, limits):
    both = p["model_valid"][:, 1:3].all(axis=1)
    center_score = np.abs(p["score"][both, 2]-p["score"][both, 1])
    fd_ok = p["fd_valid"][:, 1:3].all(axis=1).transpose(0, 2, 1)
    fd_change = np.abs(p["fd_score"][:, 2]-p["fd_score"][:, 1])
    stencil_score = fd_change.transpose(0, 1, 3, 2)[fd_ok]
    offsets = (p["fd_loglike"][:, 2]-p["fd_loglike"][:, 1]).reshape(len(both), -1, 4)
    node_ok = ((np.arange(3) < p["fd_node_count"][..., None]) &
               p["fd_node_valid"][:, 1:3].all(axis=1)).reshape(len(both), -1) & both[:, None]
    center = p["loglike"][:, 2]-p["loglike"][:, 1]
    lr_range = np.array([np.ptp(np.vstack((center[i], offsets[i, node_ok[i]])), axis=0)
                         for i in np.flatnonzero(both)])
    max_score = (max(extreme(center_score) or 0., extreme(stencil_score) or 0.)
                 if both.any() else None)
    max_tensor = extreme(p["relative_tensor_error"][both, 2])
    max_lr = extreme(lr_range)
    passed = (bool(both.any() and both.all() and fd_ok.all()) and max_tensor <= limits["compression_tensor_rel"]
              and max_lr <= limits["lr_pair_max"] and max_score <= limits["compression_score_abs"])
    return dict(pass_screen=passed, supported_centers=int(both.sum()), max_fourth_tensor_rel=max_tensor,
                max_abs_score_change=max_score, max_fixed_y_lr_pair_range_nat=max_lr)


def diagnose(path):
    cfg = json.loads(CONFIG.read_text())
    d, limits = cfg["design"], cfg["evaluation"]["thresholds"]
    with np.load(path/"panel.npz", allow_pickle=False) as data:
        p = dict(data)
    analytic = p["score"].transpose(0, 1, 3, 2)[:, :, :, None, :]
    fd = p["fd_score"].transpose(0, 1, 4, 2, 3)
    fd_error = np.max(np.abs(analytic-fd), axis=-1)
    fd_step = np.max(np.abs(fd[..., 0, :]-fd[..., 1, :]), axis=-1)
    all_axes = np.asarray(d["bounds"])
    if p["directions"].shape != (13, len(all_axes)):
        raise ValueError("Expected 3 preregistered and 10 coordinate directions")
    plan = json.loads(Path("results/research/route-b/p66-tdcii-lc58-prep/confirmation-plan.json").read_text())
    labels = plan["directions"]
    if not np.array_equal(p["directions"][:3], labels):
        raise ValueError("Changed LC3 directions")
    # Order in the frozen confirmation directions is Galactic, ACC–AST, sound wave.
    metrics = mean_by_center(p, 1)
    layer_rows = []
    for i, contract in enumerate(d["layers"]):
        for j, partition in enumerate(d["splits"]):
            mask = (p["layer"] == i) & (p["split"] == j)
            stats = group_result(mask, p, metrics, fd_error, fd_step)
            fields = ("model_valid", "score", "fd_valid", "fd_score", "fd_loglike", "fd_node_count",
                      "fd_node_valid", "loglike", "relative_tensor_error")
            compare = compression({name:p[name][mask] for name in fields}, limits)
            layer_rows.append(dict(layer=contract["name"], split=partition, weight=contract["weight"],
                                   compression=compare, **stats))
    weighted = {}
    for partition in d["splits"]:
        weighted[partition] = {}
        for model in MODELS:
            rows = [row for row in layer_rows if row["split"] == partition]
            weights = [row["weight"] for row in rows]
            means = {}
            for name in METRICS:
                values = [row["models"][model]["metrics"][name] for row in rows]
                complete = all(value["count"] == row["centers"] for row, value in zip(rows, values))
                means[name] = float(np.dot(weights, [v["mean"] for v in values])) if complete else None
            weighted[partition][model] = means
    all_rows = group_result(np.ones(len(p["theta"]), dtype=bool), p, metrics, fd_error, fd_step)
    checks = compression(p, limits)
    invalid = []
    cap = d["delta_cap"]
    for row, (delta, nodes) in enumerate(zip(p["center_delta"], p["fd_delta"], strict=True)):
        if np.any(delta >= cap) or np.any(nodes >= cap):
            invalid.append(dict(center=row, layer=d["layers"][p["layer"][row]]["name"],
                                split=d["splits"][p["split"][row]], delta=delta.tolist(),
                                cap_crossing_nodes_by_model=(nodes>=cap).sum(axis=(1,2,3)).tolist()))
    with (path/"summary.json").open("w") as f:
        json.dump(dict(pooled=all_rows, strata=layer_rows, design_weighted=weighted, compression=checks,
                       cap_failures=invalid, acc_ast_direction=1, reserved_streams_opened=False),
                  f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(dict(models={key: {k:v for k,v in val.items() if k != "metrics"}
                                  for key,val in all_rows["models"].items()},
                          compression=checks, cap_failures=invalid), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    diagnose(parser.parse_args().evidence)
