"""Read-only R5 held-out initialization diagnostics, with archived episode keys only."""
from pathlib import Path
import gzip
import json
import runpy

import numpy as np
import torch


def const_metrics(mass, gram, truth, weak):
    r = ((mass[None, :] - truth) @ gram.T)[:, weak]
    target = (truth @ gram.T)[:, weak]
    denom = np.maximum(np.square(target).sum(-1), 1e-12)
    return [
        float(np.mean(np.square(np.maximum(r, 0)).sum(-1) / denom)),
        float(np.mean(np.square(np.minimum(r, 0)).sum(-1) / denom)),
    ]


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    torch.set_num_threads(1)
    archive = Path("results/research/route-b/v196-first-parallel/d2-round5/development.json.gz")
    plan = Path("configs/research/route-b/v196-first-parallel/d2-round5-protocol.json")
    import hashlib
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == "1e4a440ea7f8de1e3d0cc3b0258e690e9adf0c3d9fbcf9702b8b40bf34ed497e"
    assert hashlib.sha256(plan.read_bytes()).hexdigest() == "d63f693b2b2e9dae0429990b6703a4c5402f31a379dd568b49950a9e56ba6ab2"
    with gzip.open(archive) as stream:
        data = json.load(stream)
    runner = runpy.run_path("scripts/research/route-b/run-tdcii-v196-d2-round5.py")
    src, cfg = runner["sources"](), json.loads(plan.read_bytes())["settings"]
    lam = cfg["d2"]["lambda"]
    lower, upper = src["old"]["models"]["initial_delta_clip"]
    result = {}
    for family in ("sparse_weak", "mixed_weak"):
        cells = list(src["r3"]["cells"](family, cfg["training"]))
        rows = []
        for row in data["families"][family]:
            cell = cells[int(row["episode_id"].split("-")[1])]
            panel = runner["make_panel"](src, cfg, cell, row["episode_seed"])
            assert panel.fingerprint == row["paired_input_sha256"]
            _, _, ema = src["r3"]["initialize"](src["engine"], panel, cfg, src["old"], src["r2"])
            old = src["r3"]["readout"](src["engine"], ema, panel, cfg)
            bias, clipped, _ = runner["feasible_bias"](src, cfg, panel)
            ema["output_bias"].copy_(torch.from_numpy(bias))
            new = src["r3"]["readout"](src["engine"], ema, panel, cfg)
            gram, weak, truth = panel.gram.numpy(), panel.masks["weak"], panel.mass[panel.readout]
            fit = panel.mass[:cfg["training"]["fit_centers_per_episode"]].mean(axis=0)
            # Synthetic truth lies in this pair basis, so mean truth in the feasible domain
            # minimizes the closed fit-mean QP with zero Gram residual, including singular cases.
            assert np.all((fit >= 0) & (fit <= lam * np.nextafter(cfg["d2"]["delta_cap"], 0)**4))
            floor, ceiling = lam*lower**4, lam*upper**4
            lower_only = np.maximum(fit, floor)
            upper_only = np.minimum(fit, ceiling)
            entry = {
                "step0_original": [np.mean(old[name]) for name in ("excess", "undershoot", "weak_probe")],
                "step0_feasible": [np.mean(new[name]) for name in ("excess", "undershoot", "weak_probe")],
                "old_constant_no_clip": const_metrics(0.5*(fit @ gram.T), gram, truth, weak),
                "old_constant_r5_clip": const_metrics(np.clip(0.5*(fit @ gram.T),floor,ceiling), gram, truth, weak),
                "constant_fit_mean_unclipped": const_metrics(fit, gram, truth, weak),
                "constant_fit_mean_clipped_r5": const_metrics(clipped, gram, truth, weak),
                "constant_fit_mean_lower_clip_only": const_metrics(lower_only, gram, truth, weak),
                "constant_fit_mean_upper_clip_only": const_metrics(upper_only, gram, truth, weak),
                "weak_axis_lower_clip_count": int(np.count_nonzero(fit[weak] < floor)),
                "any_axis_upper_clip_count": int(np.count_nonzero(fit > ceiling)),
            }
            rows.append(entry)
        result[family] = {
            "n_archived_fingerprints_checked": len(rows),
            "metrics": {key: np.mean([r[key] for r in rows], axis=0).tolist() for key in rows[0]},
        }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
