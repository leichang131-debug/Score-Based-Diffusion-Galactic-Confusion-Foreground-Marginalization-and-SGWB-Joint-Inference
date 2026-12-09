#!/usr/bin/env python3
"""Compare three independently verified streams on one frozen P6.6.6 proposal."""
import argparse
from itertools import combinations
from pathlib import Path

import arviz as az
import numpy as np

from sgwb_diffusion.inference.p66_evidence import digest, read, require_receipt, write_receipt

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/research/route-b/tdcii-p66-joint-confirmation.json"


def calculate(draws, plan):
    estimates = {}
    for i in range(draws.shape[-1]):
        for q in plan["quantiles"]:
            x = draws[..., i]
            estimates[f"parameter/{i}/quantile/{q}"] = (
                float(np.quantile(x, q)), float(az.mcse(x, method="quantile", prob=q)))
    events = {f"log_fp/{cut}": draws[..., 9] < cut for cut in plan["fp_cuts"]}
    for row in plan["joint_events"]:
        axis, cut, fp = row["axis"], row["cut"], row["fp_cut"]
        events[f"joint/{axis}/{cut}/{fp}"] = (draws[..., axis] < cut) & (draws[..., 9] < fp)
    for label, event in events.items():
        estimates[label] = (float(event.mean()),
                            float(az.mcse(event.astype(float), method="mean"))
                            if event.any() and not event.all() else None)
    return {k: (x, y if y is not None and np.isfinite(y) else None)
            for k, (x, y) in estimates.items()}


def verify(attempt, output):
    cfg = read(CONFIG)
    rec, estimates = {}, {}
    for stream in cfg["streams"]:
        root = attempt if stream == "production" else attempt / stream
        audit = root / "formal/audit.json"
        r = require_receipt(audit)
        if r["stage"] != "formal" or r["identity"]["rng_plan"]["purpose"] != stream:
            raise ValueError(f"Unexpected {stream} record")
        rec[stream] = dict(passed=r["passed"], identity=r["identity"], steps=r["steps"],
                           wall_seconds=r["wall_seconds"], full_calls=r["full_calls"],
                           checkpoint_sha256=r["checkpoint_sha256"],
                           verification_receipt_sha256=digest(audit.with_name("verification-receipt.json")))
        if r["passed"]:
            with np.load(audit.with_name("checkpoint.npz"), allow_pickle=False) as chain:
                estimates[stream] = calculate(chain["draws"][:, read(audit)["warmup"]:], cfg)
    for field in ("receipt_sha256", "proposal_sha256", "protocol_sha256", "implementation_sha256"):
        if len({r["identity"][field] for r in rec.values()}) != 1:
            raise ValueError(f"Frozen identity changed across streams: {field}")
    if (len({r["identity"]["rng_plan"]["plan_sha256"] for r in rec.values()}) != 1
            or len({r["identity"]["rng_plan"]["master_seed"] for r in rec.values()}) != len(rec)):
        raise ValueError("Independent confirmation seed binding differs")
    pairs = {}
    for (left, a), (right, b) in combinations(estimates.items(), 2):
        pairs[f"{left}/{right}"] = {}
        for name, (x, se_x) in a.items():
            y, se_y = b[name]
            combined = float(np.hypot(se_x,se_y)) if se_x is not None and se_y is not None else None
            diff = abs(x-y)
            pairs[f"{left}/{right}"][name] = dict(difference=diff, combined_mcse=combined,
               passed=combined is not None and diff<=cfg["agreement_max_combined_mcse_multiple"]*combined)
    passed = len(estimates)==len(rec) and all(x["passed"] for p in pairs.values() for x in p.values())
    write_receipt(output, dict(config_sha256=digest(CONFIG), streams=rec, estimates=estimates,
                               comparisons=pairs, passed=passed))
    print("Independent stream agreement", passed, flush=True)
    return passed


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("attempt",type=Path)
    cli.add_argument("--output",type=Path,required=True)
    args = cli.parse_args()
    raise SystemExit(not verify(args.attempt,args.output))
