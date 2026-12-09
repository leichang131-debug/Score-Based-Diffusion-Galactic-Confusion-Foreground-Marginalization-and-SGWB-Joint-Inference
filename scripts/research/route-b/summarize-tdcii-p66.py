#!/usr/bin/env python3
"""Inventory registered fits and summarize only accepted posterior samples."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from sgwb_diffusion.inference.p66_evidence import require_receipt
from sgwb_diffusion.likelihoods.gaussian import spectrum_components


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def summarize(args):
    roster = json.loads(args.roster.read_text())
    index = json.loads(args.attempts.read_text())
    slots = []
    for slot in roster["slots"]:
        key = "/".join(slot[k] for k in ("id", "cell", "method"))
        paths = index.get(key, [])
        attempts = []
        for path_string in paths:
            path = Path(path_string)
            report = json.loads(path.read_text())
            ident = report["identity"]
            if any(ident[k] != slot[k] for k in ("id", "cell", "method")):
                raise ValueError(f"Unexpected identity for {key}")
            checkpoint = path.with_name("checkpoint.npz")
            if digest(checkpoint) != report["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint changed for {key}")
            verification = path.with_name("verification-receipt.json")
            receipt = None
            if verification.is_file() or (report["passed"] and ident["stage"] == "formal"):
                receipt = require_receipt(path)
            stream = ident.get("rng_plan", {}).get("purpose", "legacy")
            row = dict(stage=ident["stage"], passed=report["passed"], audit_path=str(path),
                       stream=stream,
                       verification_receipt_sha256=digest(verification) if receipt else None,
                       audit_sha256=digest(path), checkpoint_sha256=digest(checkpoint),
                       proposal_sha256=ident["proposal_sha256"], steps=report["steps"],
                       wall_seconds=report["wall_seconds"])
            if report["passed"] and ident["stage"] == "formal":
                group = next(x for x in roster["observations"] if x["id"] == slot["id"])
                theta = np.asarray(args.points[group["index"]])
                with np.load(checkpoint, allow_pickle=False) as data:
                    draws = data["draws"][:,report["warmup"]:].reshape(-1,10)
                if draws.size == 0 or not np.isfinite(draws).all():
                    raise ValueError(f"Empty or invalid retained chain for {key}")
                levels = [.025,.16,.5,.84,.975]
                quantiles = np.quantile(draws, levels, axis=0)
                row.update(quantiles=quantiles.tolist(), signed_median_error=(quantiles[2]-theta).tolist(),
                           absolute_median_error=np.abs(quantiles[2]-theta).tolist(),
                           width_68=(quantiles[3]-quantiles[1]).tolist(),
                           width_95=(quantiles[4]-quantiles[0]).tolist(),
                           inside_68=((theta>=quantiles[1]) & (theta<=quantiles[3])).tolist(),
                           inside_95=((theta>=quantiles[0]) & (theta<=quantiles[4])).tolist())
                if args.frequency:
                    f = np.load(args.frequency, allow_pickle=False)["frequency_hz"]
                    # Block frequency evaluation bounds the memory for large accepted chains.
                    quantile_blocks = []
                    for block in np.array_split(f, max(1,len(f)//16)):
                        spectra = spectrum_components(block[None,:], draws.T[:,:,None])
                        quantile_blocks.append(np.quantile(spectra, levels, axis=1))
                    row.update(spectrum_frequency_hz=f.tolist(),
                               spectrum_quantiles=np.concatenate(quantile_blocks,axis=-1).tolist(),
                               injection_spectrum=spectrum_components(f,theta).tolist())
            attempts.append(row)
        eligible = [r for r in attempts if not r["stream"].startswith("confirm-")]
        state = {stage: ("passed" if any(r["stage"]==stage and r["passed"] for r in eligible)
                         else "failed" if any(r["stage"]==stage for r in eligible) else "pending")
                 for stage in ("pilot","formal")}
        slots.append(dict(key=key, **state, attempts=attempts))
    report = dict(slots=slots, formal_passed=sum(x["formal"]=="passed" for x in slots),
                  formal_failed=sum(x["formal"]=="failed" for x in slots),
                  formal_pending=sum(x["formal"]=="pending" for x in slots))
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("roster","matrix","attempts","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--frequency",type=Path)
    a=parser.parse_args()
    a.points=json.loads(a.matrix.read_text())["fixed_registered_points"]
    summarize(a)
