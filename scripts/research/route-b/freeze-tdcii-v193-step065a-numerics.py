#!/usr/bin/env python3
"""Register deterministic 06.5a re-evaluation before physical source replay."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

RESULTS = Path("results/research/route-b")
BASE = RESULTS / "v193-step065a"
CONFIG = Path("configs/research/route-b/v193-step065a/protocol.json")
OUT = CONFIG.parent / "numerical-repair.json"


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=OUT)
    args=cli.parse_args()
    accepted=json.loads((BASE/"decision.json").read_text())
    cfg=json.loads(CONFIG.read_text())
    assert accepted["verified_centers"]==52 and accepted["verified_GP_pairs"]==832
    assert not accepted["eligible_for_06_5b"] and not accepted["held_out_physical_confirmation_opened"]
    assert all(cfg["legacy_sampling"].values())
    names=[
        CONFIG, BASE/"decision.json", BASE/"development-a-registry.json",
        BASE/"SHA256SUMS", BASE/"independent-verification.json",
        RESULTS/"v193-step063/source-bank.json",
        RESULTS/"v193-step063/covariance-bank.json",
        RESULTS/"v193-step0603/spectral-tables.npz",
        RESULTS/"p66-tdcii-lc57/kernel/kernel.npz",
        RESULTS/"v193-step064/frames.npz",
        RESULTS/"v193-step064/training-receipt.json",
        Path("scripts/research/route-b/build-tdcii-v193-step063-source-bank.py"),
        Path("scripts/research/route-b/verify-tdcii-v193-step0603-reference.py"),
    ]
    for name in cfg["pinned_sha256"]:
        if "model-f395-0-" in name:
            names.append(Path(name))
    custody={p.as_posix():digest(p) for p in names}
    report={
        "schema":"tdcii-v193-step065a-numerical-repair-v1",
        "parent_revision":"f76675d6b174ed63a0f251fe1b55ef2d05c7434b",
        "scope":"All 52 archived development-A centers, 4740-dimensional two-day equal-arm original white chart. Deterministic numerical evaluation only.",
        "pinned_sha256":custody,
        "source_count":cfg["foreground"]["source_ids_count"],
        "source_ids_sha256":cfg["foreground"]["source_ids_sha256"],
        "dimension":4740,
        "coordinate_counts":{"diagonal":4740,"mixed":11231430},
        "arms":cfg["method_arms"],
        "seeds":cfg["seeds"],
        "center_count":52,
        "tolerance":cfg["statistics"]["acceptance"]["numeric_moment_relative_max"],
        "positive_guard_rule":"Audit positive reference quantities at <=1e-10 relative. For signed delta use positive scale q+2*abs(c) and guard both terms separately. Guard from floating-point operations and two implementation residuals, never from signed delta. No certificate when a guard cannot be supported.",
        "whitening":"Rebuild original finite-window D with identical XYZ packing, moment planes, spectral inputs and original diagonal equilibration; source factor action uses FP64 block triangular solve or equivalent inverse triangular column action. Prohibit explicit inverse covariance quadratics as the primary physical moment computation.",
        "independent_checks":{
            "all_source_H":"Independently recompute the all-source fourth-double-trace via a second triangular action and phased or analytic norm closure. Deterministic known answers and exact smaller charts. Record all-source and block denominators, per-center discrepancy and residuals.",
            "all_coordinates":"Validate all indices by streamed exact contraction or outward certificate, independently replay same denominators and loss terms for all six frozen arms. Fixed analytic full-tensor and 24-direction historical values preserved with numeric cross-checks where computed.",
            "source_bank":"Regeneration from pinned local assets requires every coefficient, source-ID and moment-plane SHA to match the archived manifests. Run-time fields may vary.",
        },
        "coordinate_rule":{
            "diagonal":"Accumulate every squared-coordinate fourth moment using all whitened sources. Compare q-2c in the fixed 4740-coordinate chart.",
            "mixed":"Use nonnegative phase-atom contributions and include each i<j once. Tightened certificate may use exact phase retention, trace/spectral remainder and positive coordinate contractions. Shared data work may accumulate exact all-source contractions in the same pass.",
            "retained_phase_atom_counts":[1024,4096],
            "fallback":"If a guarded tightened interval contains zero (including either equality), use exact all-source contraction for that endpoint. An exact guarded interval spanning zero stays unresolved. An exact contraction may supersede an already decisive bound, with mode recorded. Never remove a coordinate or center.",
            "no_sampling_or_approximate_coordinates":True,
        },
        "disposition":"Numeric development handoff only. Report discovered tensor or coordinate regressions and retain former results. Axis-weight calibration and rank expansion are assessed after this receipt.",
        "legacy_sampling":accepted["legacy_sampling"],
        "sealed_streams":accepted["sealed_streams"],
        "held_out_physical_confirmation_opened":False,
        "new_observation_draws":0,
    }
    with args.out.open("x") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write("\n")


if __name__=="__main__":
    main()
