#!/usr/bin/env python3
"""Run hash-registered, non-overlapping 06.5a development A center intervals."""

import argparse
import json
from pathlib import Path

import numpy as np

from tdcii_v193_step065_physical import (
    LEGACY, array_sha, digest, evaluate_center, prepare_context, read, require,
)


DEFAULT = Path("configs/research/route-b/v193-step065a/protocol.json")


def run(protocol, registry, source_bank, out, start=0, stop=None, *,
        tensor=True, scores=False, verify_fd=False, keep_white=False, coefficient_cache=None, only=None, fd_chart="relative"):
    require(verify_fd or fd_chart=="relative","The alternate chart requires derivative mode")
    frozen = read(registry)
    cfg = read(protocol)
    key = frozen["stream"]
    require(key=="development_a" and frozen["scope"]=="independent design feasibility only"
            and set(frozen["sealed"])=={"development_b","confirmation_a","confirmation_b"},
            "Only development A has been authorized")
    require(frozen["protocol_sha256"]==digest(protocol) and frozen["legacy_sampling"]==cfg["legacy_sampling"]==LEGACY,
            "Registry or legacy status changed")
    require(frozen["stream_root"]==cfg["physical_runner"]["stream_roots"][key]
            and frozen["draws_per_center"]==cfg["physical_runner"]["draws_per_center"],
            "Root or denominator differs from the protocol")
    points=frozen["centers"]
    require(len(points)==frozen["registered_centers"] and len({item["id"] for item in points})==len(points),
            "Malformed center registry")
    for index,row in enumerate(points):
        require(row["ordinal"]==index and row["theta_sha256"]==array_sha(row["theta"]),
                "Changed registered center ordinal or coordinates")
    stop = len(points) if stop is None else stop
    require(0<=start<stop<=len(points), "Invalid center interval")
    targets = range(start,stop) if only is None else only
    require(bool(targets) and len(set(targets))==len(targets) and all(start<=i<stop for i in targets),
            "Requested ordinals must be unique and inside the registered interval")
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    context = prepare_context(protocol,source_bank,key,coefficient_cache=coefficient_cache)
    signature = {
        "protocol_sha256":digest(protocol),"registry_sha256":digest(registry),"stream":key,
        "stream_root":context.root,"tensor":tensor,"scores":scores,"verify_fd":verify_fd,"fd_chart":fd_chart,
        "keep_white":keep_white,"source_and_model_custody":context.proofs,"legacy_sampling":LEGACY,
        "held_out_physical_confirmation_opened":False,"draw_order":["G","P"],
        "key_policy":"PCG64 SeedSequence([stream_root, role, global_ordinal, draw_index]); phase rows in fixed source order",
        "runner_sha256":digest(Path(__file__)),
        "physical_module_sha256":digest(Path(evaluate_center.__code__.co_filename)),
    }
    for number in targets:
        row = points[number]
        prefix = f"center-{number:03d}"
        report_path,payload_path = out/(prefix+".json"),out/(prefix+".npz")
        if report_path.exists():
            archived=read(report_path)
            require(archived["custody"]==signature and archived["center"]==row
                    and archived["witness_sha256"]==digest(payload_path), f"Checkpoint mismatch {prefix}")
            print("06.5a existing",prefix,row["layer"],flush=True)
            continue
        require(not payload_path.exists(),f"Uncommitted payload present at {payload_path}")
        audit=verify_fd and row["fixed_y_probe"]
        receipt,arrays=evaluate_center(context,row,int(frozen["draws_per_center"]),tensor=tensor,
                    audit_scores=scores,check_finite_difference=audit,keep_white=keep_white,fd_chart=fd_chart)
        temporary_payload=out/(prefix+".part.npz")
        temporary_report=out/(prefix+".part.json")
        np.savez_compressed(temporary_payload,**arrays)
        receipt.update({"custody":signature,"witness_sha256":digest(temporary_payload),"witness_file":payload_path.name})
        temporary_report.write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
        temporary_payload.replace(payload_path)
        temporary_report.replace(report_path)
        print("06.5a",prefix,row["layer"],f"{receipt['wall_seconds']:.1f}s",flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--protocol",type=Path,default=DEFAULT)
    cli.add_argument("--registry",type=Path,required=True)
    cli.add_argument("--source-bank",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--start",type=int,default=0)
    cli.add_argument("--stop",type=int)
    cli.add_argument("--tensor",action="store_true")
    cli.add_argument("--mode",choices=("endpoints","scores","derivatives"),default="endpoints")
    cli.add_argument("--keep-white",action="store_true")
    cli.add_argument("--fd-chart",choices=("relative","balanced_direct"),default="relative")
    cli.add_argument("--coefficient-cache",type=Path)
    cli.add_argument("--only",type=int,nargs="+",help="Explicit registered ordinal subset")
    args=cli.parse_args()
    run(args.protocol,args.registry,args.source_bank,args.out,args.start,args.stop,tensor=args.tensor,
        scores=args.mode!="endpoints",verify_fd=args.mode=="derivatives",keep_white=args.keep_white,
        coefficient_cache=args.coefficient_cache,only=args.only,fd_chart=args.fd_chart)


if __name__=="__main__":
    main()
