#!/usr/bin/env python3
"""Prove the cached endpoint path reproduces the canonical draw and all shared arrays."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import re

import numpy as np


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def verify(canonical, cached):
    a,b = [json.loads(p.read_text()) for p in (canonical,cached)]
    links = {}
    for name in ("protocol_sha256","registry_sha256","stream","stream_root","legacy_sampling",
                 "held_out_physical_confirmation_opened","draw_order","key_policy"):
        if a["custody"][name]!=b["custody"][name]:
            raise ValueError(f"Changed registered invariants {name}")
        links[name]=a["custody"][name]
    for key in ("center","draw_blocks","raw_GP_sha256","windows","independent_source_count"):
        if a[key]!=b[key]:
            raise ValueError(f"Changed shared row {key}")
    paths = [base.parent / row["witness_file"] for base,row in zip((canonical,cached),(a,b),strict=True)]
    for path,row in zip(paths,(a,b),strict=True):
        if digest(path)!=row["witness_sha256"]:
            raise ValueError(f"Unverified witness file {path}")
    with np.load(paths[0],allow_pickle=False) as first, np.load(paths[1],allow_pickle=False) as second:
        if not set(second.files)<=set(first.files):
            raise ValueError("New endpoint path added unregistered arrays")
        for name in second.files:
            if first[name].dtype!=second[name].dtype or not np.array_equal(first[name],second[name]):
                raise ValueError(f"Changed shared array {name}")
        old_only = sorted(set(first.files)-set(second.files))
        if not all(re.search(r"__(galactic_A2_alpha2|acc_ast|sound_wave)__", name) for name in old_only):
            raise ValueError("Optional fast path removed an endpoint array")
        return {"verified_shared_config":links,
                "identical_shared_witness_arrays":len(second.files),
                "additional_canonical_analytic_score_arrays":len(old_only),
                "identical_shared_raw_sha256":a["raw_GP_sha256"],
                "identical_window_tensor_and_likelihood_summaries":True,
                "center":a["center"]["id"],"canonical_receipt_sha256":digest(canonical),
                "cached_receipt_sha256":digest(cached),
                "canonical_wall_seconds":a["wall_seconds"],"cached_endpoint_wall_seconds":b["wall_seconds"],
                "cache_manifest_sha256":b["custody"]["source_and_model_custody"]["coefficient_cache_manifest_sha256"],
                "canonical_runner_sha256":a["custody"]["runner_sha256"],
                "cached_runner_sha256":b["custody"]["runner_sha256"],
                "canonical_module_sha256":a["custody"]["physical_module_sha256"],
                "cached_module_sha256":b["custody"]["physical_module_sha256"],"passed":True}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--canonical",type=Path,required=True)
    ap.add_argument("--cached",type=Path,required=True)
    args=ap.parse_args()
    report=verify(args.canonical,args.cached)
    report["verifier_sha256"]=digest(Path(__file__))
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
