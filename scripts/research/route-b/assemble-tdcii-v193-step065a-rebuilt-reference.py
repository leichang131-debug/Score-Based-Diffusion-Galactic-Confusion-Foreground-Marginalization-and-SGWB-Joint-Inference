#!/usr/bin/env python3
"""Bind independently archived covariance planes to rebuilt coefficient payloads."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--receipt",type=Path,required=True)
    p.add_argument("--planes",type=Path,required=True)
    a=p.parse_args()
    staged=a.root/"coefficient-manifest.json"
    document=read(staged)
    receipt=read(a.receipt)
    require(receipt["input_coefficient_manifest_sha256"]==digest(staged),"Coefficients not bound by receipt")
    require(receipt["protocol_sha256"]==document["equivalence_protocol_sha256"]
            and receipt["verified_coefficient_count"]==720 and receipt["verified_source_count"]==218547
            and len(receipt["bands"])==7,"Wrong covariance receipt or incomplete denominator")
    for plane,outcome in zip(document["moments"],receipt["bands"],strict=True):
        target=a.root/plane["file"]
        source=a.planes/plane["file"]
        require(outcome["file"]==plane["file"] and outcome["band_index"]==plane["band_index"]
                and digest(source)==outcome["output_sha256"],"Plane does not match certified staging")
        if target.exists():
            require(digest(target)==outcome["output_sha256"],"Existing plane changed")
        else:
            target.symlink_to(source.resolve())
        plane["sha256"]=outcome["output_sha256"]
    document["coefficient_files"]=[{k:v for k,v in x.items() if k not in ("origin","archived_sha256")}
                                   for x in document["coefficient_files"]]
    document["schema"]="tdcii-v193-step065a-rebuilt-reference-v1"
    document["covariance_receipt_sha256"]=digest(a.receipt)
    document["original_custody_gate_passed"]=False
    document["covariance_subgate_passed"]=receipt["all_seven_band_metrics_pass"]
    document["complete_for_diagnostic_replay"]=True
    with (a.root/"source-bank.json").open("x") as f:
        json.dump(document,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
