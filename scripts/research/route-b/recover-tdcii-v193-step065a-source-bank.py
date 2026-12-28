#!/usr/bin/env python3
"""Recover 06.3 source assets by archived SHA-256 without altering the freeze."""

import argparse
import json
from pathlib import Path
import shutil
import tempfile

from verify_tdcii_065a_numerical_repair import (
    BASELINE, ROOT_A, digest, read, replay_source_manifest, require,
)


ARCHIVE = ROOT_A.parent/"v193-step063"/"source-bank.json"
CATEGORIES = ("coefficient_files", "moments", "source_ids_file")


def emit(path, data):
    with path.open("x") as handle:
        json.dump(data,handle,indent=2,allow_nan=False)
        handle.write("\n")


def restore_file(original, destination, expected):
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".tdcii-recovery-",dir=destination.parent) as staging:
        tmp = Path(staging)/destination.name
        shutil.copyfile(original,tmp)
        require(digest(tmp)==expected,"Copied file differs from its archive: "+str(destination))
        # Publish a new entry without overwriting an existing destination.
        destination.hardlink_to(tmp)


def recover(lock,archive,origins,destination):
    document = read(archive)
    require(digest(archive)==lock["pinned_sha256"][ARCHIVE.as_posix()],"Frozen source manifest changed")
    require(document["source_count"]==lock["source_count"]
            and document["source_ids_sha256"]==lock["source_ids_sha256"],"Frozen roster changed")
    require(len(document["coefficient_files"])==720 and len(document["moments"])==7,
            "Frozen source file denominator changed")
    summary = {}
    missing = []
    visited = set()
    for category in CATEGORIES:
        entries = [document[category]] if category=="source_ids_file" else document[category]
        rows = []
        for row in entries:
            path = Path(row["file"])
            signature = row["sha256"]
            require(not path.is_absolute() and ".." not in path.parts and path not in visited,
                    "Invalid archive path: "+str(path))
            visited.add(path)
            target = destination/path
            verified = None
            if target.exists():
                if not target.is_file() or digest(target)!=signature:
                    raise ValueError("Existing recovery file needs inspection: "+str(target))
                verified = "verified_previous"
            else:
                for index, origin in enumerate(origins):
                    candidate = origin/path
                    if candidate.is_file() and digest(candidate)==signature:
                        restore_file(candidate,target,signature)
                        verified = f"candidate_{index+1}"
                        break
            if verified is None:
                missing.append(row["file"])
            rows.append({"file":row["file"],"expected_sha256":signature,
                         "recovered":verified is not None,"verified_location":verified})
        summary[category] = {"expected":len(rows),"recovered":sum(x["recovered"] for x in rows),
                             "files":rows}
    complete = not missing
    frozen_manifest = destination/"source-bank.json"
    if frozen_manifest.exists():
        require(complete and digest(frozen_manifest)==digest(archive),"Unverified recovery manifest")
    if complete:
        if not frozen_manifest.exists():
            restore_file(archive,frozen_manifest,digest(archive))
        verification = replay_source_manifest(lock,destination,authenticate_bytes=True)
        require(verification["bytewise_frozen_source_bank_eligible"],"Restored input failed strict verification")
    return {"schema":"tdcii-v193-step065a-exact-source-recovery-v1",
            "archive_manifest_sha256":digest(archive),
            "candidate_labels":{f"candidate_{i+1}":x.name for i,x in enumerate(origins)},
            "complete":complete,"missing_files":missing,"verified_payloads":summary,
            "original_numeric_tolerance":lock["tolerance"],"new_observation_draws":0,
            "sealed_streams":lock["sealed_streams"],"legacy_sampling":lock["legacy_sampling"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate",type=Path,nargs="+",required=True)
    parser.add_argument("--destination",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    require(not args.out.exists(),"Recovery receipt already exists")
    require(all(path.is_dir() for path in args.candidate),"Any candidate directory is missing")
    require(args.destination.resolve() not in {x.resolve() for x in args.candidate},
            "Recovery destination must differ from candidate inputs")
    lock = read(BASELINE.with_name("numerical-repair.json"))
    result = recover(lock,ARCHIVE,args.candidate,args.destination)
    emit(args.out,result)
    print("complete" if result["complete"] else f"partial: {len(result['missing_files'])} files missing")


if __name__=="__main__":
    main()
