#!/usr/bin/env python3
"""Stage exact original files and the preregistered replacements for 06.5a."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np


REG = Path("configs/research/route-b/v193-step065a/rebuilt-equivalence.json")
RESULTS = Path("results/research/route-b")
SOURCE = RESULTS/"v193-step063/source-bank.json"
RECOVERY = RESULTS/"v193-step065a-numerical-repair/source-recovery/recovery-inventory.json"
FIELDS = ("columns", "source_rows", "source_ids", "cosine", "sine")


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def stage(src,dst,want):
    require(digest(src)==want, f"Payload failed SHA-256: {src}")
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.is_file():
        require(digest(dst)==want, f"Previously staged file differs: {dst}")
    else:
        dst.symlink_to(src.resolve())
    return want


def record(out,value):
    with out.open("x") as stream:
        json.dump(value,stream,indent=2,allow_nan=False)
        stream.write("\n")


def prepare(path_a,exact,out,override=None,producer_manifest=None):
    plan=read(REG)
    for key,value in plan["pinned_files"].items():
        require(digest(Path(key))==value, f"Frozen artifact changed: {key}")
    archive=read(SOURCE)
    missing=set(read(RECOVERY)["missing_files"])
    canonical_manifest=path_a/"source-bank.json"
    require(digest(canonical_manifest)==plan["freeze_inputs"]["path_a_parent_manifest_sha256"],
            "Selected path-A manifest differs from the registered one")
    canonical=read(canonical_manifest)
    recovered=archive["source_ids_file"]
    if override is not None:
        require(producer_manifest is not None and producer_manifest.is_file(),
                "Need a sealed path-B producer manifest")
        producer=read(producer_manifest)
        require("coefficient_files" in producer,"Unsupported path-B producer manifest")
        supplied={item["file"]:item["sha256"] for item in producer["coefficient_files"]}
        require(len(supplied)==len(producer["coefficient_files"])==114 and
                set(supplied)=={item for item in missing if item.startswith("coefficients/")},
                "Path-B producer did not bind all 114 replacement hashes")
    out.mkdir(parents=True,exist_ok=True)
    stage(exact/recovered["file"],out/recovered["file"],recovered["sha256"])
    roster=np.load(out/recovered["file"],allow_pickle=False)
    roster_hash=sha256(np.ascontiguousarray(roster,dtype="<i8").tobytes()).hexdigest()
    require(len(roster)==218547 and len(np.unique(roster))==len(roster)
            and roster_hash==archive["source_ids_sha256"],"Source ID roster changed")
    visited=np.zeros(len(roster),dtype=bool)
    files=[]
    for registered,rebuilt in zip(archive["coefficient_files"],canonical["coefficient_files"],strict=True):
        name=registered["file"]
        require({k:v for k,v in registered.items() if k!="sha256"}
                =={k:v for k,v in rebuilt.items() if k!="sha256"}, f"Batch changed: {name}")
        if name in missing:
            root,signature=(override,supplied[name]) if override is not None else (path_a,rebuilt["sha256"])
            tag="B" if override is not None else "A"
        else:
            root,signature=exact,registered["sha256"]
            tag="exact"
        stage(root/name,out/name,signature)
        with np.load(out/name,allow_pickle=False) as arr, np.load(path_a/name,allow_pickle=False) as meta:
            col,src,ids,a,b=(arr[k] for k in FIELDS)
            require(np.array_equal(col,meta["columns"]) and np.array_equal(src,meta["source_rows"])
                    and np.array_equal(ids,meta["source_ids"]), f"Source metadata changed: {name}")
            require(src.shape==(registered["count"],) and len(np.unique(src))==len(src)
                    and np.all((src>=0)&(src<len(roster))) and not visited[src].any()
                    and np.array_equal(ids,roster[src]), f"Source row duplication or omission: {name}")
            require(col.ndim==1 and len(np.unique(col))==len(col) and np.all((col>=0)&(col<4740))
                    and a.dtype==b.dtype==np.float64 and a.shape==b.shape==(len(src),len(col))
                    and np.all(np.isfinite(a)) and np.all(np.isfinite(b)), f"Invalid phase payload: {name}")
            visited[src]=True
        files.append({**registered,"sha256":signature,"origin":tag,
                      "archived_sha256":registered["sha256"]})
    require(visited.all() and len(files)==720,"Incomplete source denominator")
    shared=[]
    for plane in archive["moments"]:
        if plane["file"] not in missing:
            stage(exact/plane["file"],out/plane["file"],plane["sha256"])
            shared.append(plane)
    # Covariance validator completes the remaining planes against this input manifest.
    book={k:v for k,v in archive.items() if k not in ("moments","coefficient_files","moment_witness","passed","wall_seconds")}
    book.update({"schema":"tdcii-v193-step065a-staged-rebuilt-coefficients-v1",
                 "equivalence_protocol_sha256":digest(REG),"path":"B" if override is not None else "A",
                 "archived_source_bank_sha256":digest(SOURCE),"exact_archived_byte_authority":False,
                 "producer_manifest_sha256":digest(producer_manifest) if producer_manifest else digest(canonical_manifest),
                 "coefficient_files":files,"exact_planes":shared,
                 "moments":[x for x in archive["moments"]],
                 "new_observation_draws":0,"sealed_streams":plan["sealed_streams"],
                 "legacy_sampling":plan["legacy_sampling"]})
    record(out/"coefficient-manifest.json",book)
    print(f'{book["path"]}: 720 files, {len(roster)} source rows, {len(shared)} exact planes')


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--path-a",type=Path,required=True)
    p.add_argument("--exact",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--override",type=Path)
    p.add_argument("--producer-manifest",type=Path)
    args=p.parse_args()
    prepare(args.path_a,args.exact,args.out,args.override,args.producer_manifest)
