#!/usr/bin/env python3
"""Authenticate exact stable producer partitions and assemble both replacement books."""

import argparse
from hashlib import file_digest,sha256
import json
from pathlib import Path
import struct

import numpy as np


BASE = Path("results/research/route-b")
ORIGINAL = BASE/"v193-step063/source-bank.json"


def require(condition,label):
    if not condition:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def write(path,data):
    with path.open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")


def normalized_dynamic_library(path):
    """Erase only Mach-O job-path, derived UUID and signature bytes before code identity comparison."""
    raw=bytearray(path.read_bytes())
    if raw[:4]!=bytes.fromhex("cffaedfe"):
        return sha256(raw).hexdigest()
    limit,offset=struct.unpack_from("<II",raw,16)
    require(offset+32<=len(raw),"Mach-O load commands exceed file")
    offset=32
    seen=set()
    for _ in range(limit):
        cmd,size=struct.unpack_from("<II",raw,offset)
        require(8<=size and offset+size<=len(raw),"Invalid Mach-O command length")
        if cmd==0xD:  # LC_ID_DYLIB name contains the per-job output path.
            name_offset=struct.unpack_from("<I",raw,offset+8)[0]
            require(24<=name_offset<size and cmd not in seen,"Malformed dylib identity")
            raw[offset+name_offset:offset+size]=bytes(size-name_offset)
            seen.add(cmd)
        if cmd==0x1B:  # LC_UUID derived from non-code path variation.
            require(size==24 and cmd not in seen,"Malformed dylib UUID")
            raw[offset+8:offset+size]=bytes(16)
            seen.add(cmd)
        if cmd==0x1D:  # LC_CODE_SIGNATURE placed past executable segments.
            require(size==16 and cmd not in seen,"Malformed dylib code signature")
            signature,length=struct.unpack_from("<II",raw,offset+8)
            require(signature>=offset+size and signature+length==len(raw),
                    "Unexpected executable signature extent")
            raw[signature:signature+length]=bytes(length)
            seen.add(cmd)
        offset+=size
    require(seen=={0xD,0x1B,0x1D},"Expected stamped Darwin dylib")
    return sha256(raw).hexdigest()


def verified_binaries(root,binary_pins):
    normalized={}
    require(set(binary_pins)=={"tdcii_stable_projection","tdcii_stable_finite_arm"},
            "Unexpected compiled library set")
    for name,pin in binary_pins.items():
        candidates=[(root/(name+suffix)) for suffix in (".dylib",".so")]
        found=[binary for binary in candidates if binary.is_file()]
        require(len(found)==1 and digest(found[0])==pin,"Compiled library differs from registration")
        normalized[name]=normalized_dynamic_library(found[0])
    return normalized


def assemble(args):
    plan=read(args.protocol)
    require(plan["schema"]=="tdcii-v193-step065a-stable-response-repair-v1"
            and plan["new_observation_draws"]==0 and not plan["held_out_physical_confirmation_opened"],
            "Unsafe or unknown stable response scope")
    for p,h in plan["pinned_files"].items():
        require(digest(Path(p))==h,f"Pinned file changed: {p}")
    freeze=digest(args.protocol)
    archive=read(ORIGINAL)
    wanted=set(plan["frozen_replacement_files"])
    expected={item["file"]:(ordinal,item) for ordinal,item in enumerate(archive["coefficient_files"])
              if item["file"] in wanted}
    require(set(expected)==wanted and len(expected)==114, "Scope differs from registered data")
    by_name={}
    partitions=[]
    compiled=None
    sources=None
    for root in args.partition:
        summary_path=root/"partition-result.json"
        registration_path=root/"partition-registration.json"
        summary=read(summary_path)
        registration=read(registration_path)
        require(summary["protocol_sha256"]==registration["protocol_sha256"]==freeze
                and summary["registration_sha256"]==digest(registration_path)
                and summary["runner_sha256"]==registration["runner_sha256"],
                "Partition does not bind producer and frozen protocol")
        require(summary["new_observation_draws"]==registration["new_observation_draws"]==0
                and not summary["original_sha256_gate_passed"]
                and registration["sealed_streams"]==plan["sealed_streams"]
                and registration["legacy_sampling"]==plan["legacy_sampling"],
                "Changed seal state during partitioned measurement")
        require(len(summary["rows"])==summary["batches"]==len(registration["ordinals"])
                and sum(row["count"] for row in summary["rows"])==summary["sources"],
                "Partial partition result")
        source_digest=(registration["runner_sha256"],registration["source_sha256"])
        normalized=verified_binaries(root,registration['binary_sha256'])
        implementation={'source_digest':source_digest,
                        'compiler_flags':registration["compiler_flags"],
                        'compiler':registration["compiler"],'normalized_binary_sha256':normalized}
        if compiled is None:
            compiled=implementation
            sources=source_digest
        require(implementation==compiled,"Different registered implementation across partitions")
        for ordinal,row in zip(registration["ordinals"],summary["rows"],strict=True):
            name=row["file"]
            require(name in expected and name not in by_name and expected[name][0]==ordinal,
                    "Repeated, missing or unregistered partition input")
            item=expected[name][1]
            require(all(item[k]==row[k] for k in ("band_index","count","sha256")) and row["source_count"]==item["count"],
                    "Partition changed catalogue, source count or original binding")
            by_name[name]=(root,row)
        partitions.append({"partition":root.name,"registration_sha256":digest(registration_path),
                           "summary_sha256":digest(summary_path),"batches":summary["batches"],
                           "sources":summary["sources"],"measurement_wall_seconds":summary["wall_seconds"],
                           "binary_sha256":registration["binary_sha256"],
                           "normalized_macho_binary_sha256":normalized})
    require(set(by_name)==wanted and sum(row["source_count"] for _,row in by_name.values())==57251,
            "Did not cover exactly the full 57,251 missing source rows")
    verified={}
    for side in ("a","b"):
        rows=[]
        selected=set()
        directory=args.out/f"producer-{side}"
        directory.mkdir(exist_ok=False,parents=True)
        for name in sorted(wanted):
            root,row=by_name[name]
            source=root/f"producer-{side}"/name
            sha=row[f"stable_{side}_sha256"]
            require(digest(source)==sha, f"Partition payload changed for {side}/{name}")
            destination=directory/name
            destination.parent.mkdir(parents=True,exist_ok=True)
            destination.symlink_to(source.resolve())
            with np.load(source,allow_pickle=False) as file:
                ids=file["source_ids"]
                require(len(np.unique(ids))==len(ids)==row["count"] and not selected.intersection(ids.tolist()),
                        f"Repeated or missing stable {side} catalogue row: {name}")
                selected.update(ids.tolist())
            rows.append({**expected[name][1],"sha256":sha})
        require(len(selected)==57251,"Unique source ID count differs")
        manifest={"schema":"tdcii-v193-step065a-stable-response-bank-producer-v1",
                  "geometry":side.upper(),"protocol_sha256":freeze,"assembly_sha256":digest(Path(__file__)),
                  "archives":partitions,"runner_and_source_sha256":sources,
                  "source_count":len(selected),"coefficient_files":rows,
                  "original_sha256_gate_passed":False,"new_observation_draws":0,
                  "sealed_streams":plan["sealed_streams"],"legacy_sampling":plan["legacy_sampling"]}
        path=directory/"producer-receipt.json"
        write(path,manifest)
        verified[side]=digest(path)
    rows=[by_name[name][1] for name in sorted(wanted)]
    record={"schema":"tdcii-v193-step065a-stable-response-coefficient-comparison-v1",
            "protocol_sha256":freeze,"assembled_manifests":verified,"stable_banks_geometry_source_counts":57251,
            "partitions":partitions,"batch_count":len(rows),
            "source_failures":sum(row["geometry_source_failures"] for row in rows),
            "batch_failures":sum(row["geometry_source_failures"]>0 for row in rows),
            "max_joint_source_relative":max(row["max_geometry_difference_joint_relative"] for row in rows),
            "max_scalar_mp100_control_relative":max(row["scalar_mp100_max_relative"] for row in rows),
            "rows":rows,"whole_source_forward_budget_certified":False,
            "original_sha256_gate_passed":False,"new_observation_draws":0,
            "sealed_streams":plan["sealed_streams"],"legacy_sampling":plan["legacy_sampling"]}
    write(args.receipt,record)
    print(f"Stable replacements assembled: 114 batches, 57251 rows per geometry ({record['source_failures']} failed A/B source gate).",
          flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol",required=True,type=Path)
    p.add_argument("--partition",required=True,nargs="+",type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--receipt",required=True,type=Path)
    args=p.parse_args()
    require(not args.receipt.exists(),"Do not overwrite a stable coefficient comparison")
    assemble(args)
