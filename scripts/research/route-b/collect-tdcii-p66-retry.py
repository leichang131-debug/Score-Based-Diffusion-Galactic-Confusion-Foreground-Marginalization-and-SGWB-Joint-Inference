#!/usr/bin/env python3
"""Retrieve completed A800 P6.6 retry artifacts in resumable, checksummed blocks."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import re
import shlex
import subprocess

BLOCK = 32768
KEYS = ("G-B-linear","G-B-affine-VP","P-B-affine-VP","G-Hybrid","P-Hybrid")
REMOTE_LIST = """
from hashlib import sha256
import json
from pathlib import Path
import sys
root=Path(sys.argv[1])
rows=[]
for key in sys.argv[2:]:
    for stage in ("restart","formal-first-budget","formal"):
        folder=root/key/stage
        audit=folder/"audit.json"
        checkpoint=folder/"checkpoint.npz"
        if not audit.is_file() or not checkpoint.is_file():
            continue
        raw=audit.read_bytes()
        d=json.loads(raw)
        if stage=="formal" and d["extend_eligible"]:
            continue
        archive=checkpoint.read_bytes()
        if sha256(archive).hexdigest()!=d["checkpoint_sha256"]:
            continue
        files=[(checkpoint,archive),(audit,raw)]
        if stage=="restart":
            ref=root/key/"continuous/checkpoint.npz"
            files.append((ref,ref.read_bytes()))
        for path,data in files:
            rows.append({"key":key,"path":str(path),"relative":str(path.relative_to(root/key)),
                         "size":len(data),"sha256":sha256(data).hexdigest()})
print(json.dumps(rows))
"""


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def collect(args):
    ssh = ["ssh", "-S", str(args.socket), "-o", "BatchMode=yes",
           "-o", "ConnectTimeout=8", args.host]

    def read(command, data=None):
        remote = "cd " + shlex.quote(args.deployment) + " && " + command
        return subprocess.run([*ssh, remote], input=data, stdout=subprocess.PIPE,
                              timeout=30, check=True).stdout

    index = shlex.join(["python3", "-", args.batch, *KEYS])
    rows = json.loads(read(index, REMOTE_LIST.encode()))
    for row in rows:
        key = row["key"]
        relative = Path(row["relative"])
        if key not in KEYS or len(relative.parts) != 2 or relative.parts[0] not in {
                "continuous", "restart", "formal-first-budget", "formal"} or relative.name not in {
                    "audit.json", "checkpoint.npz"}:
            raise ValueError("Unexpected artifact in the A800 response")
        destination = args.output / f"{key}-{args.batch}" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        expected = row["sha256"]
        remote = f"{args.batch}/{key}/{relative.as_posix()}"
        if remote != row["path"] or not re.fullmatch("[0-9a-f]{64}", expected):
            raise ValueError("Invalid path or checksum in the A800 response")
        if destination.is_file():
            if digest(destination) != expected:
                raise ValueError(f"An archived artifact changed: {remote}")
            continue
        partial = destination.with_name(destination.name + ".part")
        with partial.open("ab") as stream:
            offset = stream.tell()
            if offset > row["size"] or (offset < row["size"] and offset % BLOCK):
                raise ValueError(f"Invalid saved transfer offset: {partial}")
            while offset < row["size"]:
                data = read(f"dd if={shlex.quote(remote)} bs={BLOCK} skip={offset // BLOCK} count=1 status=none")
                if len(data) != min(BLOCK, row["size"] - offset):
                    raise ValueError(f"Unexpected transfer block length: {remote}")
                stream.write(data)
                offset += len(data)
        if digest(partial) != expected:
            partial.rename(partial.with_suffix(".bad-checksum"))
            raise ValueError(f"SHA-256 mismatch after transfer: {remote}")
        partial.rename(destination)
        print(destination, expected, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--deployment", required=True)
    parser.add_argument("--batch", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"retry-[0-9]{8}[-a-zA-Z0-9]*", args.batch):
        parser.error("Invalid batch name")
    collect(args)
