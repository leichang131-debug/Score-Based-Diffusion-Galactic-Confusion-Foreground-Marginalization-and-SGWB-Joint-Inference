#!/usr/bin/env python3
"""Split or restore a published pressure archive with byte-for-byte verification."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile


PART_BYTES = 40 * 2**20
READ_SIZE = 2**20
MANIFEST = "physical-parts.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def copy_digest(source, destination, whole, limit, *, require_end):
    """Transmit at most limit bytes and report the part digest and byte count."""
    part = hashlib.sha256()
    remaining = limit
    while remaining:
        block = source.read(min(READ_SIZE, remaining))
        if not block:
            break
        part.update(block)
        whole.update(block)
        destination.write(block)
        remaining -= len(block)
    if require_end:
        require(not source.read(1), "Published part has extra bytes")
    return part.hexdigest(), limit - remaining


def split_file(source, parts_dir):
    """Create all parts and JSON alongside one another through an atomic directory rename."""
    require(source.is_file() and source.stat().st_size > 0, f"Missing archive: {source}")
    require(not parts_dir.exists(), f"Refusing to replace directory: {parts_dir}")
    parts_dir.parent.mkdir(exist_ok=True, parents=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{parts_dir.name}-", dir=parts_dir.parent))
    try:
        entries = []
        whole = hashlib.sha256()
        original_size = source.stat().st_size
        with source.open("rb") as i:
            for index, offset in enumerate(range(0, original_size, PART_BYTES), start=1):
                part_name = f"physical.npz.part-{index:04d}"
                with (stage / part_name).open("wb") as f:
                    expected = min(PART_BYTES,original_size-offset)
                    digest, count = copy_digest(i, f, whole, expected, require_end=False)
                require(count == expected, "Input changed while splitting the archive")
                entries.append(dict(path=part_name, size=count, sha256=digest))
            require(not i.read(1), "Input gained bytes while splitting the archive")
        manifest = dict(format="ordered raw bytes", target="physical.npz", size=original_size,
                        max_part_bytes=PART_BYTES, sha256=whole.hexdigest(), parts=entries)
        (stage / MANIFEST).write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        stage.rename(parts_dir)
        return manifest
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def restore(parts_dir, out):
    """Restore in order and check each part and the full archive before renaming."""
    manifest = json.loads((parts_dir / MANIFEST).read_text())
    entries = manifest["parts"]
    require(manifest["format"] == "ordered raw bytes" and manifest["target"] == "physical.npz"
            and manifest["max_part_bytes"] == PART_BYTES and entries and manifest["size"] > 0,
            "Unrecognized pressure archive part manifest")
    require(len(entries) == (manifest["size"]+PART_BYTES-1)//PART_BYTES
            and sum(row["size"] for row in entries) == manifest["size"], "Incomplete part manifest")
    require(not out.exists(), f"Refusing to replace archive: {out}")
    out.parent.mkdir(exist_ok=True, parents=True)
    pending = None
    whole = hashlib.sha256()
    try:
        with tempfile.NamedTemporaryFile(prefix=f".{out.name}-", dir=out.parent, delete=False) as target:
            pending = Path(target.name)
            for index, row in enumerate(entries, start=1):
                expected_name = f"physical.npz.part-{index:04d}"
                expected_bytes = min(PART_BYTES,manifest["size"]-(index-1)*PART_BYTES)
                require(row["path"] == expected_name and row["size"] == expected_bytes,
                        f"Missing or out-of-order part {index}")
                with (parts_dir / expected_name).open("rb") as source:
                    digest, count = copy_digest(source, target, whole, expected_bytes, require_end=True)
                require(count == row["size"] and digest == row["sha256"], f"Part checksum mismatch: {expected_name}")
        require(pending.stat().st_size == manifest["size"] and whole.hexdigest() == manifest["sha256"],
                "Complete pressure archive checksum mismatch")
        pending.rename(out)
        return manifest
    finally:
        if pending is not None and pending.exists():
            pending.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts-dir", required=True, type=Path)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--split", type=Path, help="Source physical.npz")
    operation.add_argument("--out", type=Path, help="Restored physical.npz")
    args = parser.parse_args()
    if args.split:
        manifest = split_file(args.split, args.parts_dir)
    else:
        manifest = restore(args.parts_dir, args.out)
    print(f"Validated {len(manifest['parts'])} parts, {manifest['size']} bytes, SHA-256 {manifest['sha256']}.")


if __name__ == "__main__":
    main()
