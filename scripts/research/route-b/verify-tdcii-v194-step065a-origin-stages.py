#!/usr/bin/env python3
"""Hash committed artifacts selected by an immutable A800 status snapshot."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    require(path.is_file() and not path.is_symlink(), f"Not an original file: {path.name}")
    with path.open("rb") as reader:
        result = hashlib.sha256()
        for block in iter(lambda: reader.read(4 * 1024 * 1024), b""):
            result.update(block)
        return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--production", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--center", action="append", required=True)
    args = parser.parse_args()
    require(len(set(args.center)) == len(args.center), "Repeated requested center")
    capture_path = args.snapshot / "status-capture.json"
    capture = json.loads(capture_path.read_bytes())
    manifest = capture["text_sha256"] | capture["binary_sha256_from_checkpoint_catalogs"]
    centers = {}
    for center in args.center:
        require(center in capture["checkpoint_inventory"], f"Unknown center: {center}")
        stages = capture["checkpoint_inventory"][center]["completed_stages"]
        require(stages and stages == ["chart","contraction","coordinates"][:len(stages)],
                f"Missing or out-of-order stage prefix: {center}")
        lane = f"worker-{int(center[2:]) % 2}"
        centers[center] = {}
        for stage in stages:
            relative = PurePosixPath(lane, center, stage)
            name = relative / "checkpoint.json"
            ck = args.production / name
            expected = manifest[f"production/{name}"]
            require(digest(ck) == expected, f"Wrong checkpoint: {name}")
            data = json.loads(ck.read_bytes())
            require(data["center"] == center and data["stage"] == stage, f"Wrong identity: {name}")
            files = {}
            for leaf, pointer in sorted(data["artifacts_sha256"].items()):
                path = PurePosixPath(leaf)
                require(not path.is_absolute() and ".." not in path.parts, f"Invalid artifact: {leaf}")
                member = relative / path
                found = digest(args.production / member)
                require(found == pointer == manifest[f"production/{member}"],
                        f"Wrong artifact: {member}")
                files[leaf] = found
            centers[center][stage] = {"checkpoint_sha256": expected, "files_sha256": files}
    print(json.dumps({"schema":"tdcii-v194-step065a-origin-stage-rehash-v1",
                      "snapshot_capture_sha256":digest(capture_path),
                      "centers":centers}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
