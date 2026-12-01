#!/usr/bin/env python3
"""Acquire and verify the pinned TDC II inputs for the Route A/B study."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[2]
RECORD = "17538642"
API = f"https://zenodo.org/api/records/{RECORD}"
RELEASE = f"https://zenodo.org/records/{RECORD}"
FILES = {
    "TDCII2.8_EQ.h5": (658310880, "789a895e552a504b55357e6716cb4b2f"),
    "ComponentParameters.zip": (4943555411, "bfcf4249b10d76cdacfd219d29318879"),
    "one_year_avg_transfer_function_data_equal.pkl": (635781, "b63c24df69519072645079dc5f3760ea"),
    "one_year_avg_transfer_function_data_unequal.pkl": (635781, "791b8b45fd14641b7869c4c752368624"),
}
CATALOGUES = (
    "TDCII1.1/GB_Catalog_Alternative.npy",
    "TDCII1.1/Bright_GB_Catalog_Alternative.npy",
)
BLOCK = 16 * 1024 * 1024


def checksums(path):
    md5, sha256 = hashlib.md5(), hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            md5.update(chunk)
            sha256.update(chunk)
    return {"bytes": path.stat().st_size, "md5": md5.hexdigest(), "sha256": sha256.hexdigest()}


def official_check(path, size, md5):
    entry = checksums(path)
    if (entry["bytes"], entry["md5"]) != (size, md5):
        raise ValueError(f"Official size or MD5 mismatch: {path}")
    return entry


def curl(*args):
    return subprocess.check_output([
        "curl", "--fail", "--location", "--silent", "--show-error", "--retry", "3",
        "--retry-all-errors", "--connect-timeout", "20", "--max-time", "180", *map(str, args),
    ])


def download(target, size, md5, workers):
    url = f"{RELEASE}/files/{target.name}?download=1"
    partial = target.with_name(target.name + ".part")
    if target.exists():
        return official_check(target, size, md5)
    prefix = partial.stat().st_size if partial.exists() else 0
    if prefix > size:
        raise ValueError(f"Partial file exceeds the official size: {partial}")
    if size <= BLOCK and prefix < size:
        curl("--output", partial, url)
    elif prefix < size:
        folder = target.with_name(target.name + ".ranges")
        folder.mkdir(exist_ok=True)
        chunks = [(start, min(start + BLOCK, size) - 1) for start in range(prefix, size, BLOCK)]

        def fetch(bounds):
            start, end = bounds
            filename = folder / f"{start}-{end}"
            if filename.exists() and filename.stat().st_size == end - start + 1:
                return filename
            pending = filename.with_suffix(".tmp")
            headers = curl(
                "--range", f"{start}-{end}", "--dump-header", "-",
                "--max-filesize", end - start + 1, "--output", pending, url,
            ).decode("latin1")
            expected = rf"^content-range: bytes {start}-{end}/{size}\s*$"
            if not re.search(expected, headers, re.M | re.I) or pending.stat().st_size != end - start + 1:
                raise ValueError(f"Incorrect range {start}-{end} for {target.name}")
            pending.rename(filename)
            return filename

        with ThreadPoolExecutor(max_workers=workers) as pool, partial.open("ab") as stream:
            for index, filename in enumerate(pool.map(fetch, chunks), 1):
                with filename.open("rb") as chunk:
                    shutil.copyfileobj(chunk, stream, 8 * 1024 * 1024)
                stream.flush()
                filename.unlink()
                if index % 10 == 0 or index == len(chunks):
                    print(f"{target.name}: {partial.stat().st_size}/{size} bytes", flush=True)
        folder.rmdir()
    entry = official_check(partial, size, md5)
    partial.rename(target)
    return entry


def extract_catalogues(raw, verify_only):
    inventory = {}
    with zipfile.ZipFile(raw / "ComponentParameters.zip") as archive:
        entries = archive.infolist()
        for name in CATALOGUES:
            matches = [entry for entry in entries if entry.filename.endswith("/" + name) or entry.filename == name]
            if len(matches) != 1:
                raise ValueError(f"Expected one official archive member for {name}, found {len(matches)}")
            member = matches[0]
            target = raw / "ComponentParameters" / name
            if not verify_only:
                target.parent.mkdir(parents=True, exist_ok=True)
                partial = target.with_suffix(".npy.part")
                with archive.open(member) as source, partial.open("wb") as destination:
                    shutil.copyfileobj(source, destination, 8 * 1024 * 1024)
                partial.replace(target)
            digest = checksums(target)
            with archive.open(member) as stream:
                sha256 = hashlib.sha256()
                while chunk := stream.read(8 * 1024 * 1024):
                    sha256.update(chunk)
            if digest["bytes"] != member.file_size or digest["sha256"] != sha256.hexdigest():
                raise ValueError(f"Extracted catalogue differs from ZIP member: {target}")
            inventory[name] = {"archive_member": member.filename, "zip_crc32": f"{member.CRC:08x}", **digest}
    return inventory


def save(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw/tdcii-training")
    parser.add_argument("--manifest", type=Path, default=ROOT / "results/research/shared/tdcii-training-inputs/manifest.json")
    parser.add_argument("--official-record", type=Path, help="Use a saved response from the pinned Zenodo API.")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if not args.verify_only:
        args.raw.mkdir(parents=True, exist_ok=True)
    record = json.loads(args.official_record.read_bytes() if args.official_record else curl(API))
    if str(record["id"]) != RECORD:
        raise ValueError("Zenodo record ID is incorrect")
    source = {item["key"]: (item["size"], item["checksum"]) for item in record["files"]}
    absent_bytes = sum(size for name, (size, _) in FILES.items() if not (args.raw / name).exists())
    if not args.verify_only and shutil.disk_usage(args.raw).free < absent_bytes + 2 * 1024**3:
        raise OSError("Insufficient disk space for the selected assets and staging")
    report = {"release": RELEASE, "api": API, "doi": record["doi"], "status": "in_progress", "files": {}}
    for name, (size, md5) in FILES.items():
        if source[name] != (size, f"md5:{md5}"):
            raise ValueError(f"Live metadata differs from the pinned official values: {name}")
        path = args.raw / name
        report["files"][name] = {
            "official_bytes": size, "official_checksum": f"md5:{md5}",
            **(official_check(path, size, md5) if args.verify_only else download(path, size, md5, args.workers)),
        }
        if name == "ComponentParameters.zip":
            report["catalogues"] = extract_catalogues(args.raw, args.verify_only)
        print(f"Verified official size and MD5: {name}", flush=True)
        save(args.manifest, report)
    report["status"] = "pass"
    save(args.manifest, report)


if __name__ == "__main__":
    main()
