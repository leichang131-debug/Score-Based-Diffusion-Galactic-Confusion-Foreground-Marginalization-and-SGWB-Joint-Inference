#!/usr/bin/env python3
"""Run the frozen v1.9.4 matrix verification on original production charts."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import runpy
import tarfile
from time import perf_counter

import numpy as np
import scipy

import tdcii_v193_step065a_block_factor_product as product


SCRIPTS = Path("scripts/research/route-b")
BASE = SCRIPTS / "verify-tdcii-v194-step065a-local-matrices.py"
ARCHIVE_LEDGER = Path("results/research/route-b/v194-step065a-joint-whitening/archive-ledger.json")
OLD_VERIFICATION = ARCHIVE_LEDGER.with_name("verification.json")
REFERENCE_RECEIPT = ARCHIVE_LEDGER.with_name("local-matrix-verification.json")
INHERITED = runpy.run_path(str(BASE))
RECEIPTS = ("chart/chart.json", "factor/receipt.json", "dominance.json")
PLAN = INHERITED["PLAN"]
SNAPSHOT = INHERITED["SNAPSHOT"]
digest = INHERITED["digest"]
read = INHERITED["read"]
require = INHERITED["require"]


def bind_protocol():
    publication = read(OLD_VERIFICATION)
    published = publication["files_sha256"]
    for path in (BASE, ARCHIVE_LEDGER, REFERENCE_RECEIPT, PLAN):
        require(digest(path) == published[str(path)], f"Prior publication changed: {path}")
    original = read(REFERENCE_RECEIPT)
    for name, expected_hash in original["implementation_sha256"].items():
        require(digest(SCRIPTS / name) == expected_hash, f"Original implementation changed: {name}")
    plan = read(PLAN)
    require(plan["schema"] == "tdcii-v194-step065a-joint-whitening-v1"
            and plan["target"] == "combined", "Protocol differs from the frozen target")
    for path, expected_hash in plan["inputs_sha256"].items():
        require(digest(Path(path)) == expected_hash, f"Registered input changed: {path}")
    require(digest(SNAPSHOT) == plan["inputs_sha256"][str(SNAPSHOT)], "Frozen archive changed")
    return plan, original


def archive_chart(archive, center):
    lane = int(center.removeprefix("a-")) % 2
    production = f"snapshot-20261230-morning/production/worker-{lane}/{center}/"
    prefix = production + "chart/"
    archive_names = set(archive.getnames())
    require(len(archive_names) == len(archive.getnames()), "Repeated archived members")

    def archived_bytes(path):
        entry = archive.getmember(path)
        require(entry.isfile(), f"Invalid archive member: {path}")
        with archive.extractfile(entry) as stream:
            return stream.read()

    archived_checkpoint = archived_bytes(prefix + "checkpoint.json")
    checkpoint = json.loads(archived_checkpoint)
    require(checkpoint["center"] == center and checkpoint["stage"] == "chart",
            "Wrong archived checkpoint")
    terminal = json.loads(archived_bytes(production + "receipt.json"))
    require(terminal["center"] == center and terminal["passed"] is False
            and terminal["stage_checkpoint_sha256"]["chart"] == sha256(archived_checkpoint).hexdigest(),
            "Original failed terminal does not bind the archived chart")
    catalog = checkpoint["artifacts_sha256"]
    records = {}
    for name in RECEIPTS:
        payload = archived_bytes(prefix + name)
        require(sha256(payload).hexdigest() == catalog[name], f"Archive receipt changed: {name}")
        records[name] = json.loads(payload)
    chart, factor = (records[k] for k in ("chart/chart.json", "factor/receipt.json"))
    raw_pins = {f"chart/{name}.npy": sha for name,sha in chart["array_sha256"].items()}
    for target, receipt in factor["targets"].items():
        for name, sha in receipt["outputs"].items():
            raw_pins[f"factor/{target}/{name}"] = sha
    for name, sha in factor["original_inverse_outputs"].items():
        raw_pins[f"factor/{name}"] = sha
    require(all(catalog.get(k) == v for k,v in raw_pins.items()), "Conflicting archived raw hashes")
    selected = sorted(set(raw_pins).union(RECEIPTS, {"checkpoint.json"}))
    pins = {**{key:catalog[key] for key in selected if key != "checkpoint.json"},
            "checkpoint.json": sha256(archived_checkpoint).hexdigest()}
    return records, pins


def parse_charts(items, allowed):
    charts = {}
    for item in items:
        center, delim, path = item.partition("=")
        require(delim and path and center in allowed and center not in charts,
                f"Expected a unique enrolled failure in CENTER=/path form: {item!r}")
        charts[center] = Path(path).resolve(strict=True)
        require(charts[center].is_dir(), "Chart path is not a directory")
    return charts


def write(path, payload):
    with path.open("x") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def execute(bank_root, chart_paths, out, plan, base):
    if out.exists():
        raise FileExistsError(f"Output already exists: {out}")
    resolved_output = out.resolve()
    forbidden = [bank_root.resolve(), *chart_paths.values()]
    require(not any(resolved_output == src or src in resolved_output.parents for src in forbidden),
            "Output is inside a frozen numeric input directory")

    started = perf_counter()
    out.mkdir()
    result = {}
    with tarfile.open(SNAPSHOT, mode="r:gz") as archive:
        expected = {center: archive_chart(archive, center) for center in chart_paths}
    for center, path in chart_paths.items():
        for name in (*RECEIPTS, "checkpoint.json"):
            require(digest(path / name) == expected[center][1][name],
                    f"{center} original JSON bytes disagree with checkpoint: {name}")

    bank,fine,fine_sha,bands,bank_pins = INHERITED["bound_gram"](bank_root,plan)
    stationary = runpy.run_path(str(INHERITED["STATIONARY_CODE"]))
    geometry = runpy.run_path(str(INHERITED["GEOMETRY_CODE"]))
    native,native_info = INHERITED["CORE"]["PART"]["native_engine"](
        INHERITED["NATIVE_CODE"],out / ("covariance.dylib" if platform.system() == "Darwin" else "covariance.so"))
    known = {
        "dot_product": product.known_answer(),
        "direction_geometry": geometry["known_answer"](),
        "stationary_positivity": stationary["check_positive"](
            native, np.array([[2., .375], [.375+2**-40, 1.]])),
    }
    require(all(item["passed" if key != "stationary_positivity" else "positive_definite"]
                for key,item in known.items()), "Inherited known-answer regressions did not pass")
    require(bank_pins == base["frozen_bank_inputs_sha256"], "Original covariance bank fingerprints changed")
    for center,path in chart_paths.items():
        registered,pins = expected[center]
        row = INHERITED["run_center"](center,path,registered,plan,bank,fine,fine_sha,bands,
                                      native,geometry,stationary)
        require(all(row["input_sha256"][name] == value for name,value in pins.items() if name != "checkpoint.json"),
                f"{center} registered raw matrix hashes differ")
        row["archive_chart_checkpoint_sha256"] = pins["checkpoint.json"]
        row["original_terminal_passed"] = False
        write(out / (center+".json"),row)
        result[center] = row
        print(center, row["epsilon_direct_upper"], row["wall_seconds"], flush=True)
    receipt = {
        "schema": base["schema"],
        "protocol_sha256": digest(PLAN),
        "implementation_sha256": {**base["implementation_sha256"],Path(__file__).name:digest(Path(__file__))},
        "source_snapshot_sha256": digest(SNAPSHOT),
        "toolchain": {"python":platform.python_version(),"numpy":np.__version__,
                      "scipy":scipy.__version__,"platform":platform.machine(),"native":native_info},
        "frozen_bank_inputs_sha256":bank_pins,
        "known_answers":known,
        "centers":result,
        "raw_center_count":len(result),
        "missing_matching_raw_center_ids":sorted(set(plan["failed_centers"])-set(result)-set(base["centers"])),
        "scope":"Original production matrices bound by archived checkpoints. This supplements the original failed receipts.",
        "formal_handoff_issued":False,
        "elapsed_seconds":perf_counter()-started,
    }
    write(out / "receipt.json",receipt)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chart", metavar="CENTER=/path/to/chart", action="append", default=[])
    p.add_argument("--manifest-only",action="store_true",
                   help="Print the archive hash manifest of the required files for the selected failures")
    p.add_argument("--center",action="append",default=[], help="Center for --manifest-only")
    p.add_argument("--bank",type=Path)
    p.add_argument("--out",type=Path)
    args = p.parse_args()
    plan,base = bind_protocol()
    allowed = set(plan["failed_centers"])
    if args.manifest_only:
        require(not args.chart and not args.bank and not args.out and
                len(set(args.center)) == len(args.center) > 0 and set(args.center) <= allowed,
                "Supply unique enrolled --center IDs for the manifest")
        with tarfile.open(SNAPSHOT, mode="r:gz") as archive:
            files = {center:archive_chart(archive,center)[1] for center in args.center}
        print(json.dumps(files,indent=2,allow_nan=False))
        return
    require(not args.center and args.chart and args.bank and args.out,
            "Supply --chart, --bank and --out for numeric verification")
    execute(args.bank,parse_charts(args.chart,allowed),args.out,plan,base)


if __name__ == "__main__":
    main()
