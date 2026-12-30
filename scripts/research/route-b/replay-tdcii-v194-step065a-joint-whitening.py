#!/usr/bin/env python3
"""Replay the frozen directional witnesses from local arrays in a new directory."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import runpy
from tarfile import open as open_archive
from types import FunctionType, SimpleNamespace

SCRIPTS = Path("scripts/research/route-b")
CONTROLS = Path("results/research/route-b/v193-step065a-development-reference")


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def require(value, message):
    if not value:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("protocol", "control-runtime", "production-runtime", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--center", required=True)
    args = parser.parse_args()
    protocol = load(args.protocol)
    require(protocol["schema"] == "tdcii-v194-step065a-joint-whitening-v1", "Wrong protocol")
    for path, expected in protocol["inputs_sha256"].items():
        require(sha(Path(path)) == expected, f"Frozen input changed: {path}")
    center = args.center
    bank = args.control_runtime / "primary"
    manifest = bank / "source-bank.json"
    bank_hash = sha(manifest)
    fine = bank / "fine/receipt.json"
    require(bank_hash == protocol["rebuilt_source_manifest_sha256"], "Bank changed")
    members = ("chart/chart.json", "factor/receipt.json", "dominance.json")
    if center in protocol["control_centers"]:
        raw = args.control_runtime / "charts" / center / "A"
        evidence = CONTROLS / "charts" / center / "A"
        expected_hashes = {name: sha(evidence/name) for name in members}
    elif center in protocol["failed_centers"]:
        lane = f"worker-{int(center[-3:])%2}"
        raw = args.production_runtime / "production" / lane / center / "chart"
        snapshot = next(p for p in protocol["inputs_sha256"] if p.endswith("snapshot-20261230-morning.tar.gz"))
        prefix = f"snapshot-20261230-morning/production/{lane}/{center}/chart/"
        with open_archive(snapshot) as archive:
            expected_hashes = {name: sha256(archive.extractfile(prefix+name).read()).hexdigest()
                               for name in members}
    else:
        raise ValueError("Center outside the seven enrolled B4 controls")
    for name, expected in expected_hashes.items():
        require(sha(raw/name) == expected, f"Wrong local center evidence: {name}")
    chart, factor, dominance = (load(raw/name) for name in members)
    require([chart["center"],factor["center"],dominance["center"]] == [center]*3
            and chart["dimension"] == protocol["dimension"]
            and chart["bank_manifest_sha256"] == dominance["bank_manifest_sha256"] == bank_hash
            and chart["fine_gram_sha256"] == sha(fine)
            and chart["stationary_sha256"] == dominance["stationary_sha256"]
            and factor["chart_receipt_sha256"] == dominance["chart_receipt_sha256"] == expected_hashes[members[0]]
            and dominance["factor_receipt_sha256"] == expected_hashes[members[1]],
            "Chart lineage disagrees")
    for key, expected in chart["array_sha256"].items():
        require(sha(raw/"chart"/(key+".npy")) == expected, f"Input chart array changed: {key}")
    require(chart["fine_gram_bundle_sha256"] ==
            [sha(bank/"fine"/f"band-{i:02d}.npy") for i in range(7)], "Fine Gram changed")
    args.out.mkdir(parents=True, exist_ok=False)
    reg = {"protocol_sha256": sha(args.protocol), "mode": "joint-whitening-local-replay",
           "center": center, "bank": "A", "thresholds":protocol["inherited_thresholds"],
           "input_sha256": expected_hashes, "bank_sha256": bank_hash, "fine_gram_sha256": sha(fine)}
    (args.out/"registration.json").write_text(json.dumps(reg, indent=2)+"\n")
    old = runpy.run_path(str(SCRIPTS/"replay-tdcii-v193-step065a-repaired-whitening.py"))
    run = old["run"]
    combined = FunctionType(run.__code__, {**run.__globals__, "TARGETS": ("combined",)}, "combined_run")
    combined(SimpleNamespace(out=args.out, chart=raw/"chart", factor=raw/"factor", source=bank,
                             scope="formal", contract_native=SCRIPTS/"tdcii_direction_eft.c"),
             reg, {"chart":chart,"factor":factor,"dominance":dominance,"bank":load(manifest)})


if __name__ == "__main__":
    main()
