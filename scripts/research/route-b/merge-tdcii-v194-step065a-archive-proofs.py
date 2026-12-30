#!/usr/bin/env python3
"""Combine explicitly pinned a-008 and a-022 matrix proofs for JSON-only replay."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path


REPLAY = Path("scripts/research/route-b/replay-tdcii-v194-step065a-archived-originals.py")
PLAN = Path("configs/research/route-b/v194-step065a-joint-whitening/protocol.json")
RESULTS = Path("results/research/route-b/v194-step065a-joint-whitening")
STATUS = "status-capture.json"
CENTERS = ("a-008", "a-022")


def check(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def run(args):
    reg = load(args.registration)
    status = load(args.status)
    plan_sha = sha(PLAN)
    check(reg["schema"] == "tdcii-v194-step065a-original-host-replay-registration-v1"
          and reg["protocol_sha256"] == plan_sha and set(reg["matrix_pins"]) == set(CENTERS),
          "Wrong sealed original-host registration")
    check(reg["implementation_sha256"][REPLAY.name] == sha(REPLAY), "Replay implementation changed")
    check(status["schema"] == "tdcii-v194-step065a-compact-status-v1", "Wrong current compact snapshot")
    matrix_inputs, receipts, models = {}, {}, {}
    for center in CENTERS:
        root = args.outputs / center
        matrix = root / "matrix-receipt.json"
        item = load(matrix)
        pins = reg["matrix_pins"][center]
        check(item["schema"] == "tdcii-v194-step065a-local-raw-matrix-verification-v1"
              and item["compact_registration_sha256"] == sha(args.registration)
              and item["protocol_sha256"] == plan_sha and item["source_snapshot_sha256"] == reg["source_snapshot_sha256"]
              and item["implementation_sha256"] == reg["implementation_sha256"]
              and item["formal_handoff_issued"] is False and item["raw_center_count"] == 1
              and set(item["centers"]) == {center}, f"Wrong sealed evidence for {center}")
        row = item["centers"][center]
        check(row["archive_chart_checkpoint_sha256"] == pins["checkpoint.json"]
              and row["original_terminal_passed"] is False and row["matching_reconstructed_covariance"] is True
              and 0 <= row["epsilon_direct_upper"] < 1
              and row["stationary_positivity"]["positive_definite"] is True
              and row["kappa"] == 1.0 and set(row["q_direction_by_model"]) == set(reg["model_spec"]["models"]),
              f"Wrong direct matrix certificate for {center}")
        prefix = f"production/worker-{int(center[2:]) % 2}/{center}/chart"
        for name, digest in pins.items():
            m = status["binary_sha256_from_checkpoint_catalogs"] if Path(name).suffix in {".npy",".npz",".dylib",".so"} else status["text_sha256"]
            check(m.get(f"{prefix}/{name}") == digest, f"Current compact matrix fingerprint differs at {center}/{name}")
        receipt_dir = root / "local-replays" / center
        certificate = receipt_dir / "receipt.json"
        registration = receipt_dir / "registration.json"
        field = load(certificate)
        check(field["protocol_sha256"] == plan_sha and field["registration_sha256"] == sha(registration)
              and field["center"] == center and field["bank"] == "A", f"Wrong directional replay for {center}")
        matrix_inputs[center] = sha(matrix)
        receipts[center] = {"registration": sha(registration), "receipt": sha(certificate)}
        models[center] = row
    with args.out.open("x") as f:
        json.dump({"schema": "tdcii-v194-step065a-local-raw-matrix-verification-v1",
                   "protocol_sha256": plan_sha, "selection": list(CENTERS),
                   "registration_sha256": sha(args.registration), "status_capture_sha256": sha(args.status),
                   "implementation_sha256": reg["implementation_sha256"],
                   "source_matrix_proof_sha256": matrix_inputs, "source_direction_receipt_sha256": receipts,
                   "centers": models, "raw_center_count": len(models),
                   "scope": "a-008 and a-022 original SHA-256 matrix evidence included in compact replay",
                   "formal_handoff_issued": False}, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("status", "registration", "outputs", "out"):
        parser.add_argument("--"+arg, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
