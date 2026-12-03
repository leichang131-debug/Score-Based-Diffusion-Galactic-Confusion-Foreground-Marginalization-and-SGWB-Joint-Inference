#!/usr/bin/env python3
"""Audit P5.4 archive bindings and recompute whitening from a train-only view."""

import argparse
from pathlib import Path
import runpy
import shutil
from tempfile import TemporaryDirectory

import numpy as np

DRIVER = runpy.run_path(str(Path(__file__).resolve().with_name("run-tdcii-p5-cohort.py")))
ROOT, CONFIG = DRIVER["ROOT"], DRIVER["CONFIG"]
read, record, digest = (DRIVER[k] for k in ("read", "record", "fingerprint"))
EVIDENCE = ROOT / "results/research/route-b/p5-tdcii-cohort"


def reject(action, expected):
    try:
        action()
    except ValueError as error:
        if expected not in str(error):
            raise
    else:
        raise ValueError(f"Audit expected a rejection containing: {expected}")


def binding(row, manifest, context):
    return dict(**context, expected_observation_sha256=row["sha256"], expected_role=row["split"],
                expected_seed_namespace=manifest["seed_namespaces"][row["split"]])


def audit_archives(root, manifest, paths, context, bounds):
    from sgwb_diffusion.likelihoods.tdcii_route_b_reference import load_fresh_tdcii_route_b_reference

    checked = {"train": 0, "validation": 0}
    distinct_truths = set()
    for row in manifest["observations"]:
        case, reference = load_fresh_tdcii_route_b_reference(
            *paths, root / row["archive"], row["id"], "P", **binding(row, manifest, context))
        seed = np.random.SeedSequence(row["streams"]["theta"])
        rng = np.random.Generator(np.random.PCG64(seed))
        expected = rng.uniform(bounds[:, 0], bounds[:, 1])
        np.testing.assert_array_equal(case["parameters_true"], expected)
        np.testing.assert_array_equal(reference.prior_bounds, bounds)
        if tuple(expected) in distinct_truths:
            raise ValueError("Repeated registered fit condition")
        distinct_truths.add(tuple(expected))
        checked[row["split"]] += 1
    # Both members were validated by the paired reader during each call.
    return checked


def refit_from_train_only(root, manifest, proof_root, paths, context, cfg):
    from sgwb_diffusion.data.route_b_whitening import FixedWhitening, fit_whitening
    from sgwb_diffusion.data.tdcii_p5_cohort import load_tdcii_fit_member
    from sgwb_diffusion.likelihoods.tdcii_route_b_reference import CHANNEL_BASIS, load_fresh_tdcii_route_b_reference

    rows = [row for row in manifest["observations"] if row["split"] == "train"]
    (proof_root / "train").mkdir()
    for row in rows:
        shutil.copyfile(root / row["archive"], proof_root / row["archive"])
    # Deliberately omit held-out paths, labels and even the locked commitment in
    # this separate view. The registered namespaces remain schema metadata.
    fit_path = proof_root / "fit-manifest.json"
    record(fit_path, {"schema_version": manifest["schema_version"], "scope": manifest["scope"],
                      "seed_namespaces": manifest["seed_namespaces"], "observations": rows})
    fit_hash = digest(fit_path)
    if {p.name for p in proof_root.iterdir()} != {"train", "fit-manifest.json"}:
        raise ValueError("Train-only proof workspace contains unexpected inputs")
    first = rows[0]
    _, stable = load_fresh_tdcii_route_b_reference(
        *paths, proof_root / first["archive"], first["id"], "P", **binding(first, manifest, context))
    shape = stable.data_shape
    anchor = stable.prior_bounds.mean(axis=1)
    chol = np.linalg.cholesky(stable.conditioned_covariance(anchor))
    transform = np.linalg.solve(chol, CHANNEL_BASIS)
    pre = FixedWhitening(transform, np.zeros(shape), shape)
    fit = cfg["whitening"]

    def samples():
        for row in rows:
            case = load_tdcii_fit_member(fit_path, row["id"], fit["training_member"], split="train",
                                         expected_manifest_sha256=fit_hash)
            yield np.moveaxis(pre.apply(case["data/packed_xyz"]), -1, 0)

    empirical = fit_whitening(samples(), fit["mode"], shrinkage=fit["shrinkage"])
    center = np.broadcast_to(empirical.center[..., None], (*shape, 1))
    white = FixedWhitening(empirical.matrix @ transform, np.linalg.solve(transform, center)[..., 0], shape)
    reproduced = proof_root / "whitening.npz"
    white.save(reproduced)
    return white.fingerprint, digest(reproduced)


def audit(root, output):
    from sgwb_diffusion.data.tdcii_p5_cohort import read_tdcii_fit_manifest

    cfg, fresh, handoff, paths, context = DRIVER["inputs"]()
    frozen = read(EVIDENCE / "verification.json")
    expected_manifest = frozen["fit_manifest_sha256"]
    manifest_path = root / "fit-manifest.json"
    manifest = read_tdcii_fit_manifest(manifest_path, expected_sha256=expected_manifest)
    if expected_manifest != digest(EVIDENCE / "fit-manifest.json") or digest(CONFIG) != manifest["config_sha256"]:
        raise ValueError("Checked-out P5.4 configuration or fit manifest differs from the frozen receipt")
    rows, commitments, isolation = DRIVER["registered_archives"](root, cfg, context, fresh)
    if (rows != manifest["observations"] or commitments != frozen["split_commitments"]
            or any(frozen["isolation"][key] != value for key, value in isolation.items())):
        raise ValueError("Split isolation or sealed cohort commitment changed")

    # The fit manifest itself must reject a different digest and an injected
    # locked row even when the altered manifest has a valid new digest.
    reject(lambda: read_tdcii_fit_manifest(manifest_path, expected_sha256="0" * 64), "SHA-256 mismatch")
    with TemporaryDirectory(prefix="tdcii-p54-train-only-") as temp:
        scratch = Path(temp)
        fake = scratch / "tampered-manifest.json"
        locked_namespace = cfg["seed_namespaces"]["locked_test"]
        row = {"id": "tdcii-locked_test-000000", "split": "locked_test", "index": 0,
               "archive": "locked_test/tdcii-locked_test-000000.npz",
               "streams": {"theta": [locked_namespace, cfg["theta_stream"], 0, 0]}}
        record(fake, {**manifest, "observations": [*rows, row]})
        reject(lambda: read_tdcii_fit_manifest(fake, expected_sha256=digest(fake)), "locked member")
        proof = scratch / "isolated"
        proof.mkdir()
        coordinate_hash, file_hash = refit_from_train_only(root, manifest, proof, paths, context, cfg)

    if (coordinate_hash != frozen["whitening"]["coordinate_fingerprint"]
            or file_hash != frozen["whitening"]["file_sha256"]
            or file_hash != digest(EVIDENCE / "whitening-frequency.npz")
            or file_hash != digest(root / "whitening-frequency.npz")):
        raise ValueError("Train-only refit differs from the published whitening")
    bounds = np.asarray(handoff["parameter_contract"]["bounds_code"])
    checked = audit_archives(root, manifest, paths, context, bounds)
    if checked != {key: cfg["counts"][key] for key in ("train", "validation")}:
        raise ValueError("Incomplete fit archive verification")
    record(output, {
        "phase": "P5-TDCII.4", "result": "pass_split_isolation_and_train_only_refit",
        "fit_manifest_sha256": expected_manifest, "frozen_verification_sha256": digest(EVIDENCE / "verification.json"),
        "fit_pairs_with_validated_response_context_and_reconstructed_truth": checked,
        "opposite_law_also_validated": True, "locked_test_commitment": commitments["locked_test"],
        "locked_archive_data_decoded": False, "isolation": isolation,
        "fit_manifest_rejections": ["wrong SHA-256", "locked-test row in an independently hashed manifest"],
        "whitening_refit": {"fit_pairs": cfg["counts"]["train"], "law": cfg["whitening"]["training_member"],
                            "validation_and_locked_archives_in_refit_workspace": 0,
                            "coordinate_fingerprint": coordinate_hash, "file_sha256": file_hash,
                            "byte_identical_to_frozen": True},
        "code_sha256": {str(path.relative_to(ROOT)): digest(path) for path in (
            Path(__file__).resolve(), ROOT / "src/sgwb_diffusion/data/route_b_dataset.py",
            ROOT / "src/sgwb_diffusion/data/tdcii_p5_cohort.py")},
    })
    print("P5.4 audit passed: full fit context, sealed test and train-only whitening replay")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit(args.run_dir, args.output)
