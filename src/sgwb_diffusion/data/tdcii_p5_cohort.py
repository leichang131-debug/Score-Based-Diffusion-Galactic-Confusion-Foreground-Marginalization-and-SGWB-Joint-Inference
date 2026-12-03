"""Split-limited member access for the two-day TDC II physical pilot."""

from pathlib import Path

from .route_b_dataset import read_manifest, sha256
from .tdcii_paired_observation import load_tdcii_paired_observation

FIT_SPLITS = ("train", "validation")


def read_tdcii_fit_manifest(path, *, expected_sha256):
    """Open only the frozen fit manifest, which contains no locked members."""
    if sha256(path) != expected_sha256:
        raise ValueError("TDC II fit manifest SHA-256 mismatch")
    manifest = read_manifest(path)
    if (manifest.get("scope") != "tdcii_p5_fit_only"
            or any(row["split"] not in FIT_SPLITS
                   or row["archive"] != f'{row["split"]}/{row["id"]}.npz'
                   or Path(row["id"]).name != row["id"]
                   for row in manifest["observations"])):
        raise ValueError("Invalid TDC II fit manifest or locked member")
    return manifest


def load_tdcii_fit_member(path, realization_id, law, *, split, expected_manifest_sha256):
    """Read one authenticated train or validation member with its injection truth."""
    if split not in FIT_SPLITS:
        raise ValueError("TDC II fit reader supports only train and validation")
    manifest = read_tdcii_fit_manifest(path, expected_sha256=expected_manifest_sha256)
    row = next((row for row in manifest["observations"]
                if row["id"] == realization_id and row["split"] == split), None)
    if row is None:
        raise ValueError("TDC II fit member is absent from the requested split")
    return load_tdcii_paired_observation(
        Path(path).parent / row["archive"], realization_id, law, expected_sha256=row["sha256"],
        expected_role=split, expected_seed_namespace=manifest["seed_namespaces"][split],
    )
