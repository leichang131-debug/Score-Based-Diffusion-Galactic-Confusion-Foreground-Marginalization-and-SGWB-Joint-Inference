#!/usr/bin/env python3
"""Verify full-population archived actions and alternate source traversal."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def expect(ok, label):
    if not ok:
        raise ValueError(label)


def max_rel(a, b):
    denominator = np.linalg.norm(b)
    return float(np.linalg.norm(a-b)/denominator) if denominator else float(np.any(a != b))


def load(root, protocol_hash, scope):
    receipt = root/"streamed-actions.json"
    archive = root/"streamed-actions.npz"
    data = json.loads(receipt.read_text())
    expect(data["protocol_sha256"] == protocol_hash and data["passed"]
           and data["artifact_sha256"] == sha(archive)
           and data["source_ids_sha256"] == scope["source_ids_sha256"]
           and data["source_count"] == scope["row_count"]
           and data["source_writes_min"] == data["source_writes_max"] == 1,
           "Frozen source scope or factor-action artifact changed")
    with np.load(archive,allow_pickle=False) as raw:
        return data,{k:raw[k] for k in raw.files}


def verify(protocol_path, forward, reverse):
    frozen = json.loads(protocol_path.read_text())
    scope = frozen["canonical_guard_pool"]
    protocol_hash = sha(protocol_path)
    first, a = load(forward,protocol_hash,scope)
    second, b = load(reverse,protocol_hash,scope)
    for key in ("coefficients_G_sha256","coefficients_P_sha256","source_count",
                "archived_projected_kernel_sha256"):
        expect(first[key]==second[key], f"Changed identity when reordering {key}")
    n = frozen["observational_layout"]["full_real_dimension"]
    dims = {
        "covariance_actions": (3,3,n),
        "moments_by_band": (7,3,n),
        "diagonal_by_band": (7,n),
        "raw_projected_covariance": (7,60,60),
        "observations": (3,2,4,n),
    }
    tol = frozen["acceptance"]["same_support_reorder_max_relative"]
    deviations = {}
    for field, shape in dims.items():
        x, y = a[field], b[field]
        expect(x.shape == y.shape == shape and np.isfinite(x).all() and np.isfinite(y).all(),
               f"Incomplete {field}")
        deviations[field] = max_rel(x,y)
    for field in ("probes","bins","projection","source_count_per_band",
                  "source_band_indices","theta_gb","power_ratio"):
        np.testing.assert_array_equal(a[field],b[field])
    expect(np.sum(a["source_count_per_band"]) == scope["row_count"], "Incomplete per-band source rosters")
    expect(np.all(a["diagonal_by_band"] >= 0), "Covariance variance negative")
    # Reconstruct each case-specific action independently from the band cache.
    pieces = a["moments_by_band"]
    reconstructed = np.stack([np.add.reduce([piece * w for piece,w in zip(pieces, power, strict=True)])
                              for power in a["power_ratio"]])
    deviations["weighted_action_additive_reconstruction"] = max_rel(reconstructed,a["covariance_actions"])
    historical = Path("results/research/route-b/p66-tdcii-lc57/kernel/kernel.npz")
    expect(sha(historical) == first["archived_projected_kernel_sha256"], "Known answer changed")
    with np.load(historical,allow_pickle=False) as raw:
        known = raw["band_covariance"]
    deviations["archived_60d_covariance"] = max(
        max_rel(now, before) for now,before in zip(a["raw_projected_covariance"],known,strict=True))
    expect(max(deviations.values()) <= tol, f"Reorder known-answer or action check failed: {deviations}")
    expect(min(first["cross_day_action_norm_by_band"]) > 0 and
           max(first["cross_core_action_norm_by_band"]) > 0,
           "No exercised cross-block covariance action")
    return dict(
        passed=True, protocol_sha256=protocol_hash,
        archive_sha256=first["artifact_sha256"], reverse_archive_sha256=second["artifact_sha256"],
        forward_receipt_sha256=sha(forward/"streamed-actions.json"),
        reverse_receipt_sha256=sha(reverse/"streamed-actions.json"),
        relative_l2_errors=deviations, physical_observation_scope="two days equal arm, 395 bins",
        independent_confirmation_opened=False, source_ids=scope["row_count"],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--protocol",type=Path,required=True)
    cli.add_argument("--forward",type=Path,required=True)
    cli.add_argument("--reverse",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    opts = cli.parse_args()
    result = verify(opts.protocol,opts.forward,opts.reverse)
    with opts.output.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
    print("PASS two full-population traversals and projected covariance archive")
