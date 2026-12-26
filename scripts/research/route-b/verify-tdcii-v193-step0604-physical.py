#!/usr/bin/env python3
"""Bind exact 06.0.4 covariance generation to frozen inputs and replay ratios."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


PROTOCOL = Path("configs/research/route-b/v193-step0604/protocol.json")
HISTORICAL = Path("results/research/route-b/p66-tdcii-lc54")
GENERATOR = Path("scripts/research/route-b/build-tdcii-v193-step0604-physical.py")
PARENT_DENSE = Path("results/research/route-b/v193-step0603/dense-reference.npz")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, label):
    if not condition:
        raise ValueError(label)


def info(path):
    return json.loads(path.read_text())


def array_digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def pair_max(a, b):
    return float(np.ptp(a - b, axis=0).max())


def maximum_abs(a,b):
    return float(np.abs(a-b).max())


def verify(protocol, location, generator, matrix_files=None):
    cfg = info(protocol)
    parents = cfg["pinned_sha256"]
    for name, expected in parents.items():
        require(digest(Path(name)) == expected, f"Frozen artifact changed: {name}")
    inherited = info(Path(cfg["parent_decision"]))
    require(inherited["passed"] and inherited["eligible_for_06_0_4"]
            and inherited["legacy_sampling"] == cfg["legacy_sampling"], "Parent stage admission")
    raw = location / "raw-reference.npz"
    physical = location / "physical-reference.json"
    base = info(physical)
    require(base["passed"] and not base["independent_physical_confirmation_opened"]
            and base["legacy_sampling"] == cfg["legacy_sampling"], "Reference receipt scope")
    require(digest(raw) == base["raw_reference_sha256"]
            and digest(generator) == base["script_sha256"], "Reference data/runner hash")
    require(all(parents[key] == expected for key, expected in base["pinned_input_sha256"].items()),
            "Computed materials differ from registration")
    old = info(HISTORICAL/"generator.json")
    require(base["source_count"] == old["source_count"]
            and base["source_ids_sha256"] == old["source_rows_sha256"], "Source pool differs from LC5.4")
    require(max(base["source_checks"].values()) <= 1e-10, "Source covariance replay")
    expected_names = ["anchor.npy",*(f"cov-{i}.npy" for i in cfg["uncompressed"]["physical_nodes"])]
    require([m["file"] for m in base["matrices"]] == expected_names, "Incomplete covariance node manifest")
    anchor_overlap = None
    if matrix_files is not None:
        for matrix in base["matrices"]:
            path = matrix_files / matrix["file"]
            require(digest(path) == matrix["sha256"],
                    f"Local exact matrix differs from receipt: {matrix['file']}")
            a = np.load(path,mmap_mode="r",allow_pickle=False)
            require(a.shape == (4740,4740) and np.isfinite(a).all()
                    and np.all(a.diagonal() > 0), "Local exact matrix shape or diagonal")
        with np.load(PARENT_DENSE, allow_pickle=False) as dense:
            anchor = np.load(matrix_files/"anchor.npy", mmap_mode="r", allow_pickle=False)
            want = dense["wide_full_d_operator_actions"]
            actual = dense["wide_probes"][-3:] @ anchor
            anchor_overlap = float(np.max(np.linalg.norm(actual-want,axis=1)/np.linalg.norm(want,axis=1)))
            require(anchor_overlap <= cfg["acceptance"]["relative_roundtrip_max"], "06.0.3 anchor actions")
    with (np.load(raw,allow_pickle=False) as r,
          np.load(HISTORICAL / "known-answer.npz",allow_pickle=False) as h,
          np.load(HISTORICAL / "curvature.npz",allow_pickle=False) as q):
        require(all(np.isfinite(r[k]).all() for k in r.files), "Nonfinite raw reference output")
        require(r["theta"].shape == (26,10), "Incomplete registered parameter matrix")
        np.testing.assert_array_equal(r["theta"], h["theta"])
        np.testing.assert_array_equal(np.array([m["theta"] for m in base["matrices"][1:]]),h["theta"])
        np.testing.assert_array_equal(np.array(base["matrices"][0]["theta"]),cfg["development_anchor"]["theta"])
        layout = cfg["layout"]
        axes = np.arange(layout["full_real_dimension"]).reshape(layout["days"],395,6)
        inds = axes[:,layout["positions"]].ravel()
        np.testing.assert_array_equal(inds,r["small_indices"])
        np.testing.assert_array_equal(r["G_observations_60"],h["G_observations"][:,inds])
        row_fingerprints = [array_digest(row) for row in h["G_observations"]]
        require(row_fingerprints == old["realization_value_hashes"][:64] and len(set(row_fingerprints)) == 64,
                "LC5.4 observation roster changed")
        a,b = r["pair_indices"].T
        np.testing.assert_array_equal(np.stack((a,b)),np.triu_indices(26,1))
        near = np.unique(np.r_[0,h["near"].ravel()])
        near_flag = np.isin(a,near) & np.isin(b,near)
        require(near_flag.sum() == cfg["uncompressed"]["near_pairs"]
                and (~near_flag).sum() == cfg["uncompressed"]["far_pairs"], "Registered pair strata")
        full = r["full_stable_reference"]
        small = r["small_stable_reference"]
        np.testing.assert_array_equal(full, r["full_centered_cholesky"]+r["full_center_density"])
        np.testing.assert_array_equal(small, r["small_centered_cholesky"]+r["small_center_density"])
        absolute = r["full_absolute_direct"]
        require(full.shape == small.shape == absolute.shape == (26,64), "Density denominator incomplete")
        values = dict(
            full_cholesky_lu_pair_nat=pair_max(r["full_centered_cholesky"],r["full_centered_lu"]),
            small_cholesky_lu_pair_nat=pair_max(r["small_centered_cholesky"],r["small_centered_lu"]),
            full_distinct_historical_rebuild_pair_nat=pair_max(full,q["full_stable_reference"]),
            small_distinct_historical_rebuild_pair_nat=pair_max(small,q["marginal_stable_reference"]),
            full_distinct_historical_rebuild_absolute_nat=maximum_abs(full,q["full_stable_reference"]),
            small_distinct_historical_rebuild_absolute_nat=maximum_abs(small,q["marginal_stable_reference"]),
            full_absolute_direct_vs_center_relative_nat=maximum_abs(full,absolute),
        )
        np.testing.assert_allclose(
            values["full_cholesky_lu_pair_nat"],base["density"]["max_cholesky_lu_pair_nat"],atol=5e-15,rtol=1e-9)
        budget = cfg["acceptance"]
        require(max(values["full_cholesky_lu_pair_nat"],
                    values["full_distinct_historical_rebuild_pair_nat"]) <= budget["strict_reference_pair_nat_max"]
                and max(values["small_cholesky_lu_pair_nat"],
                        values["small_distinct_historical_rebuild_pair_nat"]) <= budget["good_small_pair_nat_max"]
                and values["small_distinct_historical_rebuild_absolute_nat"] <= budget["good_small_absolute_nat_max"],
                "Exact reference reproducibility exceeds frozen tolerance")
    return dict(passed=True, stage=cfg["stage"], protocol_sha256=digest(protocol),
                physical_reference_receipt_sha256=digest(physical), raw_reference_sha256=digest(raw),
                verified_local_dense_files=matrix_files is not None, generator_sha256=digest(generator),
                parent_0603_anchor_actions_relative=anchor_overlap,
                physical_points_count=26, development_anchor_separate=True, n_observations=len(row_fingerprints),
                all_pairs_count=len(a), near_pairs_count=int(near_flag.sum()),
                far_pairs_count=int((~near_flag).sum()), n_comparisons=len(a)*len(row_fingerprints),
                full_observation_sha256=array_digest(historic_obs()),
                observation_row_sha256=row_fingerprints, density=values,
                prior_verified_parent_commit=cfg["parent_commit"],
                legacy_sampling=cfg["legacy_sampling"], independent_physical_confirmation_opened=False)


def historic_obs():
    with np.load(HISTORICAL/"known-answer.npz",allow_pickle=False) as old:
        return old["G_observations"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=PROTOCOL)
    parser.add_argument("--physical",type=Path,required=True)
    parser.add_argument("--generator",type=Path,default=GENERATOR)
    parser.add_argument("--verify-matrix-files",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    result = verify(args.protocol,args.physical,args.generator,args.verify_matrix_files)
    with args.out.open("x") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print("PASS complete 26-node dense reference custody and 20,800 registered comparisons")
