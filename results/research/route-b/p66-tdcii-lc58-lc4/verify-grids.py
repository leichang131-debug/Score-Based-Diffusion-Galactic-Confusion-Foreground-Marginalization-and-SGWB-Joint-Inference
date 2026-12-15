#!/usr/bin/env python3
"""Rebuild the registered LC4 geometry, likelihood decomposition and summaries."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROUTE_B = Path("results/research/route-b")
PREP = ROUTE_B / "p66-tdcii-lc58-prep"
FROZEN = {
    "confirmation-plan.json": "01b7d8de08742ab4b490900ea9543230d6a393d4fe4ac9a1fd21684040a597ae",
    "confirmation-probes.json": "f94993893cebac856154e1aff536fb36d202690056f73d952bf2675064ab3662",
    "confirmation-probes.npz": "3b7196e0d560750787ca088020f080f48d2764f0e90cf98a1cbd73d81ebaafcb",
}
FIELDS = ("theta", "raw", "delta", "delta_B_minus_dense", "delta_dense_minus_matched",
          "delta_B_minus_matched")
DECOMPOSITION_BUDGET_NAT = 1e-10
EXPECTED_JOINTS = {("alpha2", "alpha_ast"), ("log_Omega_ast", "alpha_ast"),
                   ("log_Omega_0", "log_fp"), ("N_acc_amp", "log_Omega_ast")}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    require(path.is_file() and not path.is_symlink(), f"Missing or redirected file: {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    digest(path)
    return json.loads(path.read_text())


def equal(value, reference, field):
    np.testing.assert_array_equal(value, reference, err_msg=field)


def close(value, reference, field):
    np.testing.assert_allclose(value, reference, rtol=3e-12, atol=2e-10, err_msg=field)


def second_derivative(coords, f, index):
    """Second derivative of the three-point quadratic around the anchor."""
    left, center, right = coords[index - 1:index + 2]
    f_left, f_center, f_right = f
    return 2 * ((f_right - f_center) / (right - center)
                - (f_center - f_left) / (center - left)) / (right - left)


def cut_geometry(cut, points, columns):
    axes = tuple(cut["axes"])
    coords = [np.asarray(c, dtype=float) for c in cut["coordinates"]]
    ids = np.asarray(cut["ids"])
    ndim = len(axes)
    require(ids.shape == tuple(map(len, coords)) and len(coords) == ndim
            and ids.dtype.kind in "iu" and ids.min() >= 0 and ids.max() < len(points)
            and len(np.unique(ids)) == ids.size, f"Invalid grid indices for {axes}")
    require(all(len(c) >= 3 and np.isfinite(c).all() and np.all(np.diff(c) > 0) for c in coords),
            f"Coordinates are not finite and strictly increasing for {axes}")
    indices = [columns.index(axis) for axis in axes]
    meshes = np.meshgrid(*coords, indexing="ij")
    expected = np.broadcast_to(points[0], (*ids.shape,len(columns))).copy()
    for column, mesh in zip(indices, meshes, strict=True):
        expected[..., column] = mesh
    equal(points[ids], expected, f"Exact frozen node geometry for {axes}")
    require(np.count_nonzero(ids == 0) == 1, f"Anchor identity for {axes}")
    origin = tuple(np.unravel_index(int(np.flatnonzero(ids.ravel() == 0)[0]), ids.shape))
    return axes, coords, ids, origin


def peak_and_ridge(surface, coords, origin, archived, identity):
    top = float(np.max(surface))
    candidates = np.argwhere(surface == top)
    peak = tuple(candidates[0])
    peak_coords = [float(values[i]) for i,values in zip(peak,coords,strict=True)]
    edge = [bool(i == 0 or i == len(values)-1) for i,values in zip(peak,coords,strict=True)]
    equal(peak_coords, archived["peak"], f"{identity}: peak coordinates")
    equal(top, archived["peak_delta_nat"], f"{identity}: peak likelihood")
    equal(edge, archived["peak_on_edge"], f"{identity}: edge status")
    require(len(candidates) == archived["ties_at_peak"], f"{identity}: peak ties")

    curvatures = []
    for axis, (values, index) in enumerate(zip(coords,origin,strict=True)):
        curvature = None
        if 0 < index < len(values) - 1:
            indices = np.repeat(np.asarray(origin)[None], 3, axis=0)
            indices[:,axis] = [index-1,index,index+1]
            curvature = float(second_derivative(values,surface[tuple(indices.T)],index))
        curvatures.append(curvature)
        reported = archived["curvature_at_anchor"][axis]
        if curvature is None:
            require(reported is None, f"{identity}: boundary curvature")
        else:
            close(curvature, reported, f"{identity}: axis curvature")
    require(len(archived["curvature_at_anchor"]) == len(coords), f"{identity}: curvature dimensionality")

    mixed = None
    ridge = None
    if surface.ndim == 2:
        # Independently find the first maximum in each row without using argmax.
        ridge = [int(np.flatnonzero(row == row.max())[0]) for row in surface]
        equal(coords[1][ridge], archived["ridge_second_axis"], f"{identity}: ridge coordinates")
        equal(surface[np.arange(len(ridge)),ridge], archived["ridge_delta_nat"], f"{identity}: ridge height")
        equal([j in (0,len(coords[1])-1) for j in ridge],
              archived["ridge_on_second_axis_edge"], f"{identity}: ridge edge")
        i,j = origin
        if 0 < i < len(coords[0])-1 and 0 < j < len(coords[1])-1:
            rectangle = surface[np.ix_([i-1,i+1],[j-1,j+1])]
            spacing = (coords[0][i+1]-coords[0][i-1]) * (coords[1][j+1]-coords[1][j-1])
            mixed = float(np.diff(np.diff(rectangle,axis=0),axis=1).item() / spacing)
        reported = archived["mixed_curvature_near_anchor"]
        if mixed is None:
            require(reported is None, f"{identity}: boundary mixed curvature")
        else:
            close(mixed, reported, f"{identity}: mixed curvature")
    return dict(peak=peak_coords, peak_delta_nat=top, edge=edge, peak_index=peak, ridge=ridge,
                curvature_at_anchor=curvatures, mixed_curvature_near_anchor=mixed)


def replay_cuts(geometry, points, delta, columns, names, reported_cuts, identity):
    require(len(geometry) == len(reported_cuts) == 24, f"{identity}: complete cut family")
    seen_nodes, seen_axes = set(), set()
    moves = {name: [] for name in names[2:]}
    cross_seed_moves = []
    for cut, reported in zip(geometry, reported_cuts, strict=True):
        axes, coords, ids, origin = cut_geometry(cut, points, columns)
        mode = cut["mode"]
        key = (mode, axes)
        require(key not in seen_axes, f"{identity}: duplicate cut {key}")
        seen_axes.add(key)
        seen_nodes.update(map(int, ids.ravel()))
        require(reported["axes"] == list(axes) and reported["mode"] == mode
                and set(reported["models"]) == set(names), f"{identity}: cut or model identity")
        models = {name: peak_and_ridge(delta[ids,index], coords, origin, reported["models"][name],
                                       f"{identity} {mode} {axes} {name}")
                  for index,name in enumerate(names)}
        dense = models[names[1]]
        for index,name in enumerate(names[2:],2):
            result = models[name]
            row = ids[result["peak_index"]]
            ridge = None
            if result["ridge"] is not None:
                ridge = int(np.count_nonzero(np.asarray(result["ridge"]) != dense["ridge"]))
            shifts = (delta[row,1]-delta[row,0], delta[row,index]-delta[row,1])
            moves[name].append(dict(mode=mode, axes=list(axes), dense_peak=dense["peak"], seed_peak=result["peak"],
                                    peak_changed=result["peak"] != dense["peak"],
                                    peak_edge_changed=result["edge"] != dense["edge"],
                                    introduced_edge=any(b and not a for a,b in zip(dense["edge"],result["edge"])),
                                    cleared_edge=any(a and not b for a,b in zip(dense["edge"],result["edge"])),
                                    ridge_positions_changed=ridge,
                                    at_B_peak_delta_nat=float(result["peak_delta_nat"]),
                                    covariance_shift_at_B_peak_nat=float(shifts[0]),
                                    learned_shift_at_B_peak_nat=float(shifts[1])))
        if models[names[2]]["peak"] != models[names[3]]["peak"]:
            cross_seed_moves.append(dict(axes=list(axes), mode=mode,
                                         seed_1_peak=models[names[2]]["peak"], seed_2_peak=models[names[3]]["peak"]))
    require(seen_axes == ({(mode,(axis,)) for mode in ("local","wide") for axis in columns}
                          | {("joint",axes) for axes in EXPECTED_JOINTS}), f"{identity}: exact 20 + 4 cut family")
    require(seen_nodes == set(range(len(points))), f"{identity}: orphan or missing grid node")
    return moves,cross_seed_moves


def observation(grids, registry, frozen, reported, model_names, columns):
    center, law, replicate = (registry[k] for k in ("center","law","replicate"))
    key = f"center-{center}/{law}"
    expected_id = (center,law,replicate)
    require(tuple(reported[k] for k in ("center","law","replicate")) == expected_id,
            f"{key}: observation and replicate identity")
    rows = {name: grids[f"{key}/{name}"] for name in FIELDS}
    points, raw, delta = (rows[k] for k in ("theta","raw","delta"))
    expected = frozen[f"center-{center}/grid"]
    count = len(expected)
    require(count == reported["nodes"] == reported["frozen_nodes"], f"{key}: complete grid node count")
    equal(points,expected,f"{key}: exact frozen ten-parameter nodes")
    require(points.shape == (count,10) and raw.shape == delta.shape == (count,4)
            and all(a.dtype == np.float64 and np.isfinite(a).all() for a in rows.values()),
            f"{key}: full precision finite grid")
    equal(delta,raw-raw[0],f"{key}: anchor subtraction")
    equal(delta[0],np.zeros(4),f"{key}: exact zero anchor")
    covariance = delta[:,1]-delta[:,0]
    correction = delta[:,2:]-delta[:,1,None]
    total = delta[:,2:]-delta[:,0,None]
    equal(covariance,rows["delta_dense_minus_matched"],f"{key}: Gaussian covariance contribution")
    equal(correction,rows["delta_B_minus_dense"],f"{key}: learned contribution")
    equal(total,rows["delta_B_minus_matched"],f"{key}: total corrected shift")
    reconstruction = float(np.max(np.abs(total-(covariance[:,None]+correction))))
    require(reconstruction < DECOMPOSITION_BUDGET_NAT and reported["numerical_status"] == "pass",
            f"{key}: decomposition budget and formal pass")
    equal(reconstruction,reported["decomposition_error_nat"],f"{key}: recorded decomposition closure")
    equal(np.max(np.abs(correction),axis=0),reported["max_absolute_learned_shift_nat"],f"{key}: learned shifts")
    equal(np.max(np.abs(covariance)),reported["max_absolute_covariance_shift_nat"],f"{key}: covariance shifts")
    moves,cross_seed = replay_cuts(registry["geometry"],points,delta,columns,model_names,reported["cuts"],key)
    return dict(center=center, law=law, replicate=replicate, nodes=count, decomposition_error_nat=reconstruction,
                max_abs_Gaussian_covariance_shift_nat=float(np.max(np.abs(covariance))),
                max_abs_learned_shift_nat=np.max(np.abs(correction),axis=0).tolist(),
                max_abs_seed_log_likelihood_difference_nat=float(np.max(np.abs(delta[:,2]-delta[:,3]))),
                learned_peak_comparison_to_dense=moves, seed_peak_disagreements=cross_seed)


def by_law(reports, names):
    answer = {}
    for law in ("G","P"):
        observations = [r for r in reports if r["law"] == law]
        answer[law] = dict(
            observations=len(observations), nodes=sum(r["nodes"] for r in observations),
            max_abs_Gaussian_covariance_shift_nat=max(r["max_abs_Gaussian_covariance_shift_nat"] for r in observations),
            max_abs_seed_log_likelihood_difference_nat=max(r["max_abs_seed_log_likelihood_difference_nat"] for r in observations),
            seed_peak_disagreements=sum(len(r["seed_peak_disagreements"]) for r in observations), seeds={})
        for i,name in enumerate(names[2:]):
            moves = [m for r in observations for m in r["learned_peak_comparison_to_dense"][name]]
            counts = {}
            for mode in ("local","wide","joint"):
                subset = [m for m in moves if m["mode"] == mode]
                counts[mode] = {flag: sum(m[flag] for m in subset)
                                for flag in ("peak_changed","peak_edge_changed","introduced_edge","cleared_edge")}
            answer[law]["seeds"][name] = dict(
                max_abs_learned_shift_nat=max(r["max_abs_learned_shift_nat"][i] for r in observations),
                peak_changes_by_mode=counts)
    return answer


def admission_lineage(root, receipt, keys):
    path = root / "admission.json"
    value = read(path)
    sha = digest(path)
    require(value["admitted"] is True and value["original_lc3_passed"] is False
            and value["original_lc3_status_counts"]["passed_equivalent"] == 46
            and value["original_lc3_status_counts"]["insufficient_evidence"] == 2
            and sum(value["original_lc3_status_counts"].values()) == 48
            and value["independent_retest_passed"] is True and value["independent_retest_tests"] == 2
            and value["independent_retest_rows"] == 3200 and value["original_observations_added"] == 0
            and value["canonical_lc4_entry_blocked"] is True and value["lc59_sampling_authorized"] is False
            and value["p66_long_chains_paused"] is True, "Supplemental admission scope or result mismatch")
    require(value["original_plan_sha256"] == FROZEN["confirmation-plan.json"]
            and value["frozen_probe_registry_sha256"] == FROZEN["confirmation-probes.json"],
            "Admission changed the frozen plan or probe registry")
    predecessors = {
        "lc1": "p66-tdcii-lc58-lc1/lc1/receipt.json",
        "lc2": "p66-tdcii-lc58-lc2/lc2/receipt.json",
        "original_lc3": "p66-tdcii-lc58-lc3/lc3/receipt.json",
        "lc3_retest": "p66-tdcii-lc58-lc3-precision/retest/receipt.json",
    }
    for name, file in predecessors.items():
        require(value[name] == digest(ROUTE_B / file), f"Changed prerequisite receipt {name}")
    require(receipt["bindings"] == {"admission_sha256": sha, **{
        k: value[k] for k in ("run_sha256", *predecessors, "probe_receipts")
    }}, "LC4 receipt is not bound to the supplemental admission and all original probes")
    expected = {(k["center"], k["law"], k["replicate"]) for k in keys}
    observations = value["probe_observations"]
    require(len(observations) == len(value["probe_receipts"]) == 8 and
            {(o["center"], o["law"], o["replicate"]) for o in observations} == expected and
            len({o["observation_hash"] for o in observations}) == 8, "Missing or duplicate admitted probes")
    fingerprints = {}
    for row in observations:
        center, law, replica = (row[k] for k in ("center", "law", "replicate"))
        name = f"{center}-{law}-{replica:05d}-{replica + 1:05d}"
        probe_receipt = ROUTE_B / "p66-tdcii-lc58-lc1/probes" / name / "receipt.json"
        require(value["probe_receipts"][name] == row["probe_receipt_sha256"] == digest(probe_receipt),
                f"Changed LC1 probe receipt {name}")
        require(len(row["observation_hash"]) == 64 and set(row["observation_hash"]) <= set("0123456789abcdef"),
                f"Invalid observation fingerprint {name}")
        fingerprints[f"center-{center}/{law}"] = row["observation_hash"]
    return sha, fingerprints



def verify(root):
    for path, sha in FROZEN.items():
        require(digest(PREP/path) == sha, f"Wrong frozen registry file: {path}")
    registry = read(PREP/"confirmation-probes.json")
    plan = read(PREP/"confirmation-plan.json")
    names = ["A-matched","A-correlated-dense", *[f"B-{seed}" for seed in plan["weights"]["physical"]]]
    require(len(names) == 4, "Both physical EMA model columns are required")
    path = root/"lc4/receipt.json"
    data = root/"lc4/lc4-grids.npz"
    receipt = read(path)
    sha = digest(data)
    marker = root/"stage-committed/lc4/receipt.json"
    require(read(marker) == {"stage_receipt_sha256":digest(path)}, "Mismatched LC4 commit marker")
    require(receipt["error"] is None and receipt["artifacts"] == {data.name:sha}, "Mismatched or incomplete LC4 archive")
    result = receipt["result"]
    require(result["passed"] and result["columns"] == names
            and result["archive"] == {"path":data.name,"sha256":sha}, "Failed LC4 or wrong model axis")
    keys = registry["observation_keys"]
    require(len(keys) == len(result["rows"]) == 8, "Exact eight G/P observations")
    require({(k["center"],k["law"],k["replicate"]) for k in keys} ==
            {(c,law,0) for c in range(4) for law in ("G","P")}
            and all("LC4" in k["use"] for k in keys), "Frozen four-center/two-law design")
    admission_hash, fingerprints = admission_lineage(root, receipt, keys)
    columns = [g["axes"][0] for g in registry["layout"]["center-0"]["geometry"] if g["mode"] == "local"]
    require(len(columns) == len(set(columns)) == 10, "Ten fixed parameter coordinates")
    with np.load(data,allow_pickle=False) as grids, np.load(PREP/"confirmation-probes.npz",allow_pickle=False) as frozen:
        require(set(grids.files) == {f"center-{k['center']}/{k['law']}/{field}" for k in keys for field in FIELDS},
                "All and only registered array payloads")
        reports = [observation(grids,dict(k,geometry=registry["layout"][f"center-{k['center']}"]["geometry"]),
                               frozen,row,names,columns)
                   for k,row in zip(keys,result["rows"],strict=True)]
    nodes = sum(r["nodes"] for r in reports)
    require(nodes == 14770, "Exact distinct-observation grid node count")
    return dict(independent_grid_replay_passed=True, observation_count=len(reports), distinct_observation_nodes=nodes,
                likelihood_evaluations=nodes*len(names), one_dimensional_cuts=20*len(reports),
                two_dimensional_cuts=4*len(reports), columns=names, score_grid_sha256=sha,
                receipt_sha256=digest(path), admission_sha256=admission_hash,
                frozen_probe_fingerprints=fingerprints, frozen_grid_sha256=FROZEN["confirmation-probes.npz"],
                max_decomposition_error_nat=max(r["decomposition_error_nat"] for r in reports),
                by_law=by_law(reports,names), observations=reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.run),indent=2,sort_keys=True,allow_nan=False))
