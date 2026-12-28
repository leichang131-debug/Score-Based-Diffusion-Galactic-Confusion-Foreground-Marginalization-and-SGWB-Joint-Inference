#!/usr/bin/env python3
"""Illustrate the nullspace of archived linear maps on one missing batch."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import runpy

import numpy as np
from scipy.linalg import qr

from tdcii_v193_step065_physical import array_sha, rng
from tdcii_v193_step062_gaussian import DenseGaussian

SCRIPTS = Path("scripts/research/route-b")
RESULTS = Path("results/research/route-b")
PLAN = Path("configs/research/route-b/v193-step065a/triangle-forward-missing-only.json")
LEGACY = SCRIPTS / "verify-tdcii-v193-step065a-rebuild-canary.py"
BATCH = "coefficients/batch-0000.npz"
CENTER = "a-012"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def persisted_history_maps(legacy, cfg, rows, all_source_count, plan):
    matrices, records = [], []
    spec = cfg["physical_runner"]
    key = spec["stream_roots"]["development_a"]
    roles = spec["root_roles"]
    for center in plan["controls"]["centers"]:
        stamp = int(center[-3:])
        archived, _, _ = legacy["history"](stamp)
        for block in archived["draw_blocks"]:
            steps = range(block["draw_index_first"], block["draw_index_stop"])
            gauss = np.stack([rng(key, roles["matched_foreground"], stamp, i).standard_normal((2, all_source_count))
                              for i in steps], axis=-1) / np.sqrt(2.)
            phase = np.column_stack([rng(key, roles["random_phase"], stamp, i).uniform(0., 2*np.pi, all_source_count)
                                     for i in steps])
            require(array_sha(gauss) == block["matched_gaussian_coefficient_sha256"]
                    and array_sha(phase) == block["phase_sha256"], "Archived development-A RNG reconstruction differs")
            matrices.extend((gauss[0, rows], gauss[1, rows], np.cos(phase[rows]), np.sin(phase[rows])))
            records.append({"center": center, "archived_draw_indices": list(steps),
                            "matched_gaussian_sha256": array_sha(gauss), "archived_phase_sha256": array_sha(phase)})
    result = np.column_stack(matrices)
    require(result.shape == (len(rows), 4*16*4), "Archived linear map denominator differs")
    return result, records


def reflected_factor(cosine, sine, maps, pull):
    basis, coefficient = qr(maps, mode="economic")
    require(np.all(np.abs(coefficient.diagonal()) > 1e-9), "Archived linear map unexpectedly rank deficient")
    candidate = cosine @ pull[:, 0]
    direction = candidate - basis @ (basis.T @ candidate)
    direction -= basis @ (basis.T @ direction)
    residual = np.linalg.norm(direction)
    require(residual > 0.05*np.linalg.norm(candidate), "Selected response lies nearly in archived span")
    direction /= residual
    changed = tuple(x - 2 * direction[:, None] * (direction @ x)[None, :] for x in (cosine, sine))
    return changed, {
        "archived_linear_map_rank": basis.shape[1], "minimum_independent_columns": basis.shape[1],
        "nullspace_dimension_within_batch": len(direction) - basis.shape[1],
        "relative_annihilation_residual": float(np.linalg.norm(direction @ maps) / np.linalg.norm(maps)),
        "direction_alignment_with_archived_projection_residual": float(residual / np.linalg.norm(candidate)),
    }


def statistics(raw, pull, weight, model_projection, q):
    x, y = (arr @ pull for arr in raw)
    positive_fourth = .375 * weight**2 * np.sum((x*x + y*y)**2, axis=0)
    minus2c = -2 * (model_projection @ positive_fourth)
    return positive_fourth, minus2c, minus2c / q


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan = read(PLAN)
    methods = runpy.run_path(str(LEGACY))
    archive = read(methods["FROZEN"])
    manifest, _, _ = methods["inputs"](archive, args.source)
    checked = [row for row in plan["bands"]["0"]["fresh_triangle_forward"] if row["file"] == BATCH]
    require(len(checked) == 1 and CENTER in plan["controls"]["centers"], "Frozen batch no longer unavailable")
    cfg = read(methods["LEGACY_PROTOCOL"])
    registered, _, _ = methods["history"](int(CENTER[-3:]))
    theta = np.asarray(registered["center"]["theta"])
    a_cov, duplicate, zero, weights = methods["assemble"](args.source, manifest, args.source, manifest, theta, cfg)
    del duplicate, zero
    factor = DenseGaussian.factor(a_cov)
    del a_cov
    scoped = cfg["physical_runner"]
    vectors = rng(scoped["tail_projection_root"], scoped["root_roles"]["diagnostic_projection"]).standard_normal((24, 4740))
    vectors = vectors[:, np.arange(vectors.shape[1])]
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    window = methods["FULL_WINDOW"]
    require(array_sha(vectors) == registered["custody"]["source_and_model_custody"]["independent_probe_sha256"][window],
            "Original 24 projection coordinates differ")
    axes_matrix = methods["load"](methods["FRAMES"])[window + "__axis"]
    axes = axes_matrix.reshape(-1, 4740)
    model = "B-2612930742"
    mod = runpy.run_path(str(SCRIPTS / "verify-tdcii-v193-step065-stress-tensor.py"))
    masses = mod["checkpoint_weights"](RESULTS/"v193-step064"/f"model-{window}-{model}.npz", theta, axes_matrix.shape[0])
    function = masses @ ((vectors @ axes.T)**4).T
    q = float(function @ function)
    historic_q = registered["windows"][window]["tensor"]["candidates"][model]["direction"]["model_norm_squared"]
    require(abs(q / historic_q - 1.) < 1e-12, "Model direction differs from frozen archived arm")
    with np.load(args.source / BATCH, allow_pickle=False) as batch:
        columns, rows, a, b = (batch[key] for key in ("columns", "source_rows", "cosine", "sine"))
    raw = a, b
    maps, evidence = persisted_history_maps(methods, cfg, rows, manifest["source_count"], plan)
    pull = factor.whiten_adjoint(vectors.T)[columns]
    reflected, val = reflected_factor(*raw, maps, pull)
    da, db = reflected
    w = weights[checked[0]["band_index"]]
    original_k4, initial, _ = statistics(raw, pull, w, function, q)
    alternate_k4, final, _ = statistics(reflected, pull, w, function, q)
    gram = a.T @ a + b.T @ b
    new_gram = da.T @ da + db.T @ db
    map_residual = max(methods["relative"](x.T @ maps, y.T @ maps) for x, y in zip(reflected, raw, strict=True))
    require(methods["relative"](new_gram, gram) < 1e-12 and map_residual < 1e-12,
            "Numeric reflection did not preserve the stated lower-order constraints")
    report = {
        "schema": "tdcii-v193-step065a-historical-source-observation-gram-nullspace-diagnostic-v1",
        "implementation_sha256": digest(Path(__file__)), "frozen_parent_protocol_sha256": digest(PLAN),
        "scope": "One actual reconstructed 512-source batch, rotation in its unconstrained algebraic row space",
        "explicit_scope_limit": "This is not a replacement candidate or physical Triangle waveform. It is not required to retain original source bytes, all recorded higher-order moments, the coefficient response per catalogue ID, or the full archive checksums.",
        "center": CENTER, "model": model, "batch": BATCH, "source_count": len(rows),
        "source_rows_sha256": array_sha(rows, dtype="<i8"), "input_reconstructed_batch_sha256": digest(args.source / BATCH),
        "same_band_batch_gram_relative_residual": methods["relative"](new_gram, gram),
        "separate_gaussian_and_phase_observation_maps_relative_residual_max": map_residual,
        "historical_seed_reexecution": evidence,
        **val,
        "new_rng_keys_used": 0, "new_observation_draws": 0,
        "model_direction_q_rounded": q,
        "batch_registered_direction_minus2c_before": float(initial),
        "batch_registered_direction_minus2c_after": float(final),
        "same_gram_same_history_linear_maps_change_over_q": float(abs(final-initial)/q),
        "relative_change_to_batch_24_direction_fourth_vector": methods["relative"](alternate_k4, original_k4),
        "contradicts_historical_source_gate_with_all_constraints": False,
        "provides_historical_source_upper_bound": False,
        **{k: plan[k] for k in ("original_sha256_gate_passed", "formal_52_started",
                                "held_out_physical_confirmation_opened", "sealed_streams", "legacy_sampling")},
    }
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
