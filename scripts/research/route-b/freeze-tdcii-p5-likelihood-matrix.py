#!/usr/bin/env python3
"""Freeze and verify the P5.6 physical validation observations and candidate points."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import jax
import numpy as np

from sgwb_diffusion.data.route_b_whitening import FixedWhitening
from sgwb_diffusion.data.tdcii_p5_cohort import load_tdcii_fit_member, read_tdcii_fit_manifest
from sgwb_diffusion.models.residual_training import load_inference

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/research/route-b"
RESULTS = ROOT / "results/research/route-b"


def read(path):
    return json.loads(path.read_text())


def fingerprint(path, expected=None):
    with path.open("rb") as stream:
        actual = file_digest(stream, "sha256").hexdigest()
    if expected is not None and actual != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return actual


def support_points(path, names, bounds, quantiles):
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["parameter_names"], names)
        np.testing.assert_array_equal(archive["prior_bounds_code"], bounds)
        weights = archive["weights"]
        likelihood = archive["log_likelihood"]
        samples = archive["samples"]
    if (not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0
            or not np.isfinite(likelihood[weights > 0]).all()):
        raise ValueError("Invalid E4 weighted support proxy")
    order = np.argsort(likelihood, kind="stable")
    order = order[weights[order] > 0]
    cdf = np.cumsum(weights[order])
    indices = order[np.searchsorted(cdf / cdf[-1], quantiles)]
    return [{"label": f"E4_weighted_q{q:g}", "source_row": int(i), "theta_code": samples[i].tolist()}
            for q, i in zip(quantiles, indices, strict=True)]


def candidate_points(theta, names, bounds, protocol, support):
    lower, upper = bounds.T
    width = upper - lower
    points = [{"label": "injection", "theta_code": theta.tolist()}]
    for i, name in enumerate(names):
        for sign, edge, label in ((-1, lower[i], "minus"), (1, upper[i], "plus")):
            step = min(protocol["local_step_fraction_of_prior_width"] * width[i], abs(theta[i] - edge) / 2)
            if step > 0:
                moved = theta.copy()
                moved[i] += sign * step
                points.append({"label": f"{name}_{label}", "theta_code": moved.tolist()})
    points.extend(support)
    low, high = protocol["tail_prior_fractions"]
    for i, fractions in enumerate((np.resize([low, high], len(names)), np.resize([high, low], len(names)))):
        points.append({"label": f"prior_joint_stress_{i}", "theta_code": (lower + fractions * width).tolist()})
    values = np.asarray([point["theta_code"] for point in points])
    if (not np.isfinite(values).all() or np.any(values < lower) or np.any(values > upper)
            or np.unique(values, axis=0).shape != values.shape):
        raise ValueError("Invalid or duplicate parameter point")
    return points


def freeze(cohort):
    jax.config.update("jax_enable_x64", True)
    protocol_path = CONFIG / "tdcii-p5-likelihood-matrix.json"
    protocol = read(protocol_path)
    training_path = CONFIG / "tdcii-p5-physical-training-smoke.json"
    training = read(training_path)
    handoff_path = RESULTS / "p4-tdcii-b2-handoff/p5-interface.json"
    handoff = read(handoff_path)
    selection_path = RESULTS / "p5-tdcii-learning-followup/selection.json"
    selection = read(selection_path)
    manifest_path = cohort / "fit-manifest.json"
    fit_sha = training["fit_manifest_sha256"]
    manifest = read_tdcii_fit_manifest(manifest_path, expected_sha256=fit_sha)
    white_path = cohort / "whitening-frequency.npz"
    white_sha = fingerprint(white_path, training["whitening_file_sha256"])
    white = FixedWhitening.load(white_path)

    names = handoff["parameter_contract"]["names"]
    bounds = np.asarray(handoff["parameter_contract"]["bounds_code"])
    support_path = ROOT / protocol["support_proxy"]["archive"]
    support = support_points(support_path, names, bounds, protocol["support_proxy"]["quantiles"])
    context = handoff["observation"]
    context_keys = {"matrix": "matrix", "engineering_fixture": "fixture", "band_cache": "cache"}
    inputs = {str(path.relative_to(ROOT)): fingerprint(path)
              for path in (protocol_path, training_path, handoff_path, support_path, selection_path,
                           ROOT / "docs/research-plan/route-ab/route-ab-implementation-plan-v1.4.tex",
                           Path(__file__).resolve())}
    for name, key in context_keys.items():
        relative = context["paths"][name]
        inputs[relative] = fingerprint(ROOT / relative, context["fingerprints"][f"expected_{key}_sha256"])

    models = {}
    model_artifacts = [
        ("primary", RESULTS / "p5-tdcii-learning", "physical-smoke"),
        ("secondary", RESULTS / "p5-tdcii-learning-followup", "physical-hybrid"),
    ]
    for role, directory, stem in model_artifacts:
        name = selection["p5_6"][role]
        report_path = directory / ("physical-smoke.json" if role == "primary" else "physical-ablation.json")
        report = read(report_path)
        evidence = report if role == "primary" else report["runs"][name]
        identity = evidence["model_identity"] if role == "primary" else evidence["identity"]
        model_path = directory / f"{stem}-ema.npz"
        digest = fingerprint(model_path, evidence["ema_sha256"])
        model, weights = load_inference(model_path, identity, whitening=white)
        if not np.isfinite(np.asarray(weights)).all():
            raise ValueError("Nonfinite model weights")
        models[name] = {"role": role, "path": str(model_path.relative_to(ROOT)), "sha256": digest,
                        "training_identity": identity, "state_shape": list(model.shape), "weights": model.size}
        inputs[str(report_path.relative_to(ROOT))] = fingerprint(report_path)
    if list(models) != protocol["initial_candidates"][1:]:
        raise ValueError("Model selection differs from P5.5 handoff")

    rows = sorted((r for r in manifest["observations"] if r["split"] == "validation"), key=lambda r: r["id"])
    if len(rows) != protocol["validation_pair_count"]:
        raise ValueError("Validation cohort size differs from protocol")
    result = []
    for index, row in enumerate(rows):
        members = [load_tdcii_fit_member(manifest_path, row["id"], law, split="validation",
                                        expected_manifest_sha256=fit_sha) for law in protocol["laws"]]
        theta = members[0]["parameters_true"]
        if not np.isfinite(theta).all() or np.any(theta < bounds[:, 0]) or np.any(theta > bounds[:, 1]):
            raise ValueError("Invalid validation truth")
        for member in members:
            np.testing.assert_array_equal(member["parameters_true"], theta)
            np.testing.assert_array_equal(member["parameter_names"], names)
            np.testing.assert_array_equal(member["frequency"], members[0]["frequency"])
            state = white.apply(member["data/packed_xyz"])
            if state.shape != white.shape or not np.isfinite(state).all():
                raise ValueError("Validation observation does not match frozen whitening")
        points = [{"label": "injection", "theta_code": theta.tolist()}]
        if index in protocol["scan_pair_indices"]:
            points = candidate_points(theta, names, bounds, protocol, support)
        result.append({"id": row["id"], "archive": row["archive"], "sha256": row["sha256"],
                       "smoke": index == protocol["smoke_pair_index"], "points": points})

    return {"schema_version": 1, "status": "frozen_inputs_verified", "protocol": protocol,
            "parameter_names": names, "prior_bounds_code": bounds.tolist(), "input_sha256": inputs,
            "fit_manifest_sha256": fit_sha, "whitening_file_sha256": white_sha,
            "whitening_fingerprint": white.fingerprint, "vp_schedule": handoff["vp_schedule"],
            "validation_seed_namespace": manifest["seed_namespaces"]["validation"],
            "locked_test_accessed": False, "learned_ode_evaluated": False, "models": models,
            "observations": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", required=True, type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path)
    group.add_argument("--verify", type=Path)
    args = parser.parse_args()
    payload = json.dumps(freeze(args.cohort), indent=2, allow_nan=False) + "\n"
    if args.verify:
        if args.verify.read_text() != payload:
            raise SystemExit("Replay differs from committed P5.6 matrix")
        print("P5.6 matrix replay matches byte for byte")
    else:
        with args.output.open("x") as stream:
            stream.write(payload)


if __name__ == "__main__":
    main()
