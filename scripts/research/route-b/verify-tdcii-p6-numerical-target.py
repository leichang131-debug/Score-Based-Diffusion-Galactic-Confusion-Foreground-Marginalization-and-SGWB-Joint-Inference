#!/usr/bin/env python3
"""Verify the frozen P6.5 numerical target, proposal isolation and restart identity."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import runpy
import tempfile

import numpy as np
from scipy.special import logit


B = runpy.run_path(str(Path(__file__).with_name("verify-tdcii-p6-boundary.py")))
M, S = B["M"], B["S"]
CLOSURE = S["ROOT"] / "results/research/route-b/p6-tdcii-sampler-closure"


def tail_probes(p, gates):
    probes = []
    for name, row in M["read"](CLOSURE/"repeat/P/rejection-audit.json").items():
        center = np.asarray(row["theta"])
        for offset in gates["tail_offsets_log_fp"]:
            theta = center.copy()
            theta[9] += offset
            probes.append((name, theta))
        for axis in gates["tail_coordinate_axes"]:
            for sign in (-1, 1):
                theta = center.copy()
                theta[axis] += sign*gates["tail_coordinate_offset"]
                probes.append((name, theta))
    points = np.array([theta for _, theta in probes])
    assert len(points) == len(np.unique(points, axis=0))
    assert np.all((points > p.lower) & (points < p.upper))
    z = logit((points-p.lower)/p.width)
    points = p.transform(z)
    full = p.evaluate(z) - p.log_jac(z)
    strict = np.array([p.target.evaluate(t, p.target.tight).log_b-p.target.normalization for t in points])
    error = full-strict
    return {
        "max_absolute_error_nat": float(np.max(np.abs(error))),
        "max_pair_error_nat": float(np.ptp(error)),
        "points": [
            {"source": name, "theta": t.tolist(), "above_floor": bool(p.target.proxy(t) >= p.base_floor),
             "full": float(f), "strict": float(s)}
            for (name, _), t, f, s in zip(probes, points, full, strict, strict=True)
        ],
    }


def isolation_check(law, p, cfg, identity, boundary, output):
    digest = M["S"]["digest"]
    write = M["S"]["write"]
    source = S["SOURCE"]/law
    fit = M["read"](source/"proposal.json")
    historic = {
        str(path.relative_to(S["ROOT"])): M["read"](path)["solver"]["base_floor"]
        for folder in (source, CLOSURE/"repeat"/law, CLOSURE/"fair-isolated"/law)
        for path in sorted(folder.glob(f"{law}-*-run.json"))
    }
    assert historic and all(x == p.base_floor for x in historic.values())
    assert p.target.proxy(np.asarray(fit["mode_code"]))-cfg["strict_fallback_base_drop_nat"] == p.base_floor
    points = np.array([row["theta"] for row in boundary["checks"]["switch"]["points"]])
    z = logit((points-p.lower)/p.width)
    points = p.transform(z)
    base = np.array([p.target.proxy(t) for t in points])
    # The old implementation would change an actual switch branch with this new fit.
    changed_fit = fit | {"mode_code": points[int(np.argmin(base))].tolist(),
                         "center": (np.asarray(fit["center"])+0.35).tolist(),
                         "covariance": (1.3*np.asarray(fit["covariance"])).tolist()}
    old_changed_floor = float(base.min()-cfg["strict_fallback_base_drop_nat"])
    changed_branches = int(np.count_nonzero((base >= old_changed_floor) != (base >= p.base_floor)))
    assert changed_branches > 0
    before, before_screen = p.evaluate(z), p.evaluate(z, screen=True)
    tests = {}
    for method in S["METHODS"]:
        seed_manifest = M["read"](source/f"{law}-{method}-run.json")
        paths = []
        for label, proposed in (("original", fit), ("perturbed", changed_fit)):
            folder = output/method/label
            folder.mkdir(parents=True)
            proposal_path = folder/"proposal.json"
            write(proposal_path, proposed)
            M["sample"](law, method, p, proposed, cfg, identity, folder, False, 1, None,
                        proposal_path, fixed_budget=4, initial=seed_manifest["starts"])
            paths.append((proposal_path, folder/f"{law}-{method}-run.json"))
            np.testing.assert_array_equal(p.evaluate(z), before)
            np.testing.assert_array_equal(p.evaluate(z, screen=True), before_screen)

        orig, perturbed = [M["read"](item[1]) for item in paths]
        assert orig["target_sha256"] == perturbed["target_sha256"] == identity["target_sha256"]
        assert orig["screen_sha256"] == perturbed["screen_sha256"] == identity["screen_sha256"]
        assert orig["solver"] == perturbed["solver"] == M["solver_record"](p)
        assert orig["proposal_sha256"] != perturbed["proposal_sha256"]

        proposal_path, manifest_path = paths[1]
        checkpoint = manifest_path.parent/f"{law}-{method}.npz"
        rejected = {}
        for field in ("target_sha256", "screen_sha256", "solver", "checkpoint_target_sha256"):
            first_hash = digest(checkpoint)
            if field == "checkpoint_target_sha256":
                clean = checkpoint.read_bytes()
                with np.load(checkpoint, allow_pickle=False) as data:
                    fields = dict(data)
                archive_identity = json.loads(fields["identity"].item()) | {"target_sha256": "0"*64}
                M["atomic_npz"](checkpoint, **(fields | {"identity": json.dumps(archive_identity)}))
                expected = "Checkpoint identity changed"
            else:
                bad = perturbed["solver"] | {"base_floor": p.base_floor+1} if field == "solver" else "0"*64
                write(manifest_path, perturbed | {field: bad})
                expected = "Run solver differs" if field == "solver" else "Run target or screen fingerprint differs"
            damaged_hash = digest(checkpoint)
            try:
                M["sample"](law, method, p, changed_fit, cfg, identity, manifest_path.parent,
                            True, 2, None, proposal_path, fixed_budget=4, initial=seed_manifest["starts"])
            except ValueError as error:
                if expected not in str(error):
                    raise
                rejected[field] = str(error)
            else:
                raise AssertionError(f"Resume accepted damaged {field}")
            assert digest(checkpoint) == damaged_hash
            if field == "checkpoint_target_sha256":
                checkpoint.write_bytes(clean)
            write(manifest_path, perturbed)
            assert digest(checkpoint) == first_hash
        M["sample"](law, method, p, changed_fit, cfg, identity, manifest_path.parent,
                    True, 2, None, proposal_path, fixed_budget=4, initial=seed_manifest["starts"])
        with np.load(checkpoint, allow_pickle=False) as a:
            assert a["draws"].shape == (cfg["chains"], 2, 10)
            assert json.loads(a["identity"].item())["target_sha256"] == identity["target_sha256"]
        legacy_identity = M["check_run_target"](seed_manifest, identity, p)
        assert "target_sha256" not in legacy_identity
        with np.load(source/f"{law}-{method}.npz", allow_pickle=False) as legacy:
            np.testing.assert_allclose(p.evaluate(legacy["z"]), legacy["value"], rtol=0, atol=1e-8)
            if method == "delayed_acceptance_mh":
                np.testing.assert_allclose(p.evaluate(legacy["z"], screen=True), legacy["proxy"], rtol=0, atol=1e-8)
        tests[method] = {
            "original_proposal_sha256": orig["proposal_sha256"],
            "perturbed_proposal_sha256": perturbed["proposal_sha256"],
            "legacy_final_values_reproduced": True,
            "resume_rejected": rejected, "clean_resume_steps": 2,
        }
    return {"legacy_floors": historic, "counterfactual_old_floor": old_changed_floor,
            "counterfactual_changed_branches": changed_branches, "full_and_screen_bitwise_equal": True,
            "methods": tests}


def verify(output):
    spec = M["read"](M["TARGET_SPEC"])
    gates = spec["validation"]
    cfg = M["read"](M["CONFIG"])
    closure = M["read"](S["PROTOCOL"])
    assert gates["max_pair_error_nat"] == closure["numerical_pair_error_max_nat"]
    payload = {}
    with tempfile.TemporaryDirectory(prefix="tdcii-p6-r1-") as tmp:
        for law in ("G", "P"):
            target, identity = M["load_target"](law)
            p = M["Posterior"](target, cfg)
            boundary = B["probes"](law)
            groups = boundary["checks"]
            if law == "P":
                groups["low_log_fp_holds"] = tail_probes(p, gates)
            for group in groups.values():
                absolute = [abs(row.get("evaluated", row.get("full"))-row["strict"]) for row in group["points"]]
                group["max_absolute_error_nat"] = max(absolute)
                group["passed"] = (group.get("passed", True)
                                   and group["max_pair_error_nat"] <= gates["max_pair_error_nat"]
                                   and group["max_absolute_error_nat"] <= gates["max_point_error_nat"])
            all_errors = [row.get("evaluated", row.get("full"))-row["strict"]
                          for group in groups.values() for row in group["points"]]
            worst_pair = float(np.ptp(all_errors))
            if not all(group["passed"] for group in groups.values()) or worst_pair > gates["max_pair_error_nat"]:
                raise AssertionError(f"{law}: numerical error exceeds the frozen gate")
            isolation = isolation_check(law, p, cfg, identity, boundary, Path(tmp)/law)
            payload[law] = {"target_sha256": identity["target_sha256"], "screen_sha256": identity["screen_sha256"],
                            "base_floor": p.base_floor, "max_pair_error_nat": worst_pair,
                            "numerical": groups, "proposal_isolation": isolation}
    assert payload["G"]["target_sha256"] != payload["P"]["target_sha256"]
    M["S"]["write"](output, {
        "status": "passed", "contract_file_sha256": M["S"]["digest"](M["TARGET_SPEC"]),
        "environment": {"platform": platform.platform(), "python": platform.python_version(),
                        "jax_backend": M["jax"].default_backend(),
                        "versions": {name: version(name) for name in ("numpy", "scipy", "jax", "jaxlib")}},
        "gates": gates, "cells": payload,
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--report", type=Path, required=True)
    verify(cli.parse_args().report)
