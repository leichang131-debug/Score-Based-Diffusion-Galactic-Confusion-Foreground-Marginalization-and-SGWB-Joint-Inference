#!/usr/bin/env python3
"""Recompute LC2 numerical and learning verdicts from the archived raw values."""
import argparse
from hashlib import file_digest
import json
import runpy
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
ROUTE = ROOT / "scripts/research/route-b"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(check, message):
    if not check:
        raise ValueError(message)


def pair_gate(prediction, truth, baseline, spec):
    i, j = np.triu_indices(len(truth), 1)

    def rmse(values):
        return float(np.sqrt(np.mean((values[i]-values[j])**2)))

    error = rmse(np.asarray(prediction)-truth)
    zero = rmse(np.asarray(baseline)-truth)
    limit = min(spec["candidate_pair_rmse_nat_max"], spec["candidate_pair_rmse_fraction_of_zero_max"]*zero)
    return {"rmse_nat": error, "zero_correction_rmse_nat": zero,
            "limit_nat": limit, "status": "passed" if error <= limit else "failed"}


def verify_controls(out, cfg, physical_gate):
    results = {}
    flow_errors = []
    for group in ("generic", "structured"):
        folder = out / group
        report = read(folder / "verification.json")
        if group == "generic":
            require(report["status"] == "completed", "Incomplete generic control")
            require(report["config_sha256"] == digest(ROOT / cfg["control_recipe"]["generic"]), "Changed control recipe")
            require(report["runner_sha256"] == digest(ROUTE / "verify-tdcii-p5-learning-error.py"), "Changed control runner")
        else:
            require(report["repair_protocol_sha256"] == digest(ROOT / cfg["control_recipe"]["structured"]), "Changed structured recipe")
            require(report["runner_sha256"] == digest(ROUTE / "verify-tdcii-p5-structured-learning-repair.py"), "Changed structured runner")
        cases = results[group] = {}
        for name, experiment in report["cases"].items():
            spec = physical_gate["gaussian" if name == "tdcii_correlated" else "mixture"]
            cases[name] = metrics = {}
            if group == "generic":
                require(set(experiment["models"]) == {"affine", "same_basis_linear", "hybrid"}, "Candidate coverage changed")
                for method, rows in experiment["models"].items():
                    require(len(rows) == 3, "Missing generic control seed")
                    metrics[method] = {}
                    for row in rows:
                        seed = row["seed_index"]
                        require(digest(folder / f"{name}-{method}-{seed}.npz") == row["weights_sha256"],
                                "Generic weights differ")
                        require(row["stream_sha256"] == experiment["models"]["same_basis_linear"][seed]["stream_sha256"],
                                "Candidate training streams differ")
                        flow_errors.append(row["oracle_flow_max_absolute_nat"])
                        check = pair_gate(row["learned_log_r"], np.asarray(row["exact_log_r"]), 0., spec)
                        require((check["status"] == "passed") == row["learning_passed"], "Generic verdict differs")
                        metrics[method][seed] = check
            else:
                require(len(experiment["runs"]) == 3, "Missing structured control seed")
                for row in experiment["runs"]:
                    seed = row["seed"]
                    require(digest(folder / f"{name}-{seed}.npz") == row["fit_sha256"], "Structured fit differs")
                    metrics[seed] = {}
                    for split in ("legacy", "fresh"):
                        item = row[split]
                        flow_errors.append(item["ode_vs_fitted_density_max_nat"])
                        check = pair_gate(item["learned_log_r"], np.asarray(item["exact_log_r"]), 0., spec)
                        require((check["status"] == "passed") == item["learning_passed"], "Structured verdict differs")
                        metrics[seed][split] = check
    require(max(flow_errors) < physical_gate["oracle_flow_abs_nat_max"], "Control oracle-flow numerical error")
    return results, max(flow_errors)


def verify_zero_training(out):
    recipe = ROOT / "configs/research/route-b/tdcii-p5-vp-affine-confirmation.json"
    matrix = ROOT / "configs/research/route-b/tdcii-p5-experiment-matrix.json"
    report = read(out / "block-null/verification.json")
    require(report["followup_sha256"] == digest(recipe) and report["matrix_sha256"] == digest(matrix),
            "Changed block-null training recipe")
    require(report["driver_sha256"] == digest(ROUTE / "train-tdcii-p5-known-answers.py"),
            "Changed block-null training runner")
    limit = read(matrix)["gates"]["known_answer_learning_pilot"]["affine_null_score_rmse_per_coordinate_max"]
    require([r["identity"]["seed_index"] for r in report["runs"]] == [0, 1, 2], "Block-null seed registry")
    result = []
    for row in report["runs"]:
        identity = row["identity"]
        require(identity["case"] == "block_null" and identity["variant"] == "B-affine", "Block-null candidate")
        path = out / "block-null" / f"seed-{identity['seed_index']}.npz"
        require(digest(path) == row["training"]["ema_sha256"], "Block-null EMA changed")
        value = row["metrics"]["score_rmse_low_t"]
        require(row["gate"] == (value <= limit), "Block-null verdict changed")
        result.append(value)
    return {"status": "passed" if max(result) <= limit else "failed", "seed_rmse": result, "limit": limit}


def verify_physical(out, cfg, physical_gate):
    import jax
    from scipy.stats import multivariate_normal

    jax.config.update("jax_enable_x64", True)
    prepare = runpy.run_path(str(ROUTE / "prepare-tdcii-p66.py"))
    marginal_path = out / "affine-marginals.npz"
    with np.load(marginal_path, allow_pickle=False) as data:
        moments = dict(data)

    oracle_path = out / "oracle.npz"
    oracle, physical = (read(out / f"{name}.json") for name in ("oracle", "physical"))
    config_sha = digest(ROOT / "configs/research/route-b/tdcii-p66-lc2.json")
    script_sha = digest(ROUTE / "audit-tdcii-p66-lc2.py")
    require(oracle["config_sha256"] == physical["config_sha256"] == config_sha, "Configuration identity")
    require(oracle["code_sha256"] == physical["code_sha256"] == script_sha, "Runner identity")
    require(oracle["archive_sha256"] == physical["oracle_sha256"] == digest(oracle_path), "Covariance identity")
    grid = ROOT / cfg["truth_grid"]
    require(physical["affine_marginals_sha256"] == digest(marginal_path), "Marginal-moment identity")
    require(physical["truth_grid_registry_sha256"] == digest(grid / "registry.json"), "Grid identity")
    registry = read(grid / "registry.json")
    limits = cfg["numerical"]
    require(max(oracle["moment_relative_errors"].values()) <= limits["covariance_relative"], "Moment gate")
    require(max(oracle["observation_replay_peak_relative_errors"].values()) <= limits[
        "component_replay_state_peak_relative"], "Observed replay gate")
    with np.load(oracle_path, allow_pickle=False) as archive:
        names, theta = archive["names"], archive["theta"]
        positions = archive["positions"]
        covariance = archive["components"].sum(axis=1)
    np.testing.assert_array_equal(positions, cfg["positions"])
    n = len(names)
    expected = {"truth": np.asarray(registry["truth"])}
    for direction, overrides in cfg["directions"].items():
        end = expected["truth"].copy()
        for axis, value in overrides.items():
            end[int(axis)] = value
        for fraction in cfg["fractions"]:
            expected[f"{direction}/{fraction:g}"] = expected["truth"] + fraction*(end-expected["truth"])
    require(n == len(expected), "Probe count")
    np.testing.assert_array_equal(names, list(expected))
    np.testing.assert_array_equal(theta, list(expected.values()))
    require(covariance.shape == (n, 60, 60), "Oracle coordinate dimension")
    summary = {}
    archive = ROOT / registry["protocol"]["target_archive"] / "observation"
    require(oracle["generation_sha256"] == digest(archive / "generation.json"), "Generation receipt changed")
    for law in ("G", "P"):
        with np.load(archive / f"{law}-A-matched.npz", allow_pickle=False) as a, np.load(
            archive / f"{law}-B-linear.npz", allow_pickle=False
        ) as b:
            for field in ("fft_xyz", "frequency_hz"):
                np.testing.assert_array_equal(a[field], b[field])
            x = b["fft_xyz"][:, positions].ravel()
        x = np.r_[x.real, x.imag]
        # Independent SciPy density using an explicit diagonal change of units.
        scale = np.sqrt(np.diagonal(covariance, axis1=1, axis2=2))
        oracle_lp = [multivariate_normal.logpdf(x/s, cov=c/s[:,None]/s[None,:]) - np.log(s).sum()
                     for c, s in zip(covariance, scale, strict=True)]
        for index in cfg["weight_indices"]:
            key = f"{law}-B-linear" + ("-seed2" if index else "")
            record = physical["targets"][key]
            binding = registry["bindings"][key]
            require(record["weights"] == binding["actual_weights"], "Physical weights changed")
            require(record["fft_sha256"] == binding["contract"]["fft_values_sha256"], "FFT changed")
            contract = binding["contract"]
            actual, _, _, _, target = prepare["bind"](
                archive, cfg["observation_id"], law, "B-linear", contract["generation_sha256"], index)
            require(actual == contract, "Target binding differs from frozen likelihood")
            rows = record["rows"]
            np.testing.assert_array_equal(list(rows), names)
            np.testing.assert_array_equal([r["theta"] for r in rows.values()], theta)
            truth = rows["truth"]
            exact_error = float(np.max(np.abs([r["G_star"]["loglike"] - v
                                             for r,v in zip(rows.values(),oracle_lp,strict=True)])))
            require(exact_error <= limits["explicit_oracle_and_zero_flow_abs_nat"], "Independent oracle density gate")
            projection_errors = []
            for step, row in enumerate(rows.values()):
                candidate = theta[step]
                reference = target.ref.prepare(candidate, target.schedule, whitening=target.white).gaussian
                vectors, center, variance, _ = reference.eigen_coordinates(0.)
                project = vectors[:, positions]
                states = target.state[:, positions]
                z = (((project.swapaxes(-1,-2) @ states[...,None])[...,0] - center[:, positions])
                     / np.sqrt(variance[:, positions])).ravel()
                for prefix, saved in (("", row["B"]["loglike"]), ("fast_", row["B_production_loglike"])):
                    mu = moments[f"B{index}_{prefix}mean"][step]
                    cov = moments[f"B{index}_{prefix}cov"][step]
                    logpdf = multivariate_normal.logpdf(z, mean=mu, cov=(cov+cov.T)/2)
                    projection_errors.append(abs(logpdf+row["shared_coordinate_log_abs_det"]-saved))
                for model in ("A", "B", "G_star", "B_zero_mean"):
                    terms = row[model]
                    reconstruct = -0.5*(60*np.log(2*np.pi)+terms["quadratic"]+terms["logdet"])
                    reconstruct += row["shared_coordinate_log_abs_det"]
                    np.testing.assert_allclose(terms["loglike"], reconstruct, atol=1e-10, rtol=0)
                    np.testing.assert_allclose(row["deltas"][model],terms["loglike"]-truth[model]["loglike"],
                                               atol=1e-10, rtol=0)
            delta = np.asarray([[row[m]["loglike"] for m in ("A","B","G_star")] for row in rows.values()])
            gate = pair_gate(delta[:,1], delta[:,2], delta[:,0], physical_gate["gaussian"])
            production = np.asarray([r["B_production_loglike"] for r in rows.values()])
            numeric = {
                "production_strict_pair_nat": float(np.ptp(production-delta[:,1])),
                "independent_oracle_abs_nat": exact_error,
                "oracle_flow_abs_nat": truth["oracle_flow_abs_error"],
                "zero_flow_abs_nat": truth["zero_flow_abs_error"],
                "full_zero_residual_abs_nat": truth["full_zero_residual_abs_error"],
                "reverse_map_relative": truth["B_reverse_map_error"],
                "independent_B_marginal_abs_nat": float(max(projection_errors)),
                "oracle_covariance_asymmetry_relative": truth["oracle_covariance_asymmetry"],
                "A_whitening_max_abs": max(r["A_whitening_max_error"] for r in rows.values()),
            }
            require(numeric["independent_B_marginal_abs_nat"] <= limits["explicit_oracle_and_zero_flow_abs_nat"],
                    "Independent B projected density gate")
            require(numeric["oracle_covariance_asymmetry_relative"] <= limits["covariance_relative"],
                    "Oracle covariance asymmetry gate")
            require(numeric["production_strict_pair_nat"] <= limits["projected_density_pair_nat"], "Projection solver gate")
            require(max(numeric[k] for k in ("oracle_flow_abs_nat", "zero_flow_abs_nat")) <= limits[
                "explicit_oracle_and_zero_flow_abs_nat"], "Oracle-flow gate")
            require(numeric["full_zero_residual_abs_nat"] < 0.01, "Inherited physical zero-residual gate")
            require(numeric["reverse_map_relative"] <= limits["projection_direct_vs_adjoint_state_relative"], "Adjoint gate")
            require(numeric["A_whitening_max_abs"] <= limits["projection_direct_vs_adjoint_state_relative"], "Coordinate identity gate")
            full_errors = []
            rows_by_id = {}
            with (grid / "rows" / f"{law}-seed{index}.jsonl").open() as stream:
                for line in stream:
                    original = json.loads(line)
                    rows_by_id[original["point_id"]] = original
            for row in rows.values():
                if (replay := row.get("full_frozen_replay")) is not None:
                    original = rows_by_id[replay["point_id"]]
                    require(original["theta"] == row["theta"] and replay["archived"] == original["evaluations"]["strict"],
                            "Frozen full-density probe mismatch")
                    full_errors.extend(abs(replay[k] - replay["archived"][m]) for k,m in (
                        ("A","log_a"),("B","log_b"),("log_r","log_r")))
            require(full_errors and max(full_errors) <= limits["direct_full_vs_archived_nat"], "Full grid replay gate")
            numeric["full_archived_max_abs_nat"] = float(max(full_errors))
            if law == "P":
                gate["status"] = "second_moment_comparator_only"
            summary[key] = {"numerical": numeric, "learning_screen": gate}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    cfg = read(ROOT / "configs/research/route-b/tdcii-p66-lc2.json")
    gates = read(ROOT / cfg["control_recipe"]["generic"])
    controls, flow = verify_controls(args.archive, cfg, gates)
    block_null = verify_zero_training(args.archive)
    physical = verify_physical(args.archive, cfg, gates)
    artifacts = {str(p.relative_to(args.archive)): digest(p) for p in sorted(args.archive.rglob("*"))
                 if p.is_file() and p.name not in ("verification.json", "README.md")}
    for folder in ("generic", "structured", "block-null"):
        name = f"{folder}/verification.json"
        artifacts[name] = digest(args.archive / name)
    report = {"schema": "p66-lc2-independent-verification-v1", "numerical_evidence_passed": True,
              "control_solver_max_abs_nat": flow, "controls": controls, "block_null": block_null, "physical": physical,
              "artifact_sha256": artifacts, "verifier_sha256": digest(Path(__file__)),
              "sampling_paused": True, "scope": "Known-answer replays and registered physical finite-coordinate comparison."}
    with args.receipt.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(physical, indent=2))


if __name__ == "__main__":
    main()
