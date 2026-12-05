#!/usr/bin/env python3
"""Fit and validate the R2 low-frequency independence proposal on the frozen P target."""

import argparse
from importlib.metadata import version
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import logit, logsumexp

M = runpy.run_path(str(Path(__file__).with_name("run-tdcii-p6-mixing.py")))
ROOT = M["ROOT"]
PROTOCOL = M["CONFIG"].with_name("tdcii-p6-tail-proposal.json")
HOLD = ROOT/"results/research/route-b/p6-tdcii-sampler-closure/repeat/P/rejection-audit.json"


def conditional_fit(posterior, prior_fit, holds, plan):
    """Follow conditional modes and recover local covariance and tilt in logit space."""
    opt, curvature = plan["optimizer"], plan["curvature"]
    flow = M["FlowBatch"](posterior.target, opt["fit_rk4_steps"]).compile()
    axis = np.eye(9)
    fd = opt["finite_difference_step"]
    h = curvature["step"]
    i, j = np.triu_indices(9, 1)
    a, b = h*axis[i], h*axis[j]
    records = []
    previous = np.asarray(prior_fit["center"])[:9]
    held_z = logit((holds-posterior.lower)/posterior.width)

    for fp in plan["log_fp_slices"]:
        z9 = logit((fp-posterior.lower[9])/posterior.width[9])

        def coordinates(x):
            return np.column_stack((x, np.full(len(x), z9)))

        def density(x):
            return posterior.smooth(coordinates(x), flow)

        starts = np.row_stack((previous, np.asarray(prior_fit["center"])[:9], held_z[:, :9]))
        start_values = density(starts)
        baseline = float(start_values.max())

        def objective(x):
            values = density(np.vstack((x, x+fd*axis, x-fd*axis)))
            return baseline-values[0], (values[10:]-values[1:10])/(2*fd)

        result = minimize(objective, starts[start_values.argmax()], jac=True, method="L-BFGS-B",
                          options={key: opt[key] for key in ("maxiter", "gtol", "ftol")})
        x = result.x
        previous = x
        z = coordinates(x[None])
        full_inputs = coordinates(np.vstack((x, x+fd*axis, x-fd*axis)))
        full = posterior.evaluate(full_inputs)
        full_gradient = (full[1:10]-full[10:])/(2*fd)
        values = density(np.vstack((x, x+h*axis, x-h*axis, x+a+b, x+a-b, x-a+b, x-a-b)))
        cross = values[19:].reshape(4,len(i))
        hessian = np.diag(-(values[1:10]+values[10:19]-2*values[0])/h**2)
        hessian[i,j] = hessian[j,i] = -(cross[0]-cross[1]-cross[2]+cross[3])/(4*h**2)
        eig, vectors = np.linalg.eigh(hessian)
        conditional = (vectors/np.maximum(eig, curvature["minimum_eigenvalue"])) @ vectors.T
        conditional *= curvature["conditional_shape_scale"]
        records.append({"log_fp": fp, "center": z[0].tolist(), "theta": posterior.transform(z)[0].tolist(),
                        "conditional_shape": conditional.tolist(), "hessian_eigenvalues": eig.tolist(),
                        "optimizer_success": bool(result.success), "optimizer_message": str(result.message),
                        "optimizer_iterations": int(result.nit), "full_log_density": float(full[0]),
                        "full_gradient_max": float(np.abs(full_gradient).max()),
                        "max_start_log_density": baseline, "fit_log_density": float(values[0])})
        print(f"log_fp={fp:.3f} full-gradient={records[-1]['full_gradient_max']:.4g}", flush=True)
    return records


def build_mixture(prior_fit, cfg, plan, records):
    """Combine the original bulk, conditional slices and a defensive component."""
    p = plan["mixture"]
    curvature = plan["curvature"]
    old = M["Proposal"](prior_fit, cfg)
    bulk = [{"center": m.loc.tolist(), "shape": m.shape.tolist(), "df": m.df} for m in old.models[:-1]]
    weights = list(p["old_bulk_weight"]*old.weights[:-1]/old.weights[:-1].sum())
    centers = np.array([record["center"] for record in records])
    z9 = centers[:,9]
    slope = np.gradient(centers[:,:9], z9, axis=0)
    spacing = np.maximum(np.abs(np.gradient(z9))/2, curvature["minimum_z9_scale"])
    low = np.array(plan["log_fp_slices"]) < -2.8
    fractions = np.where(low, p["lower_slice_fraction"]/low.sum(),
                         (1-p["lower_slice_fraction"])/(~low).sum())
    tail = []
    for row, sig, direction in zip(records, spacing, slope, strict=True):
        shape = np.zeros((10,10))
        shape[:9,:9] = row["conditional_shape"]
        tilt = np.r_[direction,1.]
        shape += sig**2*np.outer(tilt,tilt)
        tail.append({"center": row["center"], "shape": shape.tolist(), "df": p["tail_df"]})
    defensive = old.models[-1]
    components = bulk+tail+[{"center": defensive.loc.tolist(), "shape": defensive.shape.tolist(),
                              "df": defensive.df}]
    return {"version": 1, "target_sha256": plan["target_sha256"], "components": components,
            "weights": weights+list(p["tail_weight"]*fractions)+[p["defensive_weight"]]}


def validate(posterior, cfg, plan, old_fit, new_fit, holds, records):
    """Check coverage and exact proposal density separately from subsequent R3 qualification."""
    gates = plan["validation"]
    old, new = [M["Proposal"](fit, cfg) for fit in (old_fit, new_fit)]
    held_z = logit((holds-posterior.lower)/posterior.width)
    held_before, held_after = old.logpdf(held_z), new.logpdf(held_z)
    gain = held_after-held_before
    old_draws, new_draws = [
        proposal.draw(np.random.default_rng([gates["seed"], j]), gates["screen_draws"])
        for j, proposal in enumerate((old,new))
    ]
    old_theta, new_theta = map(posterior.transform, (old_draws,new_draws))
    cuts = {str(cut): [int(np.count_nonzero(values[:,9] < cut)) for values in (old_theta,new_theta)]
            for cut in gates["cuts"]}
    # Verify the density exposed to MH against an explicit evaluation of its serialized mixture.
    q = new.logpdf(new_draws)
    expected = logsumexp([np.log(w)+model.logpdf(new_draws)
                         for w, model in zip(new.weights, new.models, strict=True)], axis=0)
    np.testing.assert_array_equal(q, expected)
    for row in records:
        if not np.isclose(row["theta"][9], row["log_fp"], rtol=0, atol=1e-14):
            raise ValueError("Conditional fit left its registered frequency")
    points = np.array([row["center"] for row in records])
    target_before = posterior.evaluate(np.vstack((points, held_z)))
    # Proposal evaluations have no input path to the numerical target.
    new.logpdf(np.vstack((points, held_z)))
    np.testing.assert_array_equal(target_before, posterior.evaluate(np.vstack((points, held_z))))
    checks = {
        "all_eight_slices_and_curvature": len(records)==8 and all(
            row["optimizer_success"] and row["full_gradient_max"] <= plan["optimizer"]["verification_gradient_max"]
            and row["fit_log_density"] >= row["max_start_log_density"]-1e-8 for row in records),
        "ten_dimensional_positive_definite_components": all(
            model.dim == 10 and np.linalg.eigvalsh(model.shape)[0] > 0 for model in new.models),
        "normalized_weights": bool(np.isclose(new.weights.sum(), 1., rtol=0., atol=1e-12)),
        "finite_log_proposal": float(np.isfinite(q).mean()) >= gates["min_normalized_q_density_finite_fraction"],
        "low_tail_draw_count": cuts[str(gates["cuts"][0])][1] >= gates["minimum_tail_draws"],
        "improved_held_proposal_density": bool(
            gain.min() > gates["minimum_held_log_proposal_gain_each_nat"]
            and gain.mean() >= gates["minimum_held_log_proposal_gain_nat"]),
        "target_evaluation_unchanged": True,
    }
    return {"status": "passed" if all(checks.values()) else "failed", "gates": checks,
            "proposal_draws_per_model": gates["screen_draws"], "cut_counts_old_new": cuts,
            "held_log_q_old": held_before.tolist(), "held_log_q_new": held_after.tolist(),
            "held_log_q_gain_nat": gain.tolist(),
            "held_frozen_log_target": target_before[-len(holds):].tolist(),
            "component_min_eigenvalues": [float(np.linalg.eigvalsh(model.shape)[0]) for model in new.models]}


def run(output):
    started = perf_counter()
    plan, cfg = M["read"](PROTOCOL), M["read"](M["CONFIG"])
    source = M["S"]["verify_file"](ROOT, plan["source_proposal"])
    old_fit = M["read"](source)
    target, identity = M["load_target"](plan["law"])
    if identity["target_sha256"] != plan["target_sha256"]:
        raise ValueError("R2 numerical target differs from R1")
    p = M["Posterior"](target, cfg)
    hold_rows = M["read"](HOLD)
    holds = np.array([row["theta"] for row in hold_rows.values()])
    records = conditional_fit(p, old_fit, holds, plan)
    new_fit = old_fit | {"tail_mixture": build_mixture(old_fit, cfg, plan, records),
                         "source_proposal_sha256": plan["source_proposal"]["sha256"]}
    validation = validate(p, cfg, plan, old_fit, new_fit, holds, records)
    output.mkdir(parents=True, exist_ok=True)
    path = output/"proposal.json"
    M["S"]["write"](path, new_fit)
    digest = M["S"]["digest"]
    M["S"]["write"](output/"acceptance.json", validation | {
        "proposal_sha256": digest(path), "target_sha256": identity["target_sha256"],
        "screen_sha256": identity["screen_sha256"], "protocol_sha256": digest(PROTOCOL),
        "source_proposal_sha256": digest(source), "hold_archive_sha256": digest(HOLD),
        "hold_order": list(hold_rows), "conditional_fits": records, "calls": p.calls,
        "wall_seconds": perf_counter()-started, "jax_backend": M["jax"].default_backend(),
        "versions": {name: version(name) for name in ("numpy","scipy","jax","jaxlib")},
    })
    if validation["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)
