"""Item 04 LC1 VP controls and LC4 fixed-observation grid evidence."""

from hashlib import sha256
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import logsumexp

from sgwb_diffusion.likelihoods.probability_flow import (
    FlowError, FlowSettings, integrate_probability_flow, standard_normal_logpdf,
)
from sgwb_diffusion.models.residual_score import ScoreEvaluation
from sgwb_diffusion.models.vp import VPSchedule
from tdcii_budget_data import S, DIM, require, sha
from tdcii_dictionary_fit import geometry, evaluate
from tdcii_dictionary_training import chart
from tdcii_item04_controls import projected_matched_blocks
from tdcii_risk_physical import atomic_npz


PARAMETERS = ("N_acc_amp", "delta_x_amp", "log_A1", "alpha1", "log_A2", "alpha2",
              "log_Omega_ast", "alpha_ast", "log_Omega_0", "log_fp")
MODEL_A = "A-matched"
MODEL_D = "D-dense"
FLOW_FIELDS = ("analytic", "strict_pf", "tighter_pf", "alternate_terminal_pf",
               "gaussian_terminal_offset", "integral_identity_gap", "strict_nfe",
               "tighter_nfe", "alternate_nfe")


def fixed_probes(cfg, observations, model):
    """Return the same paired observation at every parameter point in a slice."""
    grid = cfg["grid"]
    center_ids = np.asarray(grid["probe_indices"])
    require(np.array_equal(center_ids, np.arange(4)) and grid["pair_index"] == 0,
            "Exactly four frozen centers, using pair zero")
    centers = np.asarray(observations["theta"])
    values = np.asarray(observations["obs"])
    bounds = np.asarray(model.cfg["design"]["bounds"])
    ids = np.arange(4)
    require(centers.shape == (4, 10) and values.shape == (4, 1, 2, DIM)
            and np.isfinite(centers).all() and np.isfinite(values).all()
            and (centers >= bounds[:, 0]).all() and (centers <= bounds[:, 1]).all(),
            "Wrong frozen LC1/LC4 observation representation")
    for k in ids:
        yield int(k), centers[k], values[k, 0], bounds


def plan_grid(grid, anchor, bounds):
    """Index ten local lines, ten full-prior lines, and four full-prior planes."""
    points = [anchor.copy()]
    index = {tuple(anchor): 0}
    cuts = []

    def insert(*parameter_indices, coordinate):
        p = anchor.copy()
        p[list(parameter_indices)] = coordinate
        key = tuple(p)
        position = index.get(key)
        if position is None:
            position = len(points)
            index[key] = position
            points.append(p)
        return position

    def axis(j, count, local=False):
        a, b = bounds[j]
        if local:
            h = (b-a) * grid["local_half_prior_fraction"]
            a, b = max(a, anchor[j]-h), min(b, anchor[j]+h)
        return np.unique(np.r_[np.linspace(a, b, count), anchor[j]])

    for j, parameter in enumerate(PARAMETERS):
        for mode in ("local", "wide"):
            x = axis(j, grid[f"{mode}_points"], mode == "local")
            cuts.append(dict(axes=[parameter], mode=mode, coordinates=[x],
                             ids=np.array([insert(j, coordinate=[v]) for v in x])))
    for j, k in grid["planes"]:
        x, y = [axis(p, grid["plane_points"]) for p in (j, k)]
        ids = np.array([[insert(j, k, coordinate=[a, b]) for b in y] for a in x])
        cuts.append(dict(axes=[PARAMETERS[j], PARAMETERS[k]], mode="joint", coordinates=[x, y], ids=ids))
    p = np.asarray(points)
    require(p.shape[1] == 10 and len(cuts) == 24 and (p >= bounds[:, 0]).all()
            and (p <= bounds[:, 1]).all(), "Incomplete prior-contained fixed-y grid")
    return p, cuts


def lc1_nodes(grid, anchor, bounds, directions):
    points, cuts = plan_grid(grid, anchor, bounds)
    selected = {0}
    for cut in cuts:
        ids = cut["ids"]
        if ids.ndim == 1:
            selected.update(ids[[0, -1]])
        else:
            selected.update(ids[np.ix_([0, -1], [0, -1])].ravel())
    direction_step = grid.get("direction_step", 0.0078125)
    stencil = anchor + (np.array([-1, 1])[:, None, None] * direction_step * directions[:3]).reshape(-1, 10)
    tails_and_bridge = np.broadcast_to(anchor, (5, 10)).copy()
    width = np.ptp(bounds, axis=1)
    lo, hi = bounds[:, 0]+.01*width, bounds[:, 1]-.01*width
    tails_and_bridge[:2] = np.clip(np.clip(anchor, lo, hi) + np.array([-.25, .25])[:, None]*width, lo, hi)
    tails_and_bridge[2:, 9] = [-2.97, -2.95, -2.93]
    all_points = np.unique(np.vstack((points[sorted(selected)], stencil, tails_and_bridge)), axis=0)
    require((all_points >= bounds[:, 0]).all() and (all_points <= bounds[:, 1]).all(),
            "LC1 probe direction leaves prior support")
    return all_points


def k_pins(model):
    return dict(cap=model.fit_opt["delta_cap"], residual_logit_limit=model.fit_opt["residual_logit_limit"])


def prepared(model, y, theta):
    covariance, *_ = model.kernel.evaluate(theta)
    root = np.linalg.cholesky(covariance)
    z = solve_triangular(root, y.T, lower=True, check_finite=False).T @ model.basis
    axes, _ = geometry(model.templates, covariance, model.basis)
    q = chart(model.cfg, theta)
    det = -np.log(root.diagonal()).sum()-model.log_scale
    return z, axes, q, float(det)


def signed_terms(z, axes, displacement, weights, mass):
    """Log density and trace of the score of a signed unit-covariance mixture."""
    dimension = len(z)
    x = (axes @ z)[:, None]
    variance = 1.0-displacement**2
    difference = x - displacement*np.array([-1., 1.])
    logits = np.log(mass*weights/2.)[:, None] - .5*(np.log(variance)+difference**2/variance-x**2)
    normalized_log_ratio = np.logaddexp(np.log1p(-mass), logsumexp(logits))
    component_weight = np.exp(logits - normalized_log_ratio)
    component_gradient = x-difference/variance
    correction = np.sum(component_weight*component_gradient, axis=1) @ axes
    trace = (
        -dimension + np.sum(component_weight*(1.0-1.0/variance+component_gradient**2))
        - correction @ correction
    )
    return standard_normal_logpdf(z, 0.)+normalized_log_ratio, correction-z, float(trace)


def flows(schedule, grid, z, axes, displacement, weights, mass):
    """Compare two exact-termination VP transports and a Gaussian terminal counterfactual."""
    def exact(x, t):
        return signed_terms(x, axes, schedule.coefficients(t).alpha*displacement, weights, mass)

    def field(x, t):
        _, score, divergence = exact(x, t)
        return ScoreEvaluation(score, divergence)

    def terminal(x, t):
        return exact(x, t)[0]

    earlier, latest = grid["terminal_times"]
    require(0.0 < earlier < latest == 1.0, "Unexpected LC1 endpoint family")
    results = []
    for variant, end in (("strict", latest), ("tighter", latest), ("tighter", earlier)):
        atol = grid[f"{variant}_atol"]
        setting = FlowSettings(terminal_time=end, rtol=grid[f"{variant}_rtol"],
                               state_atol=atol, integral_atol=atol)
        results.append(integrate_probability_flow(z, field, schedule, terminal, setting,
                                                  check_integral_identity=True))
    strict, tighter, earlier = results
    gaussian_offset = standard_normal_logpdf(tighter.terminal_state, latest)-tighter.terminal_logpdf
    identity = max(abs(f.integral_identity_logpdf-f.model_logpdf) for f in results)
    return (strict.model_logpdf, tighter.model_logpdf, earlier.model_logpdf, gaussian_offset, identity,
            strict.nfe, tighter.nfe, earlier.nfe)


def source_fingerprint(y):
    return sha256(np.ascontiguousarray(y, dtype="<f8").tobytes()).hexdigest()


def numerical_summary(terms, grid):
    finite = np.isfinite(terms).all(axis=1)
    n = int(finite.sum())
    if n:
        v = terms[finite]
        gaps = dict(pair_error_range_nat=float(np.ptp(v[:, 0]-v[:, 1])),
                    analytic_tighter_max_nat=float(np.max(abs(v[:, 0]-v[:, 2]))),
                    strict_refinement_max_nat=float(np.max(abs(v[:, 1]-v[:, 2]))),
                    exact_terminal_sensitivity_max_nat=float(np.max(abs(v[:, 2]-v[:, 3]))),
                    gaussian_terminal_offset_max_nat=float(np.max(abs(v[:, 4]))),
                    integral_identity_max_nat=float(np.max(abs(v[:, 5]))))
        passed = (n == len(terms) and gaps["pair_error_range_nat"] <= grid["lc1_pair_range"]
                  and max(value for key, value in gaps.items() if key != "pair_error_range_nat")
                  < grid["refine_terminal"])
    else:
        gaps = dict.fromkeys(("pair_error_range_nat", "analytic_tighter_max_nat", "strict_refinement_max_nat",
                              "exact_terminal_sensitivity_max_nat", "gaussian_terminal_offset_max_nat",
                              "integral_identity_max_nat"))
        passed = False
    return dict(finite_nodes=n, passed=passed, **gaps)


def run_lc1(output, cfg, observations, model):
    """Evaluate production density and VP numerical sensitivity on sealed probes."""
    start = perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    grid = cfg["grid"]
    archive_path = output / "lc1-values.npz"
    fields, rows = {}, []
    job = runpy.run_path(str(S / "verify-tdcii-risk-development.py"))
    shape = job["frozen_shape"]
    opts, mass = k_pins(model), model.fit_opt["lambda_value"]
    schedule = VPSchedule(grid["beta_start"], grid["beta_end"])
    for index, anchor, y, bounds in fixed_probes(cfg, observations, model):
        points = lc1_nodes(grid, anchor, bounds, model.direction)
        terms = np.full((len(points), 2, len(model.seeds), len(FLOW_FIELDS)), np.nan)
        failures = []
        for j, point in enumerate(points):
            z, axes, q, det = prepared(model, y, point)
            for i, law in enumerate(("G", "P")):
                for w, seed in enumerate(model.seeds):
                    state = model.states[w]
                    shift, _, weights, _ = shape(q, np.zeros(10), model.anchor, state, opts)
                    analytic = standard_normal_logpdf(z[i], 0.) + det
                    analytic += evaluate(state, model.anchor, model.fit_opt, z[i:i+1], axes, q[None])[0][0]
                    try:
                        values = np.asarray(flows(schedule, grid, z[i], axes, shift, weights, mass))
                        values[:3] += det
                        terms[j, i, w] = np.r_[analytic, values]
                    except (FlowError, ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
                        failures.append(dict(node=j, law=law, seed=int(seed), error=str(error),
                                             nfe=getattr(error, "nfe", None)))
        key = f"center-{index}"
        fields[f"{key}/theta"] = points
        fields[f"{key}/values"] = terms
        fields[f"{key}/observations"] = y
        for i, law in enumerate(("G", "P")):
            for w, seed in enumerate(model.seeds):
                rows.append(dict(center=index, law=law, seed=int(seed), nodes=len(points),
                                 observation_sha256=source_fingerprint(y[i]),
                                 failures=[e for e in failures if e["law"] == law and e["seed"] == seed],
                                 **numerical_summary(terms[:,i,w], grid)))
        print(f"Item 04 LC1 fixed-y numeric center {index+1}/4, {len(points)} nodes", flush=True)
    atomic_npz(archive_path, **fields)
    return dict(passed=bool(rows and all(row["passed"] and not row["failures"] for row in rows)),
                rows=rows, columns=list(FLOW_FIELDS), wall_seconds=perf_counter()-start,
                archive={"path": archive_path.name, "sha256": sha(archive_path)},
                production_target="exact normalized finite-mixture density; numerical VP transport is an audit",
                terminal_time_substitution="standard Gaussian at t=1 is a diagnostic; exact mixture is the reference")


def matched_evaluator(model, positions):
    """Evaluate the archived A-matched block approximation in the D/B physical measure."""
    blocks = projected_matched_blocks(positions)

    def evaluate_matched(y, theta):
        raw = (y * model.scale).reshape(len(y), -1, 6)
        covariance = blocks(theta)
        scale = np.sqrt(covariance.diagonal(axis1=-2, axis2=-1))
        chol = np.linalg.cholesky(covariance/scale[..., None]/scale[:, None, :])
        z = np.linalg.solve(chol[None], (raw/scale)[..., None])[..., 0]
        jac = np.log(chol.diagonal(axis1=-2, axis2=-1)*scale).sum()
        return -.5*np.sum(z*z+np.log(2*np.pi), axis=(1, 2))-jac

    return evaluate_matched


def as_json_cut(cut):
    return dict(axes=cut["axes"], mode=cut["mode"], coordinates=[x.tolist() for x in cut["coordinates"]],
                ids=cut["ids"].tolist())


def cut_summary(cut, likelihood, model_names):
    ids = cut["ids"]
    coords = cut["coordinates"]
    data = likelihood[ids]
    zeros = np.argwhere(ids == 0)
    require(zeros.shape == (1, ids.ndim), "Cut is missing its unique injection anchor")
    anchor = tuple(zeros[0])
    outcome = {}
    for i, name in enumerate(model_names):
        a = data[..., i]
        at_peak = np.unravel_index(np.argmax(a), a.shape)
        info = dict(peak=[float(x[p]) for p, x in zip(at_peak, coords, strict=True)],
                    peak_delta_nat=float(a[at_peak]), peak_ties=int(np.count_nonzero(a == a.max())),
                    peak_on_edge=[p in (0, len(x)-1) for p, x in zip(at_peak, coords, strict=True)],
                    peak_shift_vs_dense_nat=float(a[at_peak]-a[np.unravel_index(np.argmax(data[..., 1]), a.shape)]),
                    anchor_curvature=[])
        for j, (x, k) in enumerate(zip(coords, anchor, strict=True)):
            if 0 < k < len(x)-1:
                ix = list(anchor)
                ix[j] = slice(k-1, k+2)
                low, middle, high = a[tuple(ix)]
                h, fp = np.diff(x[k-1:k+2])
                curvature = 2*((high-middle)/fp-(middle-low)/h)/(fp+h)
                info["anchor_curvature"].append(float(curvature))
            else:
                info["anchor_curvature"].append(None)
        if ids.ndim == 2:
            ridge = np.argmax(a, axis=1)
            info["ridge_second_axis"] = coords[1][ridge].tolist()
            info["ridge_delta_nat"] = a[np.arange(len(ridge)), ridge].tolist()
            p, q = anchor
            mixed = None
            if 0 < p < a.shape[0]-1 and 0 < q < a.shape[1]-1:
                span_x = coords[0][p+1]-coords[0][p-1]
                span_y = coords[1][q+1]-coords[1][q-1]
                mixed = (a[p+1,q+1]-a[p+1,q-1]-a[p-1,q+1]+a[p-1,q-1])/(span_x*span_y)
            info["anchor_mixed_curvature"] = float(mixed) if mixed is not None else None
        outcome[name] = info
    return dict(axes=cut["axes"], mode=cut["mode"], models=outcome)


def independent_density():
    data = runpy.run_path(str(S / "verify-tdcii-item03.py"))
    # Equivalent per-channel contraction validated and archived in Item 03.
    faster = runpy.run_path(str(S / "verify-item03-channel-blas.py"))
    data["IndependentKernel"].project = faster["channel_blas"]
    prior = data["read"]("configs/research/route-b/tdcii-v191-step028-redo.json")
    weights = data["array"](data["REDO"] / "physical.npz", "scale", "basis", "raw_basis")
    return data["IndependentDensity"](weights, prior)


def run_lc4(output, cfg, observations, model):
    """Complete same-observation conditional cuts and a separate exact algebra replay."""
    start = perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    grid = cfg["grid"]
    matched = matched_evaluator(model, grid["positions"])
    replay = independent_density()
    names = [MODEL_A, MODEL_D, *[f"B-{seed}" for seed in model.seeds]]
    fields, points_geometry, rows = {}, {}, []
    for index, anchor, y, bounds in fixed_probes(cfg, observations, model):
        points, cuts = plan_grid(grid, anchor, bounds)
        key = f"center-{index}"
        fields[f"{key}/theta"] = points
        fields[f"{key}/observations"] = y
        points_geometry[key] = [as_json_cut(cut) for cut in cuts]
        raw = np.stack([np.column_stack((matched(y, theta), model.clean_log_likelihood(y, theta)))
                        for theta in points])
        strict = np.stack([replay.at(theta, y) for theta in points])
        require(np.isfinite(raw).all() and np.isfinite(strict).all(), "Nonfinite fixed-observation grid")
        delta = raw-raw[0]
        covariance = delta[..., 1]-delta[..., 0]
        learning = delta[..., 2:]-delta[..., 1, None]
        total = delta[..., 2:]-delta[..., 0, None]
        decomposition = np.max(abs(total-covariance[..., None]-learning), axis=(0, 2))
        replay_abs = np.max(abs(raw[..., 1:]-strict), axis=(0, 2))
        replay_gap = np.max(np.ptp(raw[..., 1:]-strict, axis=0), axis=1)
        values = dict(raw=raw, replay=strict, delta=delta, delta_D_minus_A=covariance, delta_B_minus_D=learning,
                      delta_B_minus_A=total)
        fields.update({f"{key}/{name}": v for name, v in values.items()})
        for i, law in enumerate(("G", "P")):
            rows.append(dict(center=index, law=law, nodes=len(points), one_dimensional_cuts=20, planes=4,
                             observation_sha256=source_fingerprint(y[i]),
                             decomposition_max_nat=float(decomposition[i]),
                             independent_density_abs_max_nat=float(replay_abs[i]),
                             independent_pair_error_range_max_nat=float(replay_gap[i]),
                             largest_abs_covariance_change_nat=float(np.max(abs(covariance[:, i]))),
                             largest_abs_learned_change_nat=np.max(abs(learning[:, i]), axis=0).tolist(),
                             cuts=[cut_summary(cut, delta[:,i], names) for cut in cuts],
                             passed=bool(decomposition[i] <= grid["decomposition_abs"]
                                         and replay_abs[i] <= grid["analytic_replay_abs"]
                                         and replay_gap[i] <= grid["lc1_pair_range"])))
        print(f"Item 04 LC4 grid center {index+1}/4, {len(points)} nodes", flush=True)
    path = output / "lc4-grids.npz"
    atomic_npz(path, **fields)
    return dict(passed=bool(rows and all(x["passed"] for x in rows)), rows=rows,
                geometry=points_geometry, columns=names, archive={"path": path.name, "sha256": sha(path)},
                interpretation="Fixed other coordinates at injection; peak shifts are diagnostic",
                matched_measure="raw conditioned XYZ2 blocks; common fixed basis Jacobian removed from all",
                wall_seconds=perf_counter()-start)


def lc3_ode_witness(output, cfg, observations, model):
    """Audit fixed-y derivatives with PF on first and maximum-norm physical observations."""
    start = perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    grid = cfg["grid"]
    all_theta, all_obs = observations["theta"], observations["obs"]
    bounds = np.asarray(model.cfg["design"]["bounds"])
    directions = np.asarray(model.direction)[:3]
    steps = cfg["lc3"]["steps"]
    h = steps[0]
    require(np.array_equal(steps, [h, h/2]) and h > 0 and all_theta.shape == (4, 10)
            and all_obs.shape[0] == 4 and all_obs.shape[2:] == (2, DIM)
            and all_obs.shape[1] >= 2 and np.isfinite(all_obs).all(), "LC3 physical witness shape")
    limit = cfg["lc3"].get("numerical_budget", .05)
    evidence, rec = {}, []
    buffer = np.zeros((4, 2, 2, 3))
    schedule = VPSchedule(grid["beta_start"], grid["beta_end"])
    shape = runpy.run_path(str(S / "verify-tdcii-risk-development.py"))["frozen_shape"]
    mass, options = model.fit_opt["lambda_value"], k_pins(model)
    for k, theta in enumerate(all_theta):
        z, *_ = prepared(model, all_obs[k].reshape(-1, DIM), theta)
        largest = np.argmax(np.sum(z.reshape(all_obs.shape[1], 2, DIM)**2, axis=2), axis=0)
        y = np.stack((all_obs[k, 0], all_obs[k, largest, np.arange(2)]))
        rows = [dict(center=k, law=law, selected_pairs=[0, int(largest[i])],
                     observation_sha256=[source_fingerprint(yy) for yy in y[:, i]])
                for i, law in enumerate(("G", "P"))]
        # step, direction, endpoint, witness, law, seed, flow field
        terms = np.empty((2, 3, 2, 2, 2, 2, len(FLOW_FIELDS)))
        for si, step in enumerate(steps):
            for j, direction in enumerate(directions):
                for endpoint, sign in enumerate((-1., 1.)):
                    t = theta+sign*step*direction
                    require((t >= bounds[:, 0]).all() and (t <= bounds[:, 1]).all(),
                            "LC3 PF witness leaves frozen prior")
                    current = actual_flows_for(model, y.reshape(-1, DIM), t, shape, mass, options, schedule, grid)
                    terms[si, j, endpoint] = current.reshape(2, 2, 2, len(FLOW_FIELDS))
        diff = (terms[:, :, 1, ..., :4]-terms[:, :, 0, ..., :4])/(2*np.asarray(steps)[:, None, None, None, None, None])
        discrepancy = abs(diff[..., 1:]-diff[..., :1])
        # Max over h, h/2 and both witnesses and three independent PF variants.
        buffer[k] = np.max(discrepancy, axis=(0, 2, 5)).transpose(1, 2, 0)
        for i, row in enumerate(rows):
            row["maximum_pf_derivative_error_nat_per_u"] = float(buffer[k, i].max())
            row["maximum_terminal_offset_nat"] = float(abs(terms[..., i, :, 4]).max())
            row["passed"] = (row["maximum_pf_derivative_error_nat_per_u"] <= limit
                             and row["maximum_terminal_offset_nat"] < grid["refine_terminal"])
        rec.extend(rows)
        key = f"center-{k}"
        evidence[f"{key}/values"] = terms
        evidence[f"{key}/theta"] = theta
        evidence[f"{key}/observations"] = y
        evidence[f"{key}/indices"] = np.stack((np.zeros(2, dtype=int), largest))
    path = output / "lc3-pf-witnesses.npz"
    atomic_npz(path, **evidence)
    return (dict(passed=bool(rec and all(row["passed"] for row in rec)),
                 rows=rec, wall_seconds=perf_counter()-start, steps=steps,
                 columns=list(FLOW_FIELDS), max_pf_derivative_error_nat_per_u=float(buffer.max()),
                 archive={"path":path.name,"sha256":sha(path)}), buffer)


def actual_flows_for(model, y, theta, shape, mass, options, schedule, grid):
    """Evaluate diagnostic normalized flow variants at one theta for fixed rows."""
    z, axes, q, det = prepared(model, y, theta)
    values = np.empty((len(y),len(model.seeds),len(FLOW_FIELDS)))
    for seed_index, state in enumerate(model.states):
        shift, _, weights, _ = shape(q, np.zeros(10), model.anchor, state, options)
        for i, point in enumerate(z):
            analytic = standard_normal_logpdf(point, 0.) + det
            analytic += evaluate(state, model.anchor, model.fit_opt, point[None], axes, q[None])[0][0]
            terms = np.asarray(flows(schedule, grid, point, axes, shift, weights, mass))
            terms[:3] += det
            values[i, seed_index] = np.r_[analytic, terms]
    return values


def audit_lc1_lc4(output, cfg, observations, model, lc1, lc4):
    """Rebuild each decision and compare every archived likelihood value to pinned models."""
    start = perf_counter()
    grid = cfg["grid"]
    matched = matched_evaluator(model,grid["positions"])
    ref = independent_density()
    results = {}
    paths = [output/stage["archive"]["path"] for stage in (lc1,lc4)]
    require([sha(p) for p in paths] == [stage["archive"]["sha256"] for stage in (lc1,lc4)],
            "Changed LC1/LC4 archive")
    names = [MODEL_A,MODEL_D,*[f"B-{seed}" for seed in model.seeds]]
    with np.load(paths[0], allow_pickle=False) as probe, np.load(paths[1], allow_pickle=False) as archive_grid:
        lg_terms, gg_terms = [], []
        for k, anchor, y, bounds in fixed_probes(cfg, observations, model):
            prefix = f"center-{k}"
            p_points = lc1_nodes(grid, anchor, bounds, model.direction)
            g_points, cuts = plan_grid(grid, anchor, bounds)
            np.testing.assert_array_equal(p_points,probe[f"{prefix}/theta"])
            np.testing.assert_array_equal(g_points,archive_grid[f"{prefix}/theta"])
            np.testing.assert_array_equal(y,probe[f"{prefix}/observations"])
            np.testing.assert_array_equal(y,archive_grid[f"{prefix}/observations"])
            require(lc4["geometry"][prefix] == [as_json_cut(c) for c in cuts], "Changed LC4 grid geometry")
            # The independent evaluator assembles both signs explicitly and uses its
            # own GLS whitening, Gaussian determinant and transfer contractions.
            probe_shape = probe[f"{prefix}/values"]
            probe_replay = np.stack([ref.at(p,y)[:,1:] for p in p_points])
            pgap = float(np.max(abs(probe_replay-probe_shape[...,0])))
            require(pgap <= grid["analytic_replay_abs"], "LC1 analytic independent replay mismatch")
            for i, law in enumerate(("G","P")):
                for j, seed in enumerate(model.seeds):
                    stats = numerical_summary(probe_shape[:,i,j],grid)
                    row = next(r for r in lc1["rows"] if (r["center"],r["law"],r["seed"])==(k,law,seed))
                    require(all(row[key]==value for key,value in stats.items()),"LC1 registered decision drift")
                    lg_terms.append(dict(center=k,law=law,seed=int(seed),nodes=len(p_points),**stats))
            strict_g = np.stack([np.column_stack((matched(y,t),ref.at(t,y))) for t in g_points])
            np.testing.assert_allclose(strict_g[...,1:], archive_grid[f"{prefix}/replay"],
                                       atol=1e-12,rtol=0)
            raw = archive_grid[f"{prefix}/raw"]
            replay_error = float(np.max(abs(strict_g-raw)))
            require(replay_error <= grid["analytic_replay_abs"], "LC4 full grid exact-algebra replay mismatch")
            dif = raw-raw[0]
            d_a = dif[...,1]-dif[...,0]
            b_d = dif[...,2:]-dif[...,1,None]
            b_a = dif[...,2:]-dif[...,0,None]
            for label, array in (("delta",dif),("delta_D_minus_A", d_a),
                                 ("delta_B_minus_D", b_d),("delta_B_minus_A", b_a)):
                np.testing.assert_array_equal(archive_grid[f"{prefix}/{label}"],array)
            closure = float(np.max(abs(b_a-d_a[...,None]-b_d)))
            require(closure <= grid["decomposition_abs"], "LC4 likelihood decomposition drift")
            for i, law in enumerate(("G","P")):
                row = next(r for r in lc4["rows"] if (r["center"],r["law"])==(k,law))
                require(row["cuts"]==[cut_summary(c,dif[:,i],names) for c in cuts], "LC4 cut diagnostics drift")
            gg_terms.append(dict(center=k,full_grid_nodes=len(g_points),independent_abs_gap_nat=replay_error,
                                 decomposition_gap_nat=closure,lc1_independent_abs_gap_nat=pgap))
    results["lc1_cells"] = lg_terms
    results["lc4_centers"] = gg_terms
    results["passed"] = bool(lc1["passed"] and lc4["passed"] and all(row["passed"] for row in lg_terms))
    results["wall_seconds"] = perf_counter()-start
    return results
