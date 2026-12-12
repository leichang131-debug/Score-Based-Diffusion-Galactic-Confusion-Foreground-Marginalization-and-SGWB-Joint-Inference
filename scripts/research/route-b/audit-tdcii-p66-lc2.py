#!/usr/bin/env python3
"""Build the P6 generator's projected Gaussian oracle and audit frozen affine PF marginals."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import runpy
import sys
from time import perf_counter

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import block_diag, solve_triangular

ROOT = Path(__file__).resolve().parents[3]
ROUTE = ROOT / "scripts/research/route-b"
CACHE_DIR = ROOT / "results/research/route-a/p3-tdcii-correlated"
ARCHIVE = ROOT / "results/research/route-b/p66-tdcii"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, result):
    with path.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


def relative(a, b):
    return float(np.max(np.abs(a-b)) / np.max(np.abs(b)))


def points(cfg, registry):
    truth = np.asarray(registry["truth"])
    result = {"truth": truth}
    for name, overrides in cfg["directions"].items():
        end = truth.copy()
        for coordinate, value in overrides.items():
            end[int(coordinate)] = value
        for fraction in cfg["fractions"]:
            result[f"{name}/{fraction:g}"] = truth + fraction * (end - truth)
    bounds = np.asarray(registry["bounds"])
    if not all(np.all((t >= bounds[:, 0]) & (t <= bounds[:, 1])) for t in result.values()):
        raise ValueError("Probe outside registered parameter domain")
    return result


def build_oracle(args, cfg, registry):
    from Triangle.TDIFly import TDIFlyGB
    from sgwb_diffusion.likelihoods.gaussian import spectrum_components
    from sgwb_diffusion.physics.foreground import frequency_band_indices, target_band_power
    from sgwb_diffusion.physics.tdcii_detector import midpoint_sensitivity, snapshot_xyz_tables, xyz2_p_strings
    from sgwb_diffusion.physics.tdcii_finite_window import (
        complex_to_real, real_fft_projection, stationary_real_covariance,
    )
    from sgwb_diffusion.physics.tdcii_probe_cache import probe_band_moments
    from sgwb_diffusion.physics.tdcii_sgwb import sgwb_xyz_psd

    start = perf_counter()
    sys.path.insert(0, str(ROOT / "scripts/research/route-a"))
    pn = runpy.run_path(str(ROUTE / "run-tdcii-p6-pn.py"))
    context = pn["load_context"](point_index=1)
    pncfg, plan, layout, freq, driver, orbit, truth, catalogue, _, engine, pilot, pair, h0 = context
    np.testing.assert_array_equal(truth, registry["truth"])
    generation = read(ARCHIVE / "observation/generation.json")
    if generation["realization_id"] != cfg["observation_id"] or generation["p5_locked_read"]:
        raise ValueError("Generation scope differs")
    timings = {"context_seconds": perf_counter()-start}

    positions = np.asarray(cfg["positions"])
    cache_path = CACHE_DIR / "finite-window-cache.npz"
    cache_report = read(CACHE_DIR / "cache-build.json")
    if digest(cache_path) != cache_report["cache"]["sha256"]:
        raise ValueError("Correlated cache changed")
    with np.load(cache_path, allow_pickle=False) as f:
        cached = dict(f)
    np.testing.assert_array_equal(cached["probe_positions"], positions)
    np.testing.assert_array_equal(cached["frequency_hz"], freq[positions])
    np.testing.assert_array_equal(cached["day_start_tcb_s"], driver.time_tcb_s.reshape(2, -1)[:, 0])
    np.testing.assert_equal(cached["hubble_si"].item(), h0)
    if (len(catalogue) != cache_report["source_count"] or cached["quadrature_order"] != 64
            or engine != read(ROOT / "configs/research/route-a/tdcii-p2-convergence.json")["spectral_engine"]):
        raise ValueError("P3 and P6 source-law settings differ")
    _, fresh, _, _, _ = pn["P5"]["inputs"]()
    convergence = ROOT / fresh["convergence_archive_path"]
    if digest(convergence) != cache_report["convergence_sha256"]:
        raise ValueError("P3 and P6 use different simulator catalogues")
    bands, edges, powers = [cached[k] for k in (
        "populated_band_indices", "band_edges_hz", "uncut_catalogue_power"
    )]
    with np.load(convergence, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["recommended_uncut_band_power"][bands], powers)
    strings = xyz2_p_strings()

    def make(times, sparse):
        return TDIFlyGB(orbit, strings, times, Nsparse=sparse, drop_points=pilot["waveform_drop_points"])

    step = perf_counter()
    left, pseudo = probe_band_moments(
        make, catalogue, frequency_band_indices(catalogue[:, 1], edges), bands, layout,
        driver.time_tcb_s.reshape(2, -1), engine, positions,
    )
    timings["probe_moments_seconds"] = perf_counter()-step
    obs_row = {"stream_keys": generation["stream_keys"]}
    step = perf_counter()
    fg, _, moment = pn["foreground"]([obs_row], context)
    fg = fg[:, 0]
    timings["generator_replay_seconds"] = perf_counter()-step
    p6_positions = [pncfg["probe_positions"].index(int(i)) for i in positions]
    indices = np.arange(2*len(pncfg["probe_positions"])*3).reshape(2, -1, 3)[:, p6_positions].ravel()
    take = np.ix_(indices, indices)

    def foreground(theta):
        power = target_band_power(edges, theta[2:6], h0, cached["reference_frequency_hz"].item())[bands]
        return tuple(np.einsum("b,bij->ij", power / powers, a) for a in (left, pseudo))

    gl, gp = foreground(truth)
    errors = {
        "band_left_vs_p3": relative(left, cached["galactic_left"]),
        "band_pseudo_over_left_peak_vs_p3": float(np.max(np.abs(pseudo-cached["galactic_pseudo"]))/np.max(np.abs(left))),
        "truth_left_vs_p6_generator": relative(gl, moment["covariance"][take]),
        "truth_pseudo_over_left_peak_vs_p6_generator": float(np.max(np.abs(gp-moment["pseudo"][take]))/np.max(np.abs(gl))),
    }
    psds = pn["context_psds"](driver, orbit, truth, pair, h0)
    n, dt = len(driver.time_tcb_s), driver.cadence_s
    f = np.fft.rfftfreq(n, dt)[1:-1]
    np.testing.assert_array_equal(f, cached["stationary_frequency_hz"])
    transfer = np.fft.rfft(real_fft_projection(layout, positions), axis=-1)[:, 1:-1]
    errors["window_transfer_vs_p3"] = relative(transfer, cached["transfer"])
    midpoint = midpoint_sensitivity(orbit, driver.time_tcb_s[0], n*dt)
    oms_psd = snapshot_xyz_tables(midpoint, f, [])["oms_transfer"]
    nodes, weights = np.polynomial.legendre.leggauss(pair["sky_quadrature"]["latitude_nodes"])
    count = pair["sky_quadrature"]["longitude_nodes"]
    sky = [(2*np.pi*i/count, np.arcsin(x), w/(2*count))
           for i in range(count) for x, w in zip(nodes, weights)]
    response = snapshot_xyz_tables(midpoint, f, sky)["response"]

    def project(psd):
        return stationary_real_covariance(transfer, psd, n, dt)

    acc = project(psds["ACC"]/truth[0]**2)
    oms = project(oms_psd*1e-24)
    for tag, actual, name in (("ACC", acc, "acc_real_for_code_unit"), ("OMS", oms, "oms_real_for_code_unit")):
        errors[f"{tag}_unit_vs_p3"] = relative(actual, cached[name])
    _, ast0, sw0 = spectrum_components(f, truth)
    for name, omega in (("AST", ast0), ("SW", sw0)):
        errors[f"{name}_truth_psd_vs_p6"] = relative(sgwb_xyz_psd(f, omega, response, h0), psds[name])
    errors["response_vs_p3"] = relative(response*2, cached["summed_response"])

    # Check observation replay with the production generator on all retained bins.
    from sgwb_diffusion.data.tdcii_preprocessing import tdcii_spectra
    from sgwb_diffusion.physics.tdcii_pair import draw_stationary_xyz
    parts = {}
    psds["OMS"] = oms_psd * (truth[1]*1e-12)**2
    for name, psd in psds.items():
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(generation["stream_keys"][name])))
        xyz = draw_stationary_xyz(rng, psd, n, dt).reshape(2, -1, 3)
        parts[name] = tdcii_spectra(xyz, layout).fft_xyz
    if digest(args.evaluation) != generation["evaluation_sha256"]:
        raise ValueError("Archived evaluation components do not match the generation receipt")
    with np.load(args.evaluation, allow_pickle=False) as archived:
        np.testing.assert_array_equal(archived["theta"], truth)
        replay_errors = {name: relative(part, archived[name]) for name, part in parts.items()}
        replay_errors["foreground"] = relative(fg, archived["foreground"][:, 0])
    for i, law in enumerate(("G", "P")):
        with np.load(ARCHIVE / "observation" / f"{law}-B-linear.npz", allow_pickle=False) as b:
            replay_errors[law] = relative(sum(parts.values()) + fg[i], b["fft_xyz"])

    def exact_components(theta):
        gal = complex_to_real(*foreground(theta))
        _, ast, sw = spectrum_components(f, theta)
        return np.stack((gal, theta[0]**2*acc, theta[1]**2*oms,
                         project(sgwb_xyz_psd(f, ast, response, h0)),
                         project(sgwb_xyz_psd(f, sw, response, h0))))

    coordinates = points(cfg, registry)
    arrays = np.stack([exact_components(theta) for theta in coordinates.values()])
    np.savez_compressed(args.out / "oracle.npz", names=np.asarray(list(coordinates)),
                        theta=np.stack(list(coordinates.values())), components=arrays,
                        positions=positions, frequency=freq[positions])
    passed = (max(errors.values()) <= cfg["numerical"]["covariance_relative"]
              and max(replay_errors.values()) <= cfg["numerical"]["component_replay_state_peak_relative"])
    report = {
        "passed": passed, "dimension": arrays.shape[-1], "source_count": len(catalogue),
        "config_sha256": digest(args.config), "code_sha256": digest(Path(__file__)),
        "archive_sha256": digest(args.out / "oracle.npz"), "cache_sha256": digest(cache_path),
        "generation_sha256": digest(ARCHIVE / "observation/generation.json"),
        "evaluation_sha256": digest(args.evaluation), "scope": "P6 simulator moments, conditional on the registered fixed source catalogue",
        "coordinate_order": "Re then Im of raw FFTs, each in day/bin/XYZ order",
        "component_order": ["DWD", "ACC", "OMS", "AST", "SW"],
        "moment_relative_errors": errors, "observation_replay_peak_relative_errors": replay_errors,
        "timing": timings | {"total_seconds": perf_counter()-start},
        "python": sys.version.split()[0], "numpy": np.__version__,
    }
    write(args.out / "oracle.json", report)
    print(json.dumps(report, indent=2), flush=True)
    if not passed:
        raise ValueError("P6 finite-window oracle identity gate failed")


def gaussian_terms(x, mean, covariance):
    covariance = (covariance + covariance.T)/2
    scale = np.sqrt(np.diag(covariance))
    root = np.linalg.cholesky(covariance / scale[:, None] / scale[None, :])
    z = solve_triangular(root, (x-mean)/scale, lower=True)
    quad = float(z@z)
    logdet = float(2*(np.log(np.diag(root))+np.log(scale)).sum())
    return {"loglike": float(-0.5*(x.size*np.log(2*np.pi)+logdet+quad)),
            "quadratic": quad, "logdet": logdet}


def eval_oracle_flow(x, covariance, schedule, strict):
    from sgwb_diffusion.likelihoods.gaussian_reference import GaussianVPReference
    from sgwb_diffusion.likelihoods.probability_flow import evaluate_corrected_likelihood
    from sgwb_diffusion.likelihoods.residual_reference import CorrectedScore, GaussianScoreDifference

    eye = GaussianVPReference(np.zeros(x.size), np.eye(x.size), schedule)
    reference = GaussianVPReference(np.zeros(x.size), (covariance+covariance.T)/2, schedule)
    score = CorrectedScore(eye, GaussianScoreDifference(eye, reference))
    result = evaluate_corrected_likelihood(x, eye, score, schedule,
                                          lambda y, t: reference.evaluate(y, t).logpdf, strict)
    return float(result.log_b)


def affine_marginal(target, base, theta, positions, settings, *, verify_map=False):
    """Adjoint of the full affine flow, in moving eigen-coordinates of A."""
    import jax
    import jax.numpy as jnp

    vectors, mean0, var0, _ = base.eigen_coordinates(0.)
    vec = jnp.asarray(vectors)
    origin = jnp.asarray(mean0)
    initial_variance = jnp.asarray(var0)
    condition = jnp.asarray(target.params.code_to_network(theta))
    weights = jnp.asarray(target.weights)
    shape = target.state.shape
    n = target.state.size
    select = np.arange(n).reshape(shape)[:, positions].ravel()
    d = len(select)
    selector = np.zeros((d, n))
    selector[np.arange(d), select] = 1

    # VP schedule for this registered model is linear. Compile the same
    # beta/alpha convention directly to support the time argument in JAX.
    beta0, beta1 = target.schedule.beta_start, target.schedule.beta_end

    def moving(time):
        area = time*(beta0+0.5*(beta1-beta0)*time)
        signal = jnp.exp(-area)
        mean = jnp.exp(-0.5*area)*origin
        root = jnp.sqrt(signal*initial_variance-jnp.expm1(-area))
        return beta0+(beta1-beta0)*time, mean, root

    def field(time, coordinates):
        beta, mean, root = moving(time)
        state = (vec @ (mean+root*coordinates.reshape(shape))[..., None])[..., 0]
        score, _ = target.model.evaluate(weights, state, time, condition)
        derivative = (vec.swapaxes(-1, -2) @ score[..., None])[..., 0] / root
        return (-0.5*beta*derivative).ravel()

    field_jit = jax.jit(field)

    @jax.jit
    def adjoint(time, rows):
        bias, pullback = jax.vjp(lambda x: field(time, x), jnp.zeros(n, dtype=jnp.float64))
        return -jax.vmap(lambda row: pullback(row)[0])(rows), -(rows @ bias)

    def rhs(t, trajectory):
        matrix, bias = adjoint(min(t, 1.), trajectory[:d*n].reshape(d, n))
        return np.r_[np.asarray(matrix).ravel(), np.asarray(bias)]

    def solve(fun, t_span, start):
        fit = solve_ivp(fun, t_span, start, method="DOP853",
                        rtol=settings.rtol, atol=settings.state_atol)
        if not fit.success or fit.t[-1] != t_span[1] or not np.isfinite(fit.y[:, -1]).all():
            raise ValueError("Affine marginal propagation failed")
        return fit.y[:, -1], fit.nfev

    endpoint, nfe = solve(rhs, (0., settings.terminal_time), np.r_[selector.ravel(), np.zeros(d)])
    matrix = endpoint[:d*n].reshape(d, n)
    shift = endpoint[-d:]
    _, mean_t, var_t, _ = base.eigen_coordinates(settings.terminal_time)
    terminal_mean = (-mean_t/np.sqrt(var_t)).ravel()
    covariance_root = matrix / np.sqrt(var_t.ravel())[None, :]
    mean = shift + matrix @ terminal_mean
    cov = covariance_root @ covariance_root.T
    result = {"mean": mean, "cov": cov, "nfe": nfe}
    if verify_map:
        rng = np.random.default_rng(2606211)
        errors = []
        for z in (terminal_mean, terminal_mean + rng.normal(size=n)/np.sqrt(var_t.ravel())):
            back, _ = solve(lambda t, x: np.asarray(field_jit(t, x)), (settings.terminal_time, 0.), z)
            errors.append(float(np.max(np.abs(back[select] - (matrix @ z+shift))) /
                                max(1., np.max(np.abs(back[select])))))
        result["reverse_map_error"] = max(errors)
    return result


def evaluate_physical(args, cfg, registry):
    import jax
    from sgwb_diffusion.likelihoods.probability_flow import FlowSettings

    jax.config.update("jax_enable_x64", True)
    start = perf_counter()
    oracle_path = args.out / "oracle.npz"
    identity = read(args.out / "oracle.json")
    if (not identity["passed"] or digest(oracle_path) != identity["archive_sha256"]
            or digest(args.config) != identity["config_sha256"]):
        raise ValueError("Missing or changed oracle")
    with np.load(oracle_path, allow_pickle=False) as f:
        obs_covs, theta, positions, names = (f[k] for k in ("components","theta","positions","names"))
    registered = points(cfg, registry)
    np.testing.assert_array_equal(names, list(registered))
    np.testing.assert_array_equal(theta, list(registered.values()))
    prep = runpy.run_path(str(ROUTE / "prepare-tdcii-p66.py"))
    strict = FlowSettings(**registry["solver"]["strict_comparison"])
    raw_order = np.arange(6*2*len(positions)).reshape(2,2,len(positions),3).transpose(1,2,0,3).ravel()
    signs = np.tile([1,1,1,-1,-1,-1],2*len(positions))
    controls = read(ROOT / cfg["control_recipe"]["generic"])
    result = {"config_sha256": digest(args.config), "oracle_sha256": digest(oracle_path),
              "truth_grid_registry_sha256": digest(ROOT / cfg["truth_grid"] / "registry.json"),
              "code_sha256": digest(Path(__file__)), "targets": {},
              "physical_gaussian_screen": controls["gaussian"],
              "jax": jax.__version__, "numpy": np.__version__, "backend": jax.default_backend()}
    projected = {}
    for index in cfg["weight_indices"]:
        bound = {}
        for law in ("G", "P"):
            key = f"{law}-B-linear" + ("-seed2" if index else "")
            binding = registry["bindings"][key]
            if digest(ROOT / binding["receipt_path"]) != binding["receipt_sha256"]:
                raise ValueError("Target qualification changed")
            expect = binding["contract"]
            actual, _, _, _, target = prep["bind"](ARCHIVE / "observation", cfg["observation_id"], law, "B-linear",
                                                    expect["generation_sha256"], index)
            if actual != expect:
                raise ValueError("Runtime target differs from qualification")
            bound[law] = target
            result["targets"][key] = {"weights": actual["weights"], "fft_sha256": actual["fft_values_sha256"],
                                      "rows": {}}
        target = bound["G"]
        W = np.broadcast_to(target.white.matrix, (*target.state.shape, 6))[:, positions]
        states = {law: obj.state[:, positions] for law, obj in bound.items()}
        archived = {}
        for law in ("G", "P"):
            path = ROOT / cfg["truth_grid"] / "rows" / f"{law}-seed{index}.jsonl"
            archived[law] = [json.loads(line) for line in path.read_text().splitlines()]
        moments = []
        for i, (name, t, components) in enumerate(zip(names, theta, obs_covs, strict=True)):
            item_start = perf_counter()
            base = target.ref.prepare(t, target.schedule, whitening=target.white).gaussian
            vectors, center, variance, _ = base.eigen_coordinates(0.)
            V = vectors[:, positions]
            center, root = center[:, positions], np.sqrt(variance[:, positions])
            transform = (V.swapaxes(-1,-2) @ W) / root[..., None]
            transform = block_diag(*transform.reshape(-1,6,6))
            transform = transform * signs[None, :]
            transform = transform[:, np.argsort(raw_order)]
            exact_cov = transform @ components.sum(axis=0) @ transform.T
            A_cov = target.ref.raw_covariance(t)[:, positions]
            a_white = block_diag(*A_cov.reshape(-1,6,6))
            packed_transform = (V.swapaxes(-1,-2) @ W) / root[..., None]
            packed_transform = block_diag(*packed_transform.reshape(-1,6,6))
            a_error = float(np.max(np.abs(packed_transform @ a_white @ packed_transform.T - np.eye(len(signs)))))
            posterior = affine_marginal(target, base, t, positions, strict, verify_map=i==0)
            quick = affine_marginal(target, base, t, positions, target.fast)
            moments.append((posterior["mean"], posterior["cov"], quick["mean"], quick["cov"]))
            print(f"seed {index} {name}: strict {posterior['nfe']} evaluations, {perf_counter()-item_start:.2f} s", flush=True)
            for law, obj in bound.items():
                key = f"{law}-B-linear" + ("-seed2" if index else "")
                x = (((V.swapaxes(-1,-2) @ states[law][...,None])[...,0] - center)/root).ravel()
                A = gaussian_terms(x, np.zeros_like(x), np.eye(len(x)))
                B = gaussian_terms(x, posterior["mean"], posterior["cov"])
                O = gaussian_terms(x, np.zeros_like(x), exact_cov)
                Q = gaussian_terms(x, quick["mean"], quick["cov"])
                row = {"theta": t.tolist(), "A": A, "B": B, "G_star": O,
                       "B_production_loglike": Q["loglike"], "B_zero_mean": gaussian_terms(x, np.zeros_like(x), posterior["cov"]),
                       "A_whitening_max_error": a_error, "production_nfe": quick["nfe"],
                       "strict_nfe": posterior["nfe"], "shared_coordinate_log_abs_det": float(np.linalg.slogdet(transform)[1])}
                if i == 0:
                    row["B_reverse_map_error"] = posterior["reverse_map_error"]
                    row["oracle_flow_abs_error"] = abs(eval_oracle_flow(x, exact_cov, target.schedule, strict)-O["loglike"])
                    row["zero_flow_abs_error"] = abs(eval_oracle_flow(x, np.eye(len(x)), target.schedule, strict)-A["loglike"])
                    row["full_zero_residual_abs_error"] = abs(obj.evaluate(t, strict, zero=True).log_r)
                if i == 0:
                    row["oracle_covariance_asymmetry"] = relative(exact_cov, exact_cov.T)
                row["B_production_loglike"] += row["shared_coordinate_log_abs_det"]
                for model in ("A", "B", "G_star", "B_zero_mean"):
                    row[model]["loglike"] += row["shared_coordinate_log_abs_det"]
                # Full frozen PF is a separate sanity check on overlapping nodes, never subtracted from the projection.
                if i == 0 or name.endswith("/1"):
                    expected = next((r for r in archived[law] if r.get("theta") == t.tolist()), None)
                    if expected is not None:
                        saved = expected["evaluations"]["strict"]
                        direct = obj.evaluate(t, strict)
                        row["full_frozen_replay"] = {
                            "A": direct.log_g, "B": direct.log_b, "log_r": direct.log_r,
                            "archived": saved, "point_id": expected["point_id"]}
                result["targets"][key]["rows"][name] = row
        for key, items in zip(("mean", "cov", "fast_mean", "fast_cov"), zip(*moments, strict=True), strict=True):
            projected[f"B{index}_{key}"] = np.asarray(items)
        for law in ("G", "P"):
            key = f"{law}-B-linear" + ("-seed2" if index else "")
            records = result["targets"][key]["rows"]
            errors = np.asarray([r["B_production_loglike"]-r["B"]["loglike"] for r in records.values()])
            origin = records["truth"]
            for row in records.values():
                row["deltas"] = {k: row[k]["loglike"]-origin[k]["loglike"] for k in ("A","B","G_star","B_zero_mean")}
            delta = np.asarray([[r["deltas"][k] for k in ("A","B","G_star")] for r in records.values()])
            i, j = np.triu_indices(len(delta), 1)
            diff = delta[i]-delta[j]
            learn = float(np.sqrt(np.mean((diff[:,1]-diff[:,2])**2)))
            zero = float(np.sqrt(np.mean((diff[:,0]-diff[:,2])**2)))
            limit = min(controls["gaussian"]["candidate_pair_rmse_nat_max"],
                        zero*controls["gaussian"]["candidate_pair_rmse_fraction_of_zero_max"])
            result["targets"][key]["summary"] = {
                "projection_fast_strict_pair_nat": float(np.ptp(errors)), "pair_rmse_B_vs_G_star_nat": learn,
                "pair_rmse_A_vs_G_star_nat": zero, "gaussian_screen_limit_nat": limit,
                "gaussian_screen_passed": bool(learn <= limit) if law == "G" else None,
                "P_G_star_scope": "second-moment comparator only" if law == "P" else "exact generator likelihood on selected coordinates",
            }
    np.savez_compressed(args.out / "affine-marginals.npz", **projected)
    result["affine_marginals_sha256"] = digest(args.out / "affine-marginals.npz")
    result["wall_seconds"] = perf_counter()-start
    write(args.out / "physical.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("oracle", "physical"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path)
    args = parser.parse_args()
    cfg = read(args.config)
    if cfg["locked_test_access"] or not cfg["sampling_paused"]:
        raise ValueError("Unexpected scope change")
    registry = read(ROOT / cfg["truth_grid"] / "registry.json")
    if registry["protocol"]["observation_id"] != cfg["observation_id"]:
        raise ValueError("Truth grid observation mismatch")
    if args.stage == "oracle":
        if not args.evaluation:
            parser.error("oracle stage requires the original evaluation archive")
        build_oracle(args, cfg, registry)
    else:
        evaluate_physical(args, cfg, registry)


if __name__ == "__main__":
    main()
