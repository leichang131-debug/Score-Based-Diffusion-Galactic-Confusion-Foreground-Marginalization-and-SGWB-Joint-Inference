"""Generate the conditional 02.8 physical development panel after dictionary admission."""

import argparse
import copy
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular

from tdcii_axis_diagnostics import explicit_tails, gaussian_mixture_tails
from tdcii_axis_tail import physical_tails
from tdcii_budget_data import C, R, S, archive, aunit, contractions, library, read, require, save, sha
from tdcii_budget_explicit import standardized_moments
from tdcii_dictionary_basis import oracle_screen
from tdcii_domain_pairs import paired_observations, prior_identity_hashes
from tdcii_explicit_tensor import compare_tensors

DIM = 60
HASH_KEYS = ("ACC_standard", "OMS_standard", "SGWB_standard", "phase", "G_source",
             "stationary", "observation", "foreground", "stationary_scaled", "observation_scaled")


def runner():
    return runpy.run_path(str(Path(__file__).with_name("run-tdcii-v191-step028-redo.py")))


def panel_geometry(cfg, screen, prior, run):
    theta, layer, split = run["development_centers"](cfg, (0, 1, 2))
    fit = split != 2
    for name, value in (("theta", theta), ("layer", layer), ("partition", split)):
        require(np.array_equal(screen[name], value[fit]), "Screen center or split changed")
    spec = cfg["post_screen"]
    bounds = np.asarray(cfg["design"]["bounds"])
    rng = np.random.default_rng(cfg["streams"]["power_centers"])
    quantiles = rng.uniform(*cfg["design"]["base_quantiles"], size=(spec["physical_power_centers"], 10))
    power = bounds[:, 0] + quantiles * np.ptp(bounds, axis=1)
    theta = np.vstack((theta, power))
    layer = np.r_[layer, np.full(len(power), -1)]
    split = np.r_[split, np.full(len(power), 3)]
    require(np.array_equal(np.bincount(split), [38, 24, 48, 64]), "Physical partitions")
    distances = run["duplicate_theta"](theta, cfg)
    new_projections = [
        aunit(np.random.default_rng([cfg["streams"]["projections"], tag]).normal(size=(24, DIM)))
        for tag in (3, 4)
    ]
    tail = prior["white_directions"][prior["tail_roles"]]
    white = np.vstack((screen["directions"], *new_projections, tail))
    role = np.repeat([0, 1, 2, 3, 4], [16, 24, 24, 24, 8])
    tail_roles = np.flatnonzero(role == 4)
    return theta, layer, split, white, role, tail_roles, distances


def historical_hashes(previous, prior, screen, ids, reference):
    for key in HASH_KEYS:
        reference.setdefault(key, set())
    for key, hashes in prior_identity_hashes(ids).items():
        reference.setdefault(key, set()).update(hashes)
    for j, key in enumerate(HASH_KEYS[:6]):
        reference[key].update(previous["draw_hashes"][j].ravel())
    for j, key in enumerate(HASH_KEYS[6:8]):
        reference[key].update(previous["observation_hashes"][j].ravel())
    for j, key in enumerate(HASH_KEYS[:5]):
        reference[key].update(prior["draw_hashes"][:, :, j].ravel())
        reference[key].update(screen["timing_hashes"][:, j])
    for key in HASH_KEYS[5:8]:
        reference[key].update(prior[f"{key}_hash"].ravel())
    reference["stationary_scaled"].update(prior["draw_hashes"][:, :, 5].ravel())
    reference["stationary_scaled"].update(screen["timing_hashes"][:, 5])
    reference["observation_scaled"].update(row_hash(y) for y in screen["timing_y"])
    return reference


def row_hash(row):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(row, dtype="<f8")).hexdigest()


def archive_hashes(current, pair, scale):
    for j, key in enumerate(HASH_KEYS[:5]):
        current[key].extend(pair["hashes"][:, j])
    for key, rows in (
        ("stationary", pair["components"].sum(axis=1) * scale),
        ("observation", pair["y"] * scale),
        ("foreground", pair["foreground"].reshape(-1, DIM) * scale),
        ("observation_scaled", pair["y"]),
    ):
        current[key].extend(row_hash(row) for row in rows)
    current["stationary_scaled"].extend(pair["hashes"][:, 5])


def tail_panel(batches, banks, transform, amp, directions, lam, root_limit, valid):
    pull = transform @ directions.T
    magnitudes = [
        np.hypot(ac @ (amp[band] * pull[cols]), si @ (amp[band] * pull[cols]))
        for band, cols, ac, si in batches
    ]
    truth = physical_tails(np.concatenate(magnitudes))
    normal = gaussian_mixture_tails(np.zeros(1), np.ones(1), np.ones(1), root_limit)
    estimates = [np.tile(normal, (len(directions), 1))]
    for bank, accepted in zip(banks[1:], valid[1:], strict=True):
        if not accepted:
            estimates.append(np.zeros_like(truth["values"]))
            continue
        mass, probes = [], []
        for block in bank:
            vectors = amp[block.band] * block.vectors
            tw = transform[block.columns]
            norm2 = np.einsum("ij,ij->i", vectors @ (tw @ tw.T), vectors)
            mass.append(norm2**2 / 4)
            probes.append((vectors @ pull[block.columns]) / np.sqrt(norm2)[:, None])
        strengths, projected = np.concatenate(mass), np.concatenate(probes)
        estimates.append(explicit_tails(strengths, projected, strengths.sum(), lam, root_limit))
    error = np.stack((truth["truncation_bound"], truth["taylor_cdf_bound"]), axis=-1)
    return truth["values"], np.stack(estimates), truth["refinement_abs"], error


def generate_physical(root, cfg):
    """Return the committed artifact path and its receipt; never read reserved streams."""
    screen_path = root / "screen.json"
    screen_receipt = read(screen_path)
    decision = read(root / "decision.json")
    rank = screen_receipt["selected_rank"]
    require(rank in cfg["dictionary"]["ranks"] and rank == decision["dictionary_selected"]
            and decision["screen_sha256"] == sha(screen_path)
            and not decision["reserved_streams_opened"] and all(decision["sampling"].values()),
            "Dictionary screen must pass before physical generation")
    screens = screen_receipt["panels"]
    require(rank == next(r["rank"] for r in screens if r["pass_screen"]), "Smallest passing dictionary")
    stage = root / "screen-data.npz"
    require(screen_receipt["screen_panel_sha256"] == sha(stage), "Screen array identity")
    path = root / "physical.npz"
    receipt_path = root / "physical-receipt.json"
    if path.exists() or receipt_path.exists():
        receipt = read(receipt_path)
        require(receipt["panel_sha256"] == sha(path), "Existing physical panel identity")
        require(receipt["screen_sha256"] == sha(screen_path), "Existing screen identity")
        require(receipt["code_sha256"] == sha(Path(__file__)), "Existing physical implementation identity")
        return path, receipt

    start = perf_counter()
    run = runner()
    stage_data = archive(stage)
    prior = archive(R / "v191-step027/panel.npz")
    previous = archive(R / "v191-step028/physical.npz")
    parent = runpy.run_path(str(S / "run-tdcii-v191-step027.py"))
    parent_cfg = read(C / "tdcii-v191-step027.json")
    theta, layer, split, white, roles, tail_roles, distances = panel_geometry(cfg, stage_data, prior, run)
    scale, directions = prior["fixed_scale"], prior["directions"]
    raw_basis = stage_data["templates_raw"][:rank]
    begin = perf_counter()
    batches, gram, ids, kernel, basis, instruments, banks, caches, source = library(
        dict(observation=cfg["observations"]), scale, prior["anchor_selection"])
    bank_seconds = perf_counter() - begin
    require(np.array_equal(ids, prior["source_ids"]) and np.array_equal(ids, stage_data["source_ids"]),
            "Frozen source identity")
    history = historical_hashes(previous, prior, stage_data, ids,
                                parent["historical_observations"](parent_cfg, scale))
    del previous
    new_cfg = dict(design=copy.deepcopy(cfg["design"]), evaluation=parent_cfg["evaluation"])
    expect = cfg["post_screen"]
    pairs = [expect["physical_pairs_per_fit_center"], expect["physical_pairs_per_tune_center"],
             expect["physical_pairs_per_holdout_center"], expect["physical_power_pairs"]]
    cap, lam = cfg["dictionary"]["oracle_delta_limit"], cfg["dictionary"]["lambda_value"]
    like_cfg = dict(lambda_value=lam, delta_cap=cfg["numeric"]["cap"])
    max_rows = 2 * max(pairs)
    log_scale = np.log(scale).sum()
    root_limit = parent_cfg["evaluation"]["thresholds"]["tail_mixture_root_abs"]
    current = {key: [] for key in HASH_KEYS}
    output = []
    replay = 0.
    maxima = dict(phase_closure=0., covariance_closure=0., E_fourth=0., explicit_delta=0.,
                  oracle_kkt=0., source_covariance=0.)
    times = np.zeros(6)
    counts = np.zeros(3, dtype=int)
    for i, (point, part) in enumerate(zip(theta, split, strict=True)):
        before = perf_counter()
        covariance, amp, dc, dl, chol, tw = run["geometry"](kernel, basis, point, directions)
        new_cfg["design"]["replicates"] = pairs[part]
        # Stage-I tune indices are in [0, 62); tune retest draw IDs are in [1000, 1174).
        draw_center = i + (1000 if part == 1 else 0)
        pair = paired_observations(batches, gram, ids, covariance, amp, dc, dl, *instruments,
                                   point, directions, new_cfg, draw_center, part)
        archive_hashes(current, pair, scale)
        maxima["source_covariance"] = max(maxima["source_covariance"], pair["covariance_closure"])
        y = pair["y"]
        z = solve_triangular(chol, y.T, lower=True).T @ basis
        times[0] += perf_counter() - before
        center_args = (covariance, amp, dc, dl)
        begin = perf_counter()
        logs, scores, _, valid, delta = parent["prepared"](center_args, banks, log_scale, like_cfg, y)
        timings = []
        for bank in ((banks[j],) for j in range(3)):
            tick = perf_counter()
            parent["prepared"](center_args, bank, log_scale, like_cfg, y[:1])
            timings.append(perf_counter() - tick)
        times[1] += perf_counter() - begin
        replay = max(replay, float(np.max(np.abs(scores[0, ::2] - pair["teacher"][::2]))))
        counts += ~valid
        begin = perf_counter()
        lab = oracle_screen(caches, tw, amp, raw_basis, white, (rank,), 2 * lam * cap**4, lam)
        t = compare_tensors(caches, tw, amp, white)
        times[2] += perf_counter() - begin
        begin = perf_counter()
        source_var, k4, k6 = contractions(batches, tw, amp, white)
        fg = np.einsum("b,bij->ij", amp**2, gram)
        other_var = np.einsum("pi,ij,pj->p", white, tw.T @ (covariance - fg) @ tw, white)
        maxima["phase_closure"] = max(maxima["phase_closure"], float(np.max(np.abs(k4 - lab["true_k4"]))))
        maxima["covariance_closure"] = max(maxima["covariance_closure"],
                                           float(np.max(np.abs(source_var + other_var - 1))))
        maxima["oracle_kkt"] = max(maxima["oracle_kkt"], float(lab["kkt"][0]))
        explicit = [
            standardized_moments(tw, amp, white, bank, j == 1)
            for j, bank in enumerate(banks[1:])
        ]
        e_mass = np.array([r[0] for r in explicit])
        explicit_k4 = np.stack([r[1] for r in explicit])
        explicit_k6 = np.stack([16 * lam * (h / (2 * lam))**1.5 * w6 / h
                                for h, _, w6, _ in explicit])
        maxima["E_fourth"] = max(maxima["E_fourth"],
                                 float(np.max(np.abs(explicit_k4[0] - k4))),
                                 float(np.max(np.abs(t["K_E"] - t["K_ref"]))))
        maxima["explicit_delta"] = max(maxima["explicit_delta"],
                                       float(np.max(np.abs((e_mass / (2 * lam))**.25 - delta[1:]))))
        times[3] += perf_counter() - begin
        begin = perf_counter()
        if part == 2:
            truth, tails, refinement, tail_bound = tail_panel(
                batches, banks, tw, amp, white[tail_roles], lam, root_limit, valid)
        else:
            truth = np.zeros((len(tail_roles), 3))
            tails = np.zeros((3, *truth.shape))
            refinement = np.zeros_like(truth)
            tail_bound = np.zeros((len(tail_roles), 2))
        times[4] += perf_counter() - begin

        def pad(a, axis=0):
            pad_width = [(0, 0)] * a.ndim
            pad_width[axis] = (0, max_rows - len(y))
            return np.pad(a, pad_width)

        output.append(dict(
            obs=pad(y), z=pad(z), teacher=pad(pair["teacher"]), valid=np.arange(max_rows) < len(y),
            reference_log=pad(logs, 1), reference_score=pad(scores, 1), reference_valid=valid,
            reference_delta=delta, reference_call_seconds=np.asarray(timings), covariance=covariance,
            covariance_tangent=dc, physical_K=lab["true_K"], physical_k4=k4, physical_k6=k6,
            tensor_norm_sq=lab["norm2_true"], physical_b=lab["b"], oracle_gram=lab["gram"],
            oracle=lab["strength"][0], oracle_delta=lab["delta"][0], oracle_delta_T=lab["delta_T"][0],
            explicit_K=np.stack((t["K_E"], explicit[1][3])), explicit_k4=explicit_k4,
            explicit_k6=explicit_k6, explicit_tensor_excess=np.r_[-t["norm_E_squared"],
                                                                t["compressed_delta_T"][0]],
            tail_truth=truth, reference_tails=tails, tail_refinement=refinement, tail_bound=tail_bound,
        ))
        if i == 0 or (i + 1) % 8 == 0 or i + 1 == len(theta):
            print(f"Physical 02.8 dictionary retest {i + 1}/{len(theta)} ({perf_counter() - start:.1f}s)",
                  flush=True)
    require(replay <= cfg["numeric"]["replay_abs"], "Dense G teacher replay")
    require(max(val for key, val in maxima.items() if key != "oracle_kkt")
            <= cfg["numeric"]["normalized_moment_abs"], "Physical and E moment closure")
    require(maxima["oracle_kkt"] <= cfg["dictionary"]["oracle_relative_kkt"], "Retest oracle KKT")
    all_standards = sum((current[key] for key in HASH_KEYS[:3]), [])
    require(len(set(all_standards)) == len(all_standards), "Standard component hash collision")
    duplicate_checks = {}
    for key, hashes in current.items():
        overlap = set(hashes) & history[key]
        require(len(set(hashes)) == len(hashes) and not overlap, f"Retest hash overlap: {key}")
        duplicate_checks[key] = dict(new_unique=len(hashes), prior_comparable=len(history[key]), overlap=0)
    arrays = {name: np.stack([row[name] for row in output]) for name in output[0]}
    begin = perf_counter()
    np.savez_compressed(path, **arrays, theta=theta, layer=layer, split=split, partition=split,
                        raw_basis=raw_basis, directions=directions, white_directions=white,
                        projection_role=roles, training_directions=white[roles == 0], tail_roles=tail_roles,
                        tail_valid=split == 2, source_ids=ids, basis=basis, scale=scale,
                        pair_counts=np.asarray(pairs)[split],
                        draw_hashes=np.array([current[key] for key in HASH_KEYS[:6]]),
                        observation_hashes=np.array([current[key] for key in HASH_KEYS[6:8]]),
                        stationary_scaled_hashes=np.array(current["stationary_scaled"]),
                        observation_scaled_hashes=np.array(current["observation_scaled"]))
    times[5] = perf_counter() - begin
    receipt = dict(panel_sha256=sha(path), screen_sha256=sha(screen_path), code_sha256=sha(Path(__file__)),
                   rank=rank, center_counts=np.bincount(split).tolist(),
                   pairs_per_center=pairs, parameter_history=distances, duplicate_checks=duplicate_checks,
                   projected_source_count=len(ids), source_sum_absolute=source[0], band_gram_absolute=source[1],
                   dense_g_teacher_replay_absolute=replay, closure=maxima, unsupported_reference_centers=counts.tolist(),
                   seconds=dict(bank=bank_seconds, pair_geometry=times[0], reference_calls=times[1],
                                tensor=times[2], explicit_moments=times[3], tails=times[4], compression=times[5],
                                total=perf_counter()-start), peak_rss_gib=run["peak"](),
                   archive_bytes=path.stat().st_size, reserved_streams_opened=False, sampling=cfg["sampling"])
    save(receipt_path, receipt)
    return path, receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config, _ = runner()["registration"]()
    generated, record = generate_physical(args.out, config)
    print(f"{generated} SHA-256 {record['panel_sha256']}", flush=True)
