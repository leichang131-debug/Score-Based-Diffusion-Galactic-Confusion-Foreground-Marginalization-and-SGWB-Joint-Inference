#!/usr/bin/env python3
"""Read-only, same-key workline E5 projection comparison and archived indicator replay."""

import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.sparse import diags


PROTOCOL = Path("configs/research/route-b/v194-step065a-tail-design/protocol.json")
HISTORICAL_PROTOCOL = Path("configs/research/route-b/v193-step065a/protocol.json")
ARCHIVE = Path("results/research/route-b/v193-step065a")
PROTOCOL_SHA256 = "4677823e1a13cc5d9f336cf35ed054aadd1b93752798e2a65384d12b9e3170fc"
EPS = np.finfo(np.float64).eps


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def digest(data):
    return sha256(data).hexdigest()


def array_digest(values, dtype="<f8"):
    return digest(np.ascontiguousarray(values, dtype=dtype).tobytes())


def keyed_generator(root, role):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([root, role])))


def gamma(length):
    # Use eps, twice the unit roundoff, to also cover rounding of the bound.
    return length * EPS / (1 - length * EPS)


def guarded_exceed(values, radii, thresholds, fallback):
    """Certify strict |z| > t from an enclosure, delegating ambiguous cells."""
    values = np.asarray(values, dtype=float)
    radii = np.asarray(radii, dtype=float)
    thresholds = np.asarray(thresholds, dtype=float)
    require(values.ndim == 2 and values.shape == radii.shape, "Invalid enclosure shape")
    require(np.all(np.isfinite(values)) and np.all(np.isfinite(radii))
            and np.all(radii >= 0) and np.all(np.isfinite(thresholds))
            and np.all(thresholds > 0), "Enclosure or threshold is invalid")
    lower = np.nextafter(np.abs(values) - radii, -np.inf)
    upper = np.nextafter(np.abs(values) + radii, np.inf)
    decision = lower[None] > thresholds[:, None, None]
    pending = ~decision & (upper[None] > thresholds[:, None, None])
    for level, projection, draw in np.argwhere(pending):
        outcome = fallback(projection, draw, thresholds[level])
        require(isinstance(outcome, (bool, np.bool_)), "Threshold comparison remains unresolved")
        decision[level, projection, draw] = outcome
    return decision, int(pending.sum())


def exact_dot_exceed(probe, whitened_draw, threshold):
    """Compare represented binary64 operands using an exact dyadic dot product."""
    endpoint = sum((Fraction.from_float(float(x)) * Fraction.from_float(float(y))
                    for x, y in zip(probe, whitened_draw, strict=True)), Fraction(0))
    return abs(endpoint) > Fraction.from_float(float(threshold))


def threshold_known_answers(thresholds):
    fixture = []
    for threshold in thresholds:
        adjacent = [np.nextafter(threshold, -np.inf), threshold,
                    np.nextafter(threshold, np.inf)]
        # Nonzero large terms force cancellation; exact endpoint is the middle term.
        endpoints = np.asarray([[2**16, sign * value, -(2**16)]
                                for sign in (1, -1) for value in adjacent]).T
        projected = np.array([endpoints.sum(axis=0)])
        radii = gamma(3) * np.abs(endpoints).sum(axis=0)[None]
        decision, fallbacks = guarded_exceed(
            projected, radii, [threshold],
            lambda i, j, t: exact_dot_exceed(np.ones(3), endpoints[:, j], t))
        require(decision.ravel().tolist() == [False, False, True] * 2 and fallbacks == 6,
                "Strict threshold equality or adjacent-value classification failed")
        try:
            guarded_exceed(projected, radii, [threshold], lambda *args: None)
        except ValueError:
            fail_closed = True
        else:
            fail_closed = False
        require(fail_closed, "Missing exact threshold reference was silently accepted")
        fixture.append({
            "threshold": float(threshold),
            "threshold_hex": float(threshold).hex(),
            "expected_and_observed": decision.ravel().tolist(),
            "direct_unguarded_disagreements": int(np.count_nonzero(
                decision.ravel() != (np.abs(projected.ravel()) > threshold))),
            "exact_fallbacks": fallbacks,
            "missing_fallback_rejected": fail_closed,
        })
    return fixture


def joint_boundary_known_answer(threshold):
    below = np.nextafter(threshold, -np.inf)
    above = np.nextafter(threshold, np.inf)
    endpoints = np.array([[above, above, -threshold, below],
                          [-above, threshold, above, below]])
    terms = np.stack((np.full_like(endpoints, 2**16), endpoints,
                      np.full_like(endpoints, -(2**16))), axis=-1)
    direct = terms.sum(axis=-1)
    radii = gamma(3) * np.abs(terms).sum(axis=-1)
    indicators, fallbacks = guarded_exceed(direct, radii, [threshold],
        lambda i, j, t: exact_dot_exceed(np.ones(3), terms[i, j], t))
    joint = indicators[0, 0] & indicators[0, 1]
    require(joint.tolist() == [True, False, False, False] and fallbacks == 8,
            "Conjunction near threshold failed")
    return {"joint_events": joint.tolist(), "exact_fallbacks": fallbacks}


def synthetic_source_response(spec):
    """Deterministic two-day quadratures, with a single evolving phase per source."""
    dimension = max(spec["window_dimensions"])
    channels = spec["channels"]
    days = spec["days"]
    count = spec["source_count"]
    day_width = dimension // days
    require(days == 2 and dimension % (days * 2 * channels) == 0,
            "Synthetic layout needs two days with real/imaginary channel coordinates")
    bins = day_width // (2 * channels)
    days_axis = np.arange(days)[:, None, None, None]
    bins_axis = np.arange(bins)[None, :, None, None]
    components = np.arange(2 * channels)[None, None, :, None]
    sources = np.arange(count)[None, None, None, :]
    source_frequency = (0.13 + (sources + .25) / (count + .5)) / 9
    displacement = (bins_axis - .57 * bins) / bins
    angle = 2*np.pi * source_frequency * (2 * bins_axis + days_axis * (2*bins + 1))
    angle = angle + (sources % 7) * .21 * components + (components % 2) * np.pi / 2
    amplitude = (.09 / np.sqrt(count)) * (1.4 + .2 * np.cos(sources + components)
                                         + displacement * np.sin(sources / 3 + days_axis))
    cosine = (amplitude * np.cos(angle)).reshape(dimension, count)
    sine = (amplitude * np.sin(angle)).reshape(dimension, count)
    return cosine, sine


def synthetic_stationary_root(dimension, day_width):
    """Sparse square root of colored stationary noise and Gaussian backgrounds."""
    return diags((1.0, .08, -.045, .105), (0, -6, -12, -day_width),
                 shape=(dimension, dimension), format="csr")


def full_stationary_and_phase_draws(root, spec, stationary, cosine, sine):
    """Generate explicitly the full coherent G/P observations before projection."""
    count = spec["source_count"]
    pairs = spec["pairs"]
    innovations = keyed_generator(root, 11).standard_normal((stationary.shape[0], pairs))
    gaussian = keyed_generator(root, 12).standard_normal((2, count, pairs)) / np.sqrt(2.)
    phase = keyed_generator(root, 13).uniform(0, 2*np.pi, size=(count, pairs))
    stationary_vector = stationary @ innovations
    gp_weights = np.stack((gaussian, np.stack((np.cos(phase), np.sin(phase)))))
    raw = np.stack([stationary_vector + cosine @ a + sine @ b for a, b in gp_weights])
    return raw, innovations, gp_weights, phase


def covariance_reference(stationary, cosine, sine):
    stationary_cov = (stationary @ stationary.T).toarray()
    foreground_cov = .5 * (cosine @ cosine.T + sine @ sine.T)
    return stationary_cov, foreground_cov


def full_and_pullback(positions, probes, raw, innovations, gp_weights, full_response):
    """Run full-y triangular white projection and its independent cached pullback."""
    master_stationary, master_cosine, master_sine = full_response
    stationary = master_stationary[positions]
    cosine = master_cosine[positions]
    sine = master_sine[positions]
    stationary_cov, foreground_cov = covariance_reference(stationary, cosine, sine)
    total = stationary_cov + foreground_cov
    lower = cholesky(total, lower=True, check_finite=False, overwrite_a=True)
    white = np.stack([solve_triangular(lower, law[positions], lower=True,
                                     check_finite=False) for law in raw])
    full_projected = probes @ white
    pull = solve_triangular(lower.T, probes.T, check_finite=False).T
    pull_stationary, pull_cosine, pull_sine = pull @ stationary, pull @ cosine, pull @ sine
    direct_stationary = pull_stationary @ innovations
    direct = np.stack([direct_stationary + pull_cosine @ a + pull_sine @ b
                       for a, b in gp_weights])
    covariance_full = probes @ probes.T
    joint_covariance = (pull_stationary @ pull_stationary.T
                        + .5 * (pull_cosine @ pull_cosine.T + pull_sine @ pull_sine.T))
    shared_covariance_direct = pull_stationary @ pull_stationary.T
    shared_covariance_full = pull @ stationary_cov @ pull.T

    # In an independent equivalence audit, certify a radius about the direct result
    # for P @ white using residuals of the two triangular solves. It uses full y.
    # The residuals, norms and bound calculations are treated conservatively in
    # binary64. They do not bound errors in physical coefficients or Cholesky inputs.
    abs_lower, abs_pull = np.abs(lower), np.abs(pull)
    transposed_action = pull @ lower
    check_transpose = abs_pull @ abs_lower
    transposed_residual = (np.abs(probes - transposed_action)
                           + gamma(len(lower) + 2) * (np.abs(probes) + check_transpose))
    direct_total_abs = lambda pair: (
        np.abs(pull_stationary) @ np.abs(innovations)
        + np.abs(pull_cosine) @ np.abs(pair[0])
        + np.abs(pull_sine) @ np.abs(pair[1]))
    projected_operand_error = lambda pair: (
        (abs_pull @ abs(stationary)) @ np.abs(innovations)
        + (abs_pull @ np.abs(cosine)) @ np.abs(pair[0])
        + (abs_pull @ np.abs(sine)) @ np.abs(pair[1]))
    natural_operand_error = lambda pair: (
        abs(stationary) @ np.abs(innovations)
        + np.abs(cosine) @ np.abs(pair[0])
        + np.abs(sine) @ np.abs(pair[1]))
    # Per-scalar forward bound, including both dot-product association orders.
    largest_contraction = max(len(lower), cosine.shape[1], innovations.shape[0])
    radius = []
    for law, pair in enumerate(gp_weights):
        selected_raw = raw[law, positions]
        solve_action = lower @ white[law]
        solve_residual = (np.abs(selected_raw - solve_action)
                          + gamma(len(lower) + 2)
                          * (np.abs(selected_raw) + abs_lower @ np.abs(white[law])))
        raw_roundoff = gamma(largest_contraction + 2) * natural_operand_error(pair)
        cache_roundoff = gamma(len(lower)) * projected_operand_error(pair)
        projection_roundoff = gamma(largest_contraction + 2) * direct_total_abs(pair)
        bound = (cache_roundoff + projection_roundoff
                 + abs_pull @ (solve_residual + raw_roundoff)
                 + transposed_residual @ np.abs(white[law]))
        inflation = 1 + gamma(4*largest_contraction + 16)
        radius.append(np.nextafter(bound * inflation, np.inf))
    return (direct, full_projected, white, np.asarray(radius), covariance_full, joint_covariance,
            shared_covariance_full, shared_covariance_direct, foreground_cov, pull, lower)


def compare_window(spec, positions, full_response, raw, innovations, gp_weights,
                   full_probes, thresholds, root):
    dimension = max(spec["window_dimensions"])
    day_width = dimension // spec["days"]
    dimensions = len(positions)
    projected_day = dimensions // spec["days"]
    probes = full_probes[:, positions].copy()
    probes /= np.linalg.norm(probes, axis=1)[:, None]
    (direct, full, white, radii, cov_full, cov_direct, shared_full, shared_direct,
     foreground_cov, pull, lower) = full_and_pullback(
        positions, probes, raw, innovations, gp_weights, full_response)
    tolerance = spec["absolute_numeric_oracle_tolerance"]
    error = np.abs(full - direct)
    # Compare each observed floating error to the independently bounded exact dot,
    # allowing the oracle matrix product itself its standard dot-product rounding.
    oracle_roundoff = gamma(dimensions) * (np.abs(probes) @ np.abs(white))
    require(np.all(error <= radii + oracle_roundoff) and error.max() <= tolerance,
            "Same-key projection disagreement or forward-error bound exceeded")
    marginal, expected = [], []
    fallbacks, reference_fallbacks = 0, 0
    for law in range(2):
        def fallback(i, j, t):
            return exact_dot_exceed(probes[i], white[law, :, j], t)

        table, used = guarded_exceed(direct[law], radii[law], thresholds, fallback)
        marginal.append(table)
        fallbacks += used
        table, used = guarded_exceed(full[law], oracle_roundoff[law], thresholds, fallback)
        expected.append(table)
        reference_fallbacks += used
    marginal, expected = np.asarray(marginal), np.asarray(expected)
    require(np.array_equal(marginal, expected), "Full and direct marginal indicators disagree")
    joint = marginal[:, 0, 0] & marginal[:, 0, 1]
    oracle_joint = expected[:, 0, 0] & expected[:, 0, 1]
    require(np.array_equal(joint, oracle_joint), "Full and direct pre-registered joint events disagree")
    # Use deterministic cross-day covariance and an intentionally incoherent path as
    # negative controls. Keep the same instrument realization on that broken path.
    stationary, cosine, sine = full_response
    wrong_phase = keyed_generator(root, 14).uniform(0, 2*np.pi, gp_weights.shape[2:])
    wrong = stationary @ innovations
    a, b = gp_weights[1]
    wrong[:day_width] += cosine[:day_width] @ a + sine[:day_width] @ b
    wrong[day_width:] += (cosine[day_width:] @ np.cos(wrong_phase)
                         + sine[day_width:] @ np.sin(wrong_phase))
    wrong_projected = probes @ solve_triangular(lower, wrong[positions], lower=True, check_finite=False)
    norm_cov, norm_shared = np.max(np.abs(cov_full - cov_direct)), np.max(np.abs(shared_full-shared_direct))
    analytic_cross_day = np.max(np.abs(foreground_cov[:projected_day, projected_day:]))
    # Measure the direct loss of off-diagonal cross-day foreground covariance.
    left, right = pull[:, :projected_day], pull[:, projected_day:]
    crossed = left @ foreground_cov[:projected_day, projected_day:] @ right.T
    independent_day_covariance_defect = float(np.max(np.abs(crossed + crossed.T)))
    broken_projected = float(np.max(np.abs(wrong_projected - full[1])))
    empirical = [float(np.max(np.abs(np.cov(a) - np.cov(b))))
                 for a, b in zip(direct, full, strict=True)]
    require(max(norm_cov, norm_shared, *empirical) <= tolerance
            and min(analytic_cross_day, broken_projected, independent_day_covariance_defect) > tolerance,
            "Joint covariance, shared-noise covariance or cross-day negative control failed")
    # Joint G/P analytic covariance has the same stationary cross-block in the two paths.
    gp_covariance_error = float(np.max(np.abs(
        np.cov(direct.reshape(-1, spec["pairs"])) - np.cov(full.reshape(-1, spec["pairs"])))))
    require(gp_covariance_error <= tolerance, "Paired G/P empirical joint covariance changed")
    return {
        "dimension": dimensions,
        "probes_sha256": array_digest(probes),
        "joint_event_projection_indices": [0, 1],
        "coordinate_count": dimensions,
        "max_abs_projection_error": float(error.max()),
        "max_audit_projection_radius": float(radii.max()),
        "max_analytic_marginal_law_covariance_error": float(norm_cov),
        "max_analytic_shared_stationary_covariance_error": float(norm_shared),
        "max_same_key_empirical_covariance_error_by_law": empirical,
        "max_same_key_empirical_paired_GP_covariance_error": gp_covariance_error,
        "marginal_indicator_count": int(marginal.size),
        "joint_indicator_count": int(joint.size),
        "marginal_indicator_disagreements": 0,
        "joint_indicator_disagreements": 0,
        "marginal_events_by_law_threshold": marginal.sum(axis=(2,3)).tolist(),
        "joint_events_by_law": joint.sum(axis=1).tolist(),
        "direct_near_threshold_fallbacks": fallbacks,
        "full_reference_near_threshold_fallbacks": reference_fallbacks,
        "coherent_foreground_cross_day_max": float(analytic_cross_day),
        "independent_days_projected_covariance_defect": independent_day_covariance_defect,
        "wrong_day_phase_max_projection_error": broken_projected,
    }


def frozen_window_coordinates(protocol):
    raw = HISTORICAL_PROTOCOL.read_bytes()
    require(digest(raw) == protocol["inputs_sha256"][HISTORICAL_PROTOCOL.as_posix()],
            "The coordinate registry changed")
    archived = json.loads(raw)
    full_bins = next(row["fft_bins"] for row in archived["windows"] if row["id"] == "f395-0")
    days = protocol["projection"]["days"]
    coordinates_per_bin = 2 * protocol["projection"]["channels"]
    dimension = len(full_bins) * days * coordinates_per_bin
    master = np.arange(dimension).reshape(days, len(full_bins), coordinates_per_bin)
    result = {}
    for row in archived["windows"]:
        key = row["id"]
        positions = master[:, [full_bins.index(frequency) for frequency in row["fft_bins"]], :].ravel()
        require(key in protocol["windows"] and len(positions) == protocol["windows"][key]
                and len(np.unique(positions)) == len(positions), "Frozen window changed")
        result[key] = positions
    require(set(result) == set(protocol["windows"]), "Frozen window missing")
    return result


def historical_indicator_replay(protocol, thresholds):
    """Read only development-A receipts and never generate physical random draws."""
    manifest = ARCHIVE / "SHA256SUMS"
    frozen_manifest = subprocess.check_output([
        "git", "show", f"{protocol['repository_revision']}:{manifest.as_posix()}"
    ])
    require(manifest.read_bytes() == frozen_manifest, "Archived SHA256SUMS changed")
    tracked = {name: fingerprint for fingerprint, name in
               (line.split(maxsplit=1) for line in frozen_manifest.decode().splitlines())}
    declared = [name for name in tracked if name.startswith("development-a/center-")
                and name.endswith(".npz")]
    require(len(declared) == 52, "Historical Development A denominator changed")
    raw_seen = set()
    counts = {window: {"marginal_indicators": 0, "joint_indicators": 0,
                       "marginal_events_by_law_threshold": np.zeros((2, 2), dtype=int),
                       "joint_events_by_law": np.zeros(2, dtype=int)} for window in protocol["windows"]}
    for name in sorted(declared):
        witness = ARCHIVE / name
        receipt_name = Path(name).with_suffix(".json").as_posix()
        receipt_raw = (ARCHIVE / receipt_name).read_bytes()
        receipt = json.loads(receipt_raw)
        require(digest(receipt_raw) == tracked[receipt_name]
                and digest(witness.read_bytes()) == receipt["witness_sha256"] == tracked[name]
                and receipt["custody"]["stream"] == "development_a"
                and not receipt["custody"]["held_out_physical_confirmation_opened"]
                and receipt["witness_file"] == witness.name,
                f"Archive custody failed for {witness.name}")
        with np.load(witness, allow_pickle=False) as archive:
            raw = archive["raw_GP"]
            require(raw.shape == (2, 16, 4740) and np.isfinite(raw).all(),
                    f"Raw observation invalid for {witness.name}")
            raw_fingerprint = array_digest(raw.transpose(0, 2, 1))
            require(raw_fingerprint == receipt["raw_GP_sha256"] and raw_fingerprint not in raw_seen,
                    "Archived G/P observations are duplicated or changed")
            raw_seen.add(raw_fingerprint)
            for window, tally in counts.items():
                z = archive[window + "__fixed_projections"]
                require(z.shape == (2, 16, protocol["projections"]) and np.isfinite(z).all(),
                        "Archived projection shape or values changed")
                events = np.abs(z[:, :, None, :]) > np.asarray(thresholds)[None, None, :, None]
                joint = events[:, :, 0, 0] & events[:, :, 0, 1]
                require(np.array_equal(archive[window + "__tail_events"], events)
                        and np.array_equal(archive[window + "__joint_tail_events"], joint)
                        and np.array_equal(events.sum(axis=1),
                                           receipt["windows"][window]["tail_counts_by_law_prob_projection"])
                        and np.array_equal(joint.sum(axis=1),
                                           receipt["windows"][window]["joint_tail_count_by_law"]),
                        f"Archived indicator mismatch for {witness.name} / {window}")
                tally["marginal_indicators"] += events.size
                tally["joint_indicators"] += joint.size
                tally["marginal_events_by_law_threshold"] += events.sum(axis=(1, 3))
                tally["joint_events_by_law"] += joint.sum(axis=1)
    by_window = {window: {k: value.tolist() if isinstance(value, np.ndarray) else value
                          for k, value in tally.items()} for window, tally in counts.items()}
    return {"scope": "indicator replay from stored projections on 52 archived Development A centers",
            "full_raw_observation_hashes_verified": len(raw_seen),
            "historical_sha256sums": digest(frozen_manifest), "windows": by_window,
            "physical_full_y_direct_projection_equivalence_certified": False,
            "restriction": "The archived original covariance/source factors cannot be reconstructed "
                           "byte-for-byte for every band. Stored projections are the replay input."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    frozen_bytes = PROTOCOL.read_bytes()
    require(digest(frozen_bytes) == PROTOCOL_SHA256, "Frozen protocol SHA-256 mismatch")
    protocol = json.loads(frozen_bytes)
    require(protocol["schema"] == "tdcii-v194-step065a-workline-e-v1"
            and protocol["authorization"] == "synthetic_and_read_only_design"
            and protocol["held"]["new_physical_draws"] == 0,
            "Unrecognized workline E authorization")
    spec = protocol["projection"]
    thresholds = [protocol["thresholds_gaussian_absolute"][str(p)] for p in protocol["probabilities"]]
    root = spec["root"]
    require(root == 991940732 and protocol["comparison"]["joint_projections"] == [0, 1]
            and protocol["comparison"]["joint_threshold_probability"] == 0.99,
            "Fixture randomness or joint event changed")
    dimension = max(spec["window_dimensions"])
    stationary = synthetic_stationary_root(dimension, dimension // spec["days"])
    cosine, sine = synthetic_source_response(spec)
    raw, innovations, gp_weights, phase = full_stationary_and_phase_draws(
        root, spec, stationary, cosine, sine)
    full_probes = keyed_generator(root, 15).standard_normal((spec["output_projections"], dimension))
    windows = {window: compare_window(spec, positions, (stationary, cosine, sine), raw,
                                      innovations, gp_weights, full_probes, thresholds, root)
               for window, positions in frozen_window_coordinates(protocol).items()}
    report = {
        "schema": protocol["schema"],
        "protocol_sha256": digest(frozen_bytes), "script_sha256": digest(Path(__file__).read_bytes()),
        "synthetic_same_key_full_vs_direct_passed": True,
        "synthetic_fixture_roster_sha256": array_digest(np.arange(spec["source_count"]), "<i8"),
        "stationary_innovations_sha256": array_digest(innovations),
        "foreground_G_innovations_sha256": array_digest(gp_weights[0]),
        "coherent_foreground_P_phases_sha256": array_digest(phase),
        "synthetic_raw_GP_sha256": array_digest(raw),
        "synthetic_windows": windows,
        "synthetic_threshold_boundary_controls": threshold_known_answers(thresholds),
        "synthetic_joint_event_boundary_control": joint_boundary_known_answer(thresholds[0]),
        "measurement_scope": "Two-day synthetic matrices at the registered shapes. "
                             "Audit radius bounds the pullback versus represented full-y white coordinates, "
                             "and includes no TDC II physical input or original chart uncertainty. "
                             "Fallback uses exact represented dot operands and refuses unresolved inputs.",
        "historical_indicator_replay": historical_indicator_replay(protocol, thresholds),
        "held": protocol["held"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
