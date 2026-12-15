"""Stream LC5.8 absolute parameter-score equivalence on the frozen family."""

import numpy as np
from scipy.stats import t


def score_chunk(P, s, op, weights, online, spec, a):
    """Compute scores and keep one row per intended realization."""
    y = np.asarray(a["y"], dtype=np.float64)
    center = int(spec["center"])
    start, stop = int(spec["start"]), int(spec["stop"])
    n = stop - start
    replicate = np.asarray(a["replicate"])
    ids = np.asarray(a["observation_hash"])
    check = P["check"]
    check(y.shape == (n, s["cfg"]["dimension"]) and n > 0, "LC3 observation chunk")
    check(np.array_equal(replicate, np.arange(start, stop)), "LC3 replica manifest")
    check(ids.shape == (n,) and len(set(ids.tolist())) == n, "LC3 observation hash uniqueness")
    theta = np.asarray(s["centers"][center])
    C, C_score = (np.asarray(a[k], dtype=np.float64) for k in ("C", "C_score"))
    d = y.shape[1]
    check(C.shape == (d, d) and C_score.shape == (3, d, d), "LC3 covariance and derivative shapes")
    check(np.isfinite(y).all(), "LC3 finite observations")
    analytic, finite = P["scores"](s, op, weights, y, theta, C, C_score, online)
    check(np.isfinite(analytic).all() and np.isfinite(finite).all(), "LC3 finite score chunk")
    return dict(replicate=replicate, observation_hash=ids, analytic=analytic, finite=finite)


def lc3_witness(P, s, spec, a):
    """Return first row, max whitened-norm row and its norm for driver reduction."""
    z, _, _ = P["state"](a["C"], a["y"], s["centers"][int(spec["center"])], s)
    squares = np.einsum("ni,ni->n", z, z)
    P["check"](np.isfinite(squares).all(), "LC3 finite whitened witness norms")
    i = int(np.argmax(squares))
    return a["y"][0], a["y"][i], float(squares[i])


def collect_groups(P, s, plan, rows, rehearsal):
    """Keep the 48-test denominator distinct from the observed file count."""
    check = P["check"]
    formal = {(int(r["center"]), r["law"]): int(r["projected_count"])
              for r in plan["controls"] if "projected_count" in r}
    check(len(formal) == 8 and set(formal) == {(c, law) for c in range(4) for law in ("G", "P")},
          "Frozen LC3 family cells")
    check(sum(formal.values()) == plan["formal_count_total"], "Frozen LC3 cohort total")
    by_cell = {key: [] for key in formal}
    for spec, row in rows:
        key = (int(spec["center"]), spec["law"])
        check(key in formal, "LC3 chunk outside registered cells")
        start, stop = int(spec["start"]), int(spec["stop"])
        check(0 <= start < stop <= formal[key]
              and np.array_equal(row["replicate"], np.arange(start, stop)), "LC3 score chunk indices")
        n = stop - start
        models = len(s["cfg"]["seeds"]) + 1
        check(row["analytic"].shape == (n, models, 3) and row["finite"].shape == (2, n, models, 3)
              and row["observation_hash"].shape == (n,), "LC3 score chunk dimensions")
        check(np.isfinite(row["analytic"]).all() and np.isfinite(row["finite"]).all(), "LC3 finite score replay")
        by_cell[key].append((start, stop, row))
    groups = {}
    hashes = set()
    for key, parts in by_cell.items():
        parts.sort(key=lambda x: x[0])
        if not parts:
            continue
        previous_end = 0
        for start, stop, _ in parts:
            check(start == previous_end, "Missing or overlapping LC3 score chunk")
            previous_end = stop
        cell = {name: np.concatenate([row[name] for _, _, row in parts], axis=axis)
                for name, axis in (("replicate", 0), ("observation_hash", 0), ("analytic", 0), ("finite", 1))}
        fingerprints = set(cell["observation_hash"].tolist())
        check(len(fingerprints) == previous_end and not fingerprints & hashes, "LC3 distinct observations")
        hashes.update(fingerprints)
        groups[key] = cell
    check(rehearsal or len(groups) == len(formal), "LC3 required center/law missing")
    return groups, formal


def audit_cell_probes(P, s, op, weights, online, center, law, cell, observations):
    """Audit the first and highest-white-norm observations under exact terminal PF."""
    check = P["check"]
    witness = np.asarray(observations[(center, law)], dtype=np.float64)
    d = s["cfg"]["dimension"]
    check(witness.ndim == 2 and witness.shape[1] == d and witness.shape[0] in (1, 2)
          and np.isfinite(witness).all(), "LC3 first and max-norm witness rows")
    lookup = {value: i for i, value in enumerate(cell["observation_hash"])}
    hashes = [P["J"].row_hash(row) for row in witness]
    check(all(v in lookup for v in hashes) and hashes[0] == cell["observation_hash"][0],
          "LC3 matched witness IDs and first replica")
    selected = list(dict.fromkeys(lookup[value] for value in hashes))
    witness = witness[:len(selected)]
    report = []
    errors = np.zeros((len(weights), 3))
    failed_seeds = set()
    for i, (seed, w) in enumerate(zip(s["cfg"]["seeds"], weights, strict=True)):
        for y, j in zip(witness, selected, strict=True):
            row = dict(center=center, law=law, seed=seed, replicate=int(cell["replicate"][j]),
                       observation_hash=str(cell["observation_hash"][j]), role="first" if j == 0 else "max_white_norm")
            try:
                fit_error, refinement, terminal = P["ode_stencil"](
                    s, op, w, y[None, :], s["centers"][center], online,
                )
                check(np.isfinite(fit_error).all() and np.isfinite(refinement).all() and np.isfinite(terminal),
                      "Finite LC3 probability-flow probe")
            except (ValueError, FloatingPointError, RuntimeError, np.linalg.LinAlgError) as exc:
                failed_seeds.add(seed)
                report.append(dict(row, failure=f"{type(exc).__name__}: {exc}"))
                continue
            errors[i] = np.maximum(errors[i], np.maximum(fit_error, refinement))
            report.append(dict(row, tighter_vs_analytic_nat_per_u=fit_error.tolist(),
                               strict_vs_tighter_nat_per_u=refinement.tolist(),
                               normal_terminal_sensitivity_nat=float(terminal)))
    return errors, failed_seeds, report


def evaluate_cell(P, s, plan, key, cell, planned, op, weights, online, observations, rehearsal):
    """Do inference on required absolute B scores. Pairing is diagnostic."""
    center, law = key
    cfg = s["cfg"]
    threshold = plan["thresholds"]
    n = len(cell["replicate"])
    complete = n == planned
    observed_set_ready = n >= 2
    use = cell["finite"][1]
    seeds = cfg["seeds"]
    rows = []
    if observed_set_ready:
        ode, failed, audit = audit_cell_probes(P, s, op, weights, online, center, law, cell, observations)
        step = np.max(np.abs(cell["finite"][1] - cell["finite"][0]), axis=0)
        ad_error = np.max(np.abs(cell["analytic"] - use), axis=0)
    else:
        ode, failed, audit = None, set(seeds), []
    for m, seed in enumerate(seeds, 1):
        for v, direction in enumerate(plan["direction_names"]):
            row = dict(center=center, condition=s["names"][center], law=law, seed=seed,
                       direction=direction, intended_n=planned, received_n=n, valid_n=n)
            if not observed_set_ready or (not rehearsal and not complete):
                rows.append(dict(row, status="numerical_or_incomplete_cohort", passed=False,
                                 numeric_passed=False))
                continue
            delta_step, delta_fd = float(step[m, v]), float(ad_error[m, v])
            endpoint = None if seed in failed else float(ode[m-1, v])
            numeric = endpoint is not None and max(delta_step, delta_fd, endpoint) <= threshold["derivative_numerical_budget_each"]
            terminal = [a["normal_terminal_sensitivity_nat"] for a in audit
                        if a["seed"] == seed and "normal_terminal_sensitivity_nat" in a]
            numeric &= bool(terminal) and max(terminal) < threshold["lc1_refinement_and_terminal_sensitivity_nat"]
            sample = use[:, m, v]
            mean, sd = float(sample.mean()), float(sample.std(ddof=1))
            alpha = plan["alpha_family"] / (2 * plan["formal_family_size"])
            critical = float(t.isf(alpha, n - 1))
            statistical_width = critical * sd / np.sqrt(n)
            power = P["detection_power"](n, sd, alpha, threshold["equivalence_abs_nat_per_u"]) if sd else 1.0
            width = None if endpoint is None else float(statistical_width + delta_step + endpoint)
            interest = float(threshold["equivalence_abs_nat_per_u"])
            interval = None if width is None else (mean-width, mean+width)
            if not numeric:
                status = "numerical_budget_failed"
            elif interval[0] > interest or interval[1] < -interest:
                status = "failed_material_shift"
            elif (interval[0] >= -interest and interval[1] <= interest
                  and width <= threshold["buffered_halfwidth"] and power >= threshold["target_power"]):
                status = "passed_equivalent"
            else:
                status = "insufficient_evidence"
            rows.append(dict(row, mean_nat_per_u=mean, sd_nat_per_u=sd, mcse_nat_per_u=float(sd/np.sqrt(n)),
                             bonferroni_t=critical, statistical_halfwidth=float(statistical_width),
                             interval_with_numeric_buffer=interval, buffered_halfwidth=width,
                             halfstep_vs_fullstep_max=delta_step, analytic_vs_halfstep_max=delta_fd,
                             ode_buffer=endpoint, terminal_probe_max=max(terminal, default=None),
                             two_sided_power_at_0_5_shift=float(power),
                             gaussian_mean_nat_per_u=float(use[:, 0, v].mean()),
                             paired_B_minus_G_mean_nat_per_u=float((sample-use[:, 0, v]).mean()),
                             paired_B_minus_G_sd_nat_per_u=float((sample-use[:, 0, v]).std(ddof=1)),
                             status=status, passed=status == "passed_equivalent", numeric_passed=bool(numeric)))
    return rows, audit


def finish_lc3(out, P, s, plan, rows, observations, rehearsal=False):
    """Finalize LC3 from verified chunk predictions and registered witnesses."""
    groups, formal = collect_groups(P, s, plan, rows, rehearsal)
    observations = observations if isinstance(observations, dict) else select_witnesses(P, s, observations)
    check = P["check"]
    expected = 4 * 2 * 3 * len(s["cfg"]["seeds"])
    check(plan["formal_family_size"] == expected and len(plan["direction_names"]) == 3, "LC3 registered test family")
    op, weights = P["models"](s)
    online = P["kernel"]()
    evidence = {}
    scientific_rows, numerical_audits = [], []
    for key, cell in groups.items():
        center, law = key
        rows, audit = evaluate_cell(P, s, plan, key, cell, formal[key], op, weights, online,
                                    observations, rehearsal)
        scientific_rows.extend(rows)
        numerical_audits.extend(audit)
        tag = f"center-{center}/{law}"
        evidence.update({f"{tag}/{name}": a for name, a in cell.items()})
    archive = out / "lc3-scores.npz"
    np.savez_compressed(archive, **evidence)
    counts = [
        dict(center=key[0], law=key[1], intended_n=count,
             received_n=len(groups[key]["replicate"]) if key in groups else 0,
             valid_n=len(groups[key]["replicate"]) if key in groups else 0)
        for key, count in formal.items()
    ]
    complete = len(scientific_rows) == expected and all(c["valid_n"] == c["intended_n"] for c in counts)
    executed = len(scientific_rows) == expected and all(r["numeric_passed"] for r in scientific_rows)
    passed = complete and executed and all(r["passed"] for r in scientific_rows) and not rehearsal
    return dict(passed=passed, execution_passed=executed, complete_family=complete,
                rehearsal=bool(rehearsal), formal_family_size=expected, sample_counts=counts,
                required_tests=scientific_rows, ode_audits=numerical_audits,
                status_counts={name: sum(r["status"] == name for r in scientific_rows) for name in
                               ("passed_equivalent", "failed_material_shift", "insufficient_evidence",
                                "numerical_budget_failed", "numerical_or_incomplete_cohort")},
                primary_measure="absolute B score at h/2 by center, law, direction and seed",
                diagnostics="A-correlated-dense absolute scores and same-observation differences",
                archive=dict(path=archive.name, sha256=P["digest"](archive)))


def select_witnesses(P, s, input_rows):
    """Select the first and highest white-norm rows from validated input chunks."""
    witnesses = {}
    for spec, a in input_rows:
        key = (int(spec["center"]), spec["law"])
        first_candidate, last_candidate, score = lc3_witness(P, s, spec, a)
        start = int(spec["start"])
        previous_start, first, last, norm = witnesses.get(key, (start, first_candidate, last_candidate, -np.inf))
        if start < previous_start:
            previous_start, first = start, first_candidate
        if score > norm:
            last, norm = last_candidate, score
        witnesses[key] = previous_start, first, last, norm
    P["check"](all(group[0]==0 for group in witnesses.values()), "LC3 first observation")
    return {key: np.stack(group[1:3]) for key, group in witnesses.items()}


def lc3(out, P, s, plan, read_chunks, rehearsal=False):
    """Convenience path for a one-pass development rehearsal."""
    op, weights = P["models"](s)
    online = P["kernel"]()
    data = list(read_chunks())
    rows = [(spec, score_chunk(P, s, op, weights, online, spec, a)) for spec, a in data]
    return finish_lc3(out, P, s, plan, rows, select_witnesses(P, s, data), rehearsal)
