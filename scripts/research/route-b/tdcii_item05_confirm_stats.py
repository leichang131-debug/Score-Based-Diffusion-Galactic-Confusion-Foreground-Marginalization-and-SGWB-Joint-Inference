"""Frozen agreement statistics for independent Item 05 confirmation batches."""

import warnings

import numpy as np

from tdcii_item05_audit import require


QUANTILES = (0.025, 0.5, 0.975)
PEAK_CUTS = (-2.95, -2.8, -2.5)
EVENTS = (
    ("low_acc_low_fp", (("N_acc_amp", "lt", 1.0), ("log_fp", "lt", -2.5))),
    ("low_acc_high_ast", (("N_acc_amp", "lt", 3.0), ("log_Omega_ast", "ge", -11.5))),
    ("weak_ast_low_fp", (("log_Omega_ast", "lt", -13.9), ("log_fp", "lt", -2.8))),
    ("high_alpha2_low_fp", (("alpha2", "ge", -5.725), ("log_fp", "lt", -2.5))),
    ("low_ast_slope_low_fp", (("alpha_ast", "lt", -0.90), ("log_fp", "lt", -2.8))),
)


def comparison_plan(parameter_order, prior_bounds, fp_cuts):
    """Record every statistic and its precision bounds before reserved streams are used."""
    names = list(parameter_order)
    bounds = np.asarray(prior_bounds, dtype=float)
    require(len(names) == len(set(names)) == 10 and "log_fp" in names
            and bounds.shape == (10, 2) and np.isfinite(bounds).all()
            and (bounds[:, 1] > bounds[:, 0]).all() and tuple(fp_cuts) == PEAK_CUTS,
            "Invalid Item 05 parameter order, prior or peak-frequency cuts")
    spans = bounds[:, 1] - bounds[:, 0]
    joint_events = []
    for name, event in EVENTS:
        terms = []
        for parameter, op, cut in event:
            require(parameter in names, f"Missing joint-event parameter {parameter}")
            lo, hi = bounds[names.index(parameter)]
            require(lo < cut < hi, f"{name} threshold outside the registered prior")
            terms.append(dict(parameter=parameter, op=op, cut=cut))
        joint_events.append(dict(name=name, terms=terms))
    return dict(
        parameter_order=names, prior_bounds=bounds.tolist(),
        quantiles=list(QUANTILES), fp_cuts=list(PEAK_CUTS), joint_events=joint_events,
        max_combined_mcse_multiple=4.0,
        quantile_absolute_criteria={
            name: dict(max_difference=float(0.10 * span), max_mcse_each=float(0.02 * span))
            for name, span in zip(names, spans, strict=True)
        },
        probability_absolute_criteria=dict(max_difference=0.05, max_mcse_each=0.0125),
        absolute_precision_rule=(
            "Each batch MCSE must be at most 2% of the registered prior width for a physical "
            "quantile or 0.0125 for a probability. Absolute differences must be at most "
            "10% of the prior width or 0.05, respectively."
        ),
        agreement_rule=(
            "Each scalar difference must be at most four times the quadrature sum of "
            "the two independent MCSEs, and must satisfy the absolute criteria. "
            "A constant indicator, a constant parameter, and a nonfinite or zero MCSE are unresolved."
        ),
        estimators=dict(quantile="NumPy linear quantile; ArviZ quantile MCSE",
                        probability="Retained-chain indicator mean; ArviZ mean MCSE"),
    )


def _uncertainty(draws, az, *, prob=None):
    """Return a positive MCSE or flag the diagnostic as unresolved."""
    if np.ptp(draws) == 0:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if prob is None:
            value = float(az.mcse(draws, method="mean"))
        else:
            value = float(az.mcse(draws, method="quantile", prob=prob))
    return value if np.isfinite(value) and value > 0 else None


def _probability(event, az):
    """Keep the event and complement counts alongside the probability."""
    hits_by_chain = event.sum(axis=1).tolist()
    hits = sum(hits_by_chain)
    return dict(
        estimate=hits/event.size, mcse=_uncertainty(event.astype(float), az),
        hits=hits, misses=int(event.size)-hits, hits_by_chain=hits_by_chain,
    )


def _estimates(draws, plan, az):
    names = plan["parameter_order"]
    axes = dict(zip(names, range(len(names)), strict=True))
    estimates = {}
    for parameter, axis in axes.items():
        x = draws[..., axis]
        criteria = plan["quantile_absolute_criteria"][parameter]
        for q in plan["quantiles"]:
            label = f"parameter/{parameter}/quantile/{q}"
            estimates[label] = (
                dict(estimate=float(np.quantile(x, q, method="linear")),
                     mcse=_uncertainty(x, az, prob=q)),
                criteria,
            )
    criteria = plan["probability_absolute_criteria"]
    fp = draws[..., axes["log_fp"]]
    for cut in plan["fp_cuts"]:
        estimates[f"peak_probability/log_fp_lt/{cut}"] = (_probability(fp < cut, az), criteria)
    for spec in plan["joint_events"]:
        event = np.ones(fp.shape, dtype=bool)
        for term in spec["terms"]:
            x = draws[..., axes[term["parameter"]]]
            event &= x < term["cut"] if term["op"] == "lt" else x >= term["cut"]
        estimates[f"joint_probability/{spec['name']}"] = (_probability(event, az), criteria)
    return estimates


def compare(first_retained_theta, second_retained_theta, plan):
    """Compare independent four-chain batches at one fixed observed target."""
    from matplotlib.style import core  # Load styles before ArviZ 0.21.
    import arviz as az

    require(az.__version__ == "0.21.0", "Confirmation requires ArviZ 0.21.0")
    expected = comparison_plan(plan["parameter_order"], plan["prior_bounds"], plan["fp_cuts"])
    require(plan == expected, "Comparison definitions or precision bounds have changed")
    a, b = (np.asarray(x, dtype=float) for x in (first_retained_theta, second_retained_theta))
    for draws in (a, b):
        require(draws.ndim == 3 and draws.shape[0] == 4 and draws.shape[2] == 10
                and draws.shape[1] >= 32 and np.isfinite(draws).all(),
                "Expected a finite retained (four chains, draws, ten parameters) array")
        low, high = np.asarray(plan["prior_bounds"]).T
        require((draws > low).all() and (draws < high).all(),
                "Retained draws fall outside the frozen prior")

    first, second = (_estimates(draws, plan, az) for draws in (a, b))
    report = {}
    factor = plan["max_combined_mcse_multiple"]
    for label, (left, caps) in first.items():
        right, right_caps = second[label]
        require(caps == right_caps, "Inconsistent comparison precision criteria")
        x, y = left["mcse"], right["mcse"]
        combined = float(np.hypot(x, y)) if x is not None and y is not None else None
        delta = abs(left["estimate"]-right["estimate"])
        limit = factor*combined if combined is not None else None
        gates = dict(
            mcse_resolved=combined is not None,
            joint_mcse_agreement=limit is not None and delta <= limit,
            absolute_difference=delta <= caps["max_difference"],
            first_absolute_mcse=x is not None and x <= caps["max_mcse_each"],
            second_absolute_mcse=y is not None and y <= caps["max_mcse_each"],
        )
        report[label] = dict(first=left, second=right, difference=delta, combined_mcse=combined,
                             joint_mcse_difference_limit=limit, absolute_criteria=caps,
                             gates=gates, passed=all(gates.values()))
    failed = [label for label, row in report.items() if not row["passed"]]
    return dict(
        passed=not failed, count=len(report), failed_metrics=failed, metrics=report,
        retained_per_chain=dict(first=a.shape[1], second=b.shape[1]), arviz_version=az.__version__,
    )
