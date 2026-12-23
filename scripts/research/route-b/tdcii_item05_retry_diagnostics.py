"""Diagnostics for the independent Item 05 proposal stress screen."""

import warnings

import numpy as np
from scipy.special import logit

from tdcii_item05_audit import BRANCH_NAMES, finite, require


DEFAULT_SCREEN = {
    "ast_cuts": [-13.9, -13.5],
    "ast_min_crossings_each_way": 4,
    "ast_min_chains_visit": 2,
    "weak_ast_global_min_crossings_each_way": 1,
    "p1_global_max_gap": 256,
    "p1_global_min_accepts_each_half": 1,
    "alpha2_cut": -5.725,
    "p4_alpha2_min_crossings_each_way": 4,
}


def longest_run(mask, discard):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    if not edges.size:
        return {"length": 0, "steps": None}
    intervals = edges.reshape(-1, 2)
    lengths = intervals[:, 1] - intervals[:, 0]
    i = np.argmax(lengths)
    start, stop = intervals[i]
    return {"length": int(lengths[i]), "steps": [int(discard + start + 1), int(discard + stop)]}


def crossing_record(theta, eta_proposed, kinds, move, discard, axis, cut, prior, *, upper=False):
    proposed_cut = logit((cut - prior[0]) / (prior[1] - prior[0]))
    kept = theta[:, discard:, axis]
    old = theta[:, discard - 1:-1, axis]
    proposals = eta_proposed[:, discard:, axis]
    active, previous, proposed = ((kept >= cut, old >= cut, proposals >= proposed_cut) if upper
                                  else (kept < cut, old < cut, proposals < proposed_cut))
    attempted_enter = ~previous & proposed
    attempted_exit = previous & ~proposed
    entered, exited = ~previous & active, previous & ~active
    require(np.all(move[entered | exited]), "Rejected transition changed a diagnostic region")
    branches = {}
    for j, name in enumerate(BRANCH_NAMES):
        selected = kinds == j
        branches[name] = {
            "enter_attempts": (selected & attempted_enter).sum(axis=1).tolist(),
            "exit_attempts": (selected & attempted_exit).sum(axis=1).tolist(),
            "entered": (selected & entered).sum(axis=1).tolist(),
            "exited": (selected & exited).sum(axis=1).tolist(),
        }
    details = [
        {"chain": k + 1, "entered": int(entered[k].sum()), "exited": int(exited[k].sum()),
         "retained_inside": int(chain.sum()), "retained_outside": int((~chain).sum()),
         "longest_inside": longest_run(chain, discard),
         "longest_outside": longest_run(~chain, discard)}
        for k, chain in enumerate(active)
    ]
    return {"threshold": cut, "direction": "upper" if upper else "lower",
            "entered": int(entered.sum()), "exited": int(exited.sum()),
            "chains_both_sides": sum(row["retained_inside"] > 0 and row["retained_outside"] > 0
                                     for row in details),
            "by_branch": branches, "per_chain": details}


def global_record(kinds, move, discard):
    attempted = kinds == 0
    accepted = attempted & move
    result = []
    mid = kinds.shape[1] // 2
    for k in range(kinds.shape[0]):
        gap = longest_run(~accepted[k], discard)
        if gap["steps"] is None:
            gap["attempted_global"] = 0
            gap["accepted_local"] = 0
        else:
            start, stop = gap["steps"]
            window = slice(start - discard - 1, stop - discard)
            gap["attempted_global"] = int(attempted[k, window].sum())
            gap["accepted_local"] = int((~attempted[k, window] & move[k, window]).sum())
        row = {"chain": k + 1, "longest_no_global_accept": gap}
        for label, part in {"first": slice(0, mid), "second": slice(mid, None)}.items():
            attempts, accepts = int(attempted[k, part].sum()), int(accepted[k, part].sum())
            row[label] = {"attempts": attempts, "accepted": accepts,
                          "rate": accepts / attempts if attempts else None}
        result.append(row)
    return result


def p4_tails(theta, discard, alpha2_cut):
    from matplotlib.style import core  # Load Matplotlib style before ArviZ.
    import arviz as az

    retained = theta[3, discard:]
    mid = len(retained) // 2
    parts = {"full": retained, "first": retained[:mid], "second": retained[mid:]}
    result = {}
    for label, part in parts.items():
        row = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for name, axis, q in (("N_acc_amp", 0, .05), ("alpha2", 5, .95),
                                  ("log_Omega_ast", 6, .05), ("alpha_ast", 7, .95)):
                x = part[:, axis]
                varied = np.ptp(x) > 0
                row[name] = {"tail_ess": finite(az.ess(x, method="tail")) if varied else None,
                             "tracked_quantile": q,
                             "quantile_ess": finite(az.ess(x, method="quantile", prob=q)) if varied else None}
            upper = part[:, 5] >= alpha2_cut
            row["alpha2"]["upper_indicator_ess"] = (
                finite(az.ess(upper.astype(float), method="mean")) if upper.any() and not upper.all() else None)
        result[label] = row
    return result


def diagnostics(raw, law, discard, criteria=DEFAULT_SCREEN, *, prior_bounds=None):
    """Check development criteria and report the same metrics on qualification chains."""
    require(law in ("G", "P"), "Invalid observation law")
    theta, proposal = raw["theta"], raw["proposal_eta"]
    kinds, move = raw["branch"], raw["accepted"]
    require(theta.ndim == 3 and theta.shape[:1] == (4,) and theta.shape[2] == 10
            and proposal.shape == theta.shape and kinds.shape == move.shape == theta.shape[:2]
            and move.dtype == bool and np.isin(kinds, np.arange(len(BRANCH_NAMES))).all()
            and np.isfinite(theta).all() and np.isfinite(proposal).all()
            and 0 < discard < theta.shape[1] - 15, "Malformed four-chain stress trajectory")
    ast_prior = (-14., -9.) if prior_bounds is None else prior_bounds[6]
    gal_prior = (-6.2, -5.7) if prior_bounds is None else prior_bounds[5]
    cuts = criteria["ast_cuts"]
    alpha2_cut = criteria["alpha2_cut"]
    require(len(cuts) == 2 and ast_prior[0] < cuts[0] < cuts[1] < ast_prior[1]
            and gal_prior[0] < alpha2_cut < gal_prior[1], "Stress cuts exceed the frozen prior")
    kind, kept_move = kinds[:, discard:], move[:, discard:]
    ast = {str(cut): crossing_record(theta, proposal, kind, kept_move, discard, 6, cut, ast_prior)
           for cut in cuts}
    globally = global_record(kind, kept_move, discard)
    alpha2 = crossing_record(theta, proposal, kind, kept_move, discard, 5, alpha2_cut, gal_prior, upper=True)
    weak_global = ast[str(cuts[0])]["by_branch"]["global_joint"]
    gates = {
        "ast_bidirectional": all(min(row["entered"], row["exited"]) >= criteria["ast_min_crossings_each_way"]
                                 and row["chains_both_sides"] >= criteria["ast_min_chains_visit"]
                                 for row in ast.values()),
        "weak_ast_global_bidirectional": min(sum(weak_global["entered"]), sum(weak_global["exited"]))
        >= criteria["weak_ast_global_min_crossings_each_way"],
    }
    if law == "P":
        chain1 = globally[0]
        chain4 = alpha2["per_chain"][3]
        gates["p1_global_no_prolonged_stall"] = (
            chain1["longest_no_global_accept"]["length"] <= criteria["p1_global_max_gap"]
            and all(chain1[side]["accepted"] >= criteria["p1_global_min_accepts_each_half"]
                    for side in ("first", "second")))
        gates["p4_alpha2_bidirectional"] = min(chain4["entered"], chain4["exited"]) >= criteria[
            "p4_alpha2_min_crossings_each_way"]
        alpha2["p4_tail_ess_descriptive"] = p4_tails(theta, discard, alpha2_cut)
    return {"criteria": criteria, "law": law, "retained_per_chain": theta.shape[1] - discard,
            "ast": ast, "global": globally, "alpha2": alpha2, "gates": gates, "passed": all(gates.values())}
