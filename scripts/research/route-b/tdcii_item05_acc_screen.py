"""Frozen low-ACC coverage and accuracy checks on independent development draws."""
import warnings

import numpy as np
from scipy.special import logit

from tdcii_item05_audit import finite, require
from tdcii_item05_retry_diagnostics import diagnostics, longest_run

REGIONS = {"acc_003": (.03, None), "acc_03": (.3, None), "acc_1": (1., None),
           "low_acc_high_ast": (.1, -11.5)}
BRANCHES = ("global", "acc_ast", "sound_wave", "galactic", "peak", "random_walk", "physical_acc")


def region(raw, discard, cut, ast_cut, bounds):
    prior = np.asarray(bounds)
    acc_edge = logit((cut-prior[0, 0])/np.ptp(prior[0]))
    nxt = raw["theta"][:, discard:]
    old = raw["theta"][:, discard-1:-1]
    proposal = raw["proposal_eta"][:, discard:]
    in_next, in_old, in_proposal = nxt[..., 0] < cut, old[..., 0] < cut, proposal[..., 0] < acc_edge
    if ast_cut is not None:
        ast_edge = logit((ast_cut-prior[6, 0])/np.ptp(prior[6]))
        in_next &= nxt[..., 6] >= ast_cut
        in_old &= old[..., 6] >= ast_cut
        in_proposal &= proposal[..., 6] >= ast_edge
    enters, exits = ~in_old & in_next, in_old & ~in_next
    tries_in, tries_out = ~in_old & in_proposal, in_old & ~in_proposal
    accepted = raw["accepted"][:, discard:]
    require(np.all(accepted[enters | exits]), "A rejected update crossed a diagnostic region")
    kinds = raw["branch"][:, discard:]
    return dict(
        cut=float(cut), ast_min=ast_cut, entered=int(enters.sum()), exited=int(exits.sum()),
        chains_with_both_sides=sum(bool(x.any() and not x.all()) for x in in_next),
        entered_per_chain=enters.sum(axis=1).tolist(), exited_per_chain=exits.sum(axis=1).tolist(),
        inside_by_chain=in_next.sum(axis=1).tolist(),
        longest_inside=[longest_run(row, discard) for row in in_next],
        branches={name: dict(enter_attempts=int((tries_in & (kinds == i)).sum()),
                             exit_attempts=int((tries_out & (kinds == i)).sum()),
                             entered=int((enters & (kinds == i)).sum()),
                             exited=int((exits & (kinds == i)).sum()))
                  for i, name in enumerate(BRANCHES)},
    )


def metrics(raw, law, discard, bounds):
    from matplotlib.style import core  # Load style before ArviZ 0.21.
    import arviz as az

    require(az.__version__ == "0.21.0", "Use the original ArviZ diagnostics")
    acc = raw["theta"][:, discard:, 0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        accuracy = dict(
            acc_rank_rhat=finite(az.rhat(acc, method="rank")),
            acc_bulk_ess=finite(az.ess(acc, method="bulk")),
            acc_tail_ess=finite(az.ess(acc, method="tail")),
            acc_05_ess=finite(az.ess(acc, method="quantile", prob=.05)),
            acc_025_ess=finite(az.ess(acc, method="quantile", prob=.025)),
            acc_025_mcse=finite(az.mcse(acc, method="quantile", prob=.025)),
            acc_025=float(np.quantile(acc, .025)),
        )
        halves = {name: dict(q025=float(np.quantile(part, .025)),
                             q025_mcse=finite(az.mcse(part, method="quantile", prob=.025)),
                             q025_ess=finite(az.ess(part, method="quantile", prob=.025)))
                  for name, part in zip(("first", "second"), np.array_split(acc, 2, axis=1), strict=True)}
    baseline = diagnostics({**raw, "branch": np.minimum(raw["branch"], 5)}, law, discard, prior_bounds=bounds)
    return dict(
        retained_per_chain=acc.shape[1], accuracy=accuracy, acc_halves=halves,
        acc_regions={name: region(raw, discard, *cuts, bounds) for name, cuts in REGIONS.items()},
        historical_focus=baseline,
    )


def judge(reports, law, gate):
    """Apply depth and trajectory gates without pooling ESS or MCSE."""
    def enough(result, keys):
        return all(min(result["acc_regions"][key][x] for x in ("entered","exited"))
                   >= gate["per_run_min_crossings_each_way"]
                   and result["acc_regions"][key]["chains_with_both_sides"] >= gate["min_chains_both_sides"]
                   for key in keys)

    def total(name, field):
        return sum(row["acc_regions"][name][field] for row in reports.values())

    per = {}
    for name, row in reports.items():
        a = row["accuracy"]
        ast = row["historical_focus"]
        flags = {
            "interior_round_trips": enough(row, ("acc_03","acc_1")),
            "acc_pooled_rank_rhat": a["acc_rank_rhat"] is not None and a["acc_rank_rhat"] <= gate["acc_max_rhat"],
            "weak_ast": ast["gates"]["ast_bidirectional"],
            "weak_ast_global": ast["gates"]["weak_ast_global_bidirectional"],
        }
        if law == "G":
            flags["acc_lower_tail"] = (a["acc_05_ess"] is not None
                                       and a["acc_05_ess"] >= gate["g_acc_05_ess_min"])
        else:
            flags["acc_q025_precision"] = (a["acc_025_mcse"] is not None
                                           and 0 < a["acc_025_mcse"] <= gate["p_acc_025_mcse_max"])
            flags["acc_q025_effective_draws"] = (a["acc_025_ess"] is not None
                                                 and a["acc_025_ess"] >= gate["p_acc_025_ess_min"])
            flags["p_chain_4_alpha2"] = ast["gates"]["p4_alpha2_bidirectional"]
            flags["p_chain_1_global"] = ast["gates"]["p1_global_no_prolonged_stall"]
        per[name] = flags

    boundary = {
        name: min(total(name,"entered"), total(name,"exited")) >= gate["combined_round_trips"][name]
        and all(dwell["length"] <= gate["max_boundary_dwell"]
                for row in reports.values() for dwell in row["acc_regions"][name]["longest_inside"])
        for name in ("acc_003","low_acc_high_ast")
    }
    boundary["acc_ast_branch_joint_round_trip"] = all(
        sum(row["acc_regions"]["low_acc_high_ast"]["branches"]["acc_ast"][direction] for row in reports.values())
        >= gate["joint_block_min_each_way"] for direction in ("entered","exited"))
    return dict(passed=all(boundary.values()) and all(all(x.values()) for x in per.values()),
                by_replica=per, combined_boundary=boundary)
