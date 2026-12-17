#!/usr/bin/env python3
"""Read-only LC5.9 pilot audit at commit 2ae542b7.

Run in the checkout root under the score-sde environment with PYTHONPATH=src.
The optional archived probe-0-{G,P}.npz next to this script must match LC1 receipts.
Emits JSON on stdout. No new chains are run. No files are changed by this script.
"""
import argparse
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.special import expit, logit
from scipy.stats import t

BASE = Path("results/research/route-b")
PILOT = BASE / "p66-tdcii-lc59"
G_RETRY = BASE / "p66-tdcii-lc59-g-retry"
TRAIN = BASE / "p66-tdcii-lc57/physical/cohort"
PROBES = Path("runs/research/route-b/tdcii-lc58-confirmation/probes")
PLAN = json.loads((PILOT / "plan.json").read_text())
LOW, HIGH = np.array(PLAN["prior"]["bounds_code"]).T
WIDTH = HIGH - LOW
NAMES = PLAN["prior"]["parameter_order"]
BURN = PLAN["short_chain"]["pilot_discard"]


def check(state, message):
    if not state:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(law):
    directory = (PILOT if law == "P" else G_RETRY) / law
    path = directory / "continuous/checkpoint.npz"
    proposal = directory / "proposal.json"
    handoff = json.loads((G_RETRY / "handoff.json").read_text())
    p_receipt = PILOT / "short-acceptance.json"
    check(digest(p_receipt) == handoff["original_P_receipt_sha256"], "P receipt")
    expected = (json.loads(p_receipt.read_text())["laws"]["P"]["checkpoint_sha256"]["continuous"]
                if law == "P" else handoff["new_G_checkpoint_sha256"])
    key = "original_P_proposal_sha256" if law == "P" else "new_G_proposal_sha256"
    check(digest(proposal) == handoff[key] and digest(path) == expected, "Checkpoint/proposal")
    with np.load(path, allow_pickle=False) as a:
        return dict(a), json.loads(proposal.read_text())


def norm(x):
    return (x - LOW) / WIDTH


def domain(draws, centers):
    x = draws[:, BURN:]
    mask = (x < centers.min(0)) | (x > centers.max(0))
    return dict(fraction_outside_any=mask.any(axis=2).mean(),
                fraction_outside_per_axis=mask.mean(axis=(0, 1)),
                fraction_outside_per_chain_per_axis=mask.mean(axis=1),
                fraction_below_cuts=np.stack([(x[:, :, 9] < cut).mean(axis=1)
                                              for cut in PLAN["short_chain"]["regions"]]),
                median_by_chain=np.median(x, axis=1),
                longest_unchanged_per_chain=[
                    np.diff(np.r_[0, np.flatnonzero(np.any(np.diff(row,axis=0),axis=1))+1,
                                  len(row)]).max() for row in x])


def observation(law):
    cell = f"0-{law}-00000-00001"
    receipt = BASE / "p66-tdcii-lc58-lc1/probes" / cell / "receipt.json"
    check(digest(receipt) == PLAN["laws"][law]["probe_receipt_sha256"], "LC1 receipt")
    path = Path(__file__).resolve().with_name(f"probe-0-{law}.npz")
    if not path.exists():
        path = PROBES / cell / "data.npz"
    check(digest(path) == json.loads(receipt.read_text())["data_sha256"], "Probe hash")
    with np.load(path, allow_pickle=False) as a:
        check(str(a["observation_hash"][0]) == PLAN["laws"][law]["observation_hash"],
              "Observation hash")
        return a["y"]


def gaussian_geometry(online, center):
    """Gaussian covariance Fisher in physical prior-fraction coordinates."""
    C = online(center)
    scale = np.sqrt(np.diag(C))
    L = scale[:, None] * cholesky(C/scale/scale[:, None], lower=True)
    records = []
    for h in (1e-4, 5e-5):
        rows = []
        for shift in np.diag(WIDTH*h):
            dC = (online(center+shift) - online(center-shift))/(2*h)
            left = solve_triangular(L, dC, lower=True)
            rows.append(solve_triangular(L, left.T, lower=True).ravel())
        F = .5 * np.array(rows) @ np.array(rows).T
        records.append(dict(step=h, eigenvalues=np.linalg.eigvalsh(F),
                            condition=np.linalg.cond(F),
                            cosine=F/np.sqrt(F.diagonal()[:, None]*F.diagonal())))
    return records


def fractions(fit):
    mixture = fit["tail_mixture"]
    result = {}
    for axis, cut in [(0, 2.), (7, -.98), (9, -2.95)]:
        u = logit((cut - LOW[axis])/WIDTH[axis])
        masses = [t.cdf(u, c["df"], loc=c["center"][axis], scale=np.sqrt(c["shape"][axis][axis]))
                  for c in mixture["components"]]
        result[f"{NAMES[axis]}<{cut}"] = np.dot(mixture["weights"], masses)
    return result


def replay(M, a, fit, centers, raw_log):
    """Only one-step substitutions on the recorded trajectory, no chain propagation."""
    prop = M["Proposal"](fit, M["read"](M["CONFIG"]))
    local = M["local_update"](fit,10)
    theta = a["draws"][3]
    identity = json.loads(str(a["identity"]))
    previous = np.vstack((identity["starts"][3], theta[:-1]))
    rng = np.random.default_rng(identity["transition_keys"][3])
    logits = logit(norm(previous))
    candidates, labels, uniforms = [], [], []
    for state in logits:
        candidate, loc = M["draw_transition_candidates"](state[None], prop, [rng], *local)
        candidates.append(candidate[0])
        labels.append(loc[0])
        uniforms.append(np.log(rng.random()))
    check(np.array_equal(labels,a["local"][3]), "Branch mismatch")
    check(rng.bit_generator.state == json.loads(str(a["rng"]))[3], "Terminal RNG")
    full = np.vstack((logits,candidates))
    n = len(logits)
    unique, ix = np.unique(full,axis=0,return_inverse=True)
    ix = ix.ravel()
    vals = raw_log(LOW+expit(unique)*WIDTH)
    jac = -(np.logaddexp(0,unique)+np.logaddexp(0,-unique)).sum(axis=1)
    posterior = (vals+jac[:, None])[ix].reshape(2,n,3)
    q = prop.logpdf(unique)[ix].reshape(2,n)
    labels = np.array(labels)
    delta = posterior[1] - posterior[0] + ((q[0]-q[1])*(~labels))[:,None]
    accept = np.asarray(uniforms)[:, None] < delta
    check(np.array_equal(accept[:,1],a["actions"][3]==2), "Main actions")
    last = int(np.flatnonzero(accept[:,1] & ~labels)[-1])+1
    check(0 < last < n, "No terminal region")
    late = theta[last:]
    rows = {}
    for loc, name in [(False,"global"), (True,"local")]:
        subset = (np.arange(n) >= last) & (labels == loc)
        rows[name] = dict(attempts=subset.sum(), accepted=accept[subset].sum(axis=0),
                          sum_conditional_acceptance=np.exp(np.minimum(delta[subset],0)).sum(axis=0),
                          median_log_ratio=np.median(delta[subset], axis=0))
    return dict(action_matches=n, rng_terminal_matches=True, last_accepted_global_step=last,
                trailing_steps=len(late), trailing_medians=np.median(late,axis=0),
                trailing_fraction_outside=((late<centers.min(0))|(late>centers.max(0))).mean(axis=0),
                order=["dense_G", "B_261267571", "B_261267572"], trailing_attempts=rows,
                note="All single-step alternatives share recorded states, candidates and uniforms.")


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--archive-only", action="store_true", help="Only git-tracked chain/domain checks")
    opt = args.parse_args()
    pp, fit = load("P")
    gg, _ = load("G")
    with np.load(TRAIN/"reference.npz") as r, np.load(TRAIN/"train.npz") as training:
        centers = r["theta"][np.unique(training["center"])]
        check(np.array_equal(r["bounds"],np.column_stack([LOW,HIGH])),"Prior")
    out = dict(parameters=NAMES, training_centers=len(centers),
               train_min=centers.min(0), train_max=centers.max(0),
               train_box_uniform_fraction=np.prod(np.ptp(norm(centers),axis=0)),
               P_global_proposal_cdf=fractions(fit),
               P=domain(pp["draws"],centers), G=domain(gg["draws"],centers))
    if opt.archive_only:
        return out
    M = runpy.run_path(str(PILOT/"run-short.py"))["M"]
    P = runpy.run_path("scripts/research/route-b/run-tdcii-p66-lc58-prep.py")
    settings = P["setup"]()
    check(settings["cfg"]["seeds"] == [261267571,261267572], "Seed order")
    online, (op, weights) = P["kernel"](), P["models"](settings)
    out["fisher_at_injection"] = gaussian_geometry(online,settings["centers"][0])
    for law, archive in [("P",pp),("G",gg)]:
        y = observation(law)

        def raw_log(theta):
            z,q,det = zip(*(P["state"](online(t), y, t, settings) for t in theta), strict=True)
            return P["density"](op,weights,np.concatenate(z),np.concatenate(q),np.asarray(det))

        x = archive["draws"][:, BURN:]
        unique, ix = np.unique(x.reshape(-1,10),axis=0,return_inverse=True)
        raw = raw_log(unique)[ix.ravel()].reshape(*x.shape[:2],3)
        corr = raw[:,:,1] - raw[:,:,0]
        seed_diff = raw[:,:,2] - raw[:,:,1]
        jac = np.log(norm(x)*(1-norm(x))).sum(-1)
        target = raw[:,:,1] + jac
        check(np.max(np.abs(target[:,-1]-archive["values"])) < 1e-8, "Final log target")
        out[law].update(conditional_correction_range=[corr.min(),corr.max()],
                        conditional_seed_max_abs_diff=np.abs(seed_diff).max(),
                        unique_retained_states=len(unique))
        if law == "P":
            replayed = replay(M,pp,fit,centers,raw_log)
            out["P_chain4_replay"] = replayed
            prop = M["Proposal"](fit, M["read"](M["CONFIG"]))
            logq = prop.logpdf(logit(norm(x)).reshape(-1,10)).reshape(x.shape[:2])
            check(np.max(np.abs(logq[:,-1]-archive["logq"])) < 1e-8, "Final log proposal")
            for key, ix in [("chains_1_to_3",slice(None,3)),
                            ("late_chain_4",(3,slice(replayed["last_accepted_global_step"]-BURN,None)))]:
                replayed[key] = dict(median_log_weight=np.median((target-logq)[ix]),
                                     median_B_minus_dense=np.median(corr[ix]))
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False,
                     default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item()))
