"""Independent statistical and transition replay for v1.9.1 item 05."""

import argparse
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.special import expit, logsumexp
from scipy.stats import multivariate_t


BRANCH_NAMES = ("global_joint", "conditional_acc_ast", "conditional_sound_wave",
                "conditional_galactic", "peak_frequency_regions", "local_random_walk")
KINDS = ("continuous", "prefix", "resumed")
LAWS = ("G", "P")
TRAJECTORY = ("theta", "eta", "target", "proposal_eta", "proposal_target",
              "log_hastings", "log_uniform", "branch", "accepted")


def require(condition, message):
    if not np.all(condition):
        raise ValueError(message)


def finite(value):
    return float(value) if np.isfinite(value) else None


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


def lengths_of_runs(equal):
    cuts = np.r_[0, np.flatnonzero(~equal)+1, len(equal)+1]
    return np.diff(cuts)


def regions(peak, branch, cuts):
    """Rebuild threshold indicators and per-branch crossing accounts."""
    import arviz as az
    rows = {}
    for cut in cuts:
        low = peak < cut
        used = np.diff(low, axis=1)
        up = low[:, :-1] & ~low[:, 1:]
        down = ~low[:, :-1] & low[:, 1:]
        detail = []
        for chain, values in enumerate(low):
            loc = np.r_[0, np.flatnonzero(used[chain])+1]
            extent = np.diff(np.r_[loc, len(values)])
            detail.append(dict(
                below=int(values.sum()), above_or_equal=int((~values).sum()),
                up=int(up[chain].sum()), down=int(down[chain].sum()),
                round_trips=int(min(up[chain].sum(), down[chain].sum())),
                longest_below=int(max(extent[values[loc]], default=0)),
                longest_above_or_equal=int(max(extent[~values[loc]], default=0)),
            ))
        ess = mcse = None
        if low.any() and (~low).any():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                ess = finite(az.ess(low.astype(float), method="mean"))
                mcse = finite(az.mcse(low.astype(float), method="mean"))
        rows[str(float(cut))] = dict(
            threshold=float(cut), mass_below=float(low.mean()), indicator_ess=ess, indicator_mcse=mcse,
            crossing_counts=used.sum(axis=1).tolist(), per_chain=detail,
            crossings_by_branch={
                BRANCH_NAMES[b]: (used & (branch[:, 1:] == b)).sum(axis=1).tolist()
                for b in range(len(BRANCH_NAMES))
            },
        )
    return rows


def mixing(theta, branch, accepted, short, formal=None):
    """Recompute the original pilot gates and descriptive formal metrics."""
    import arviz as az
    from sgwb_diffusion.inference.p6_diagnostics import diagnose

    n_chain, steps, dim = theta.shape
    discard = short["discard"]
    require(n_chain == 4 and dim == 10 and branch.shape == accepted.shape == (n_chain, steps)
            and accepted.dtype == bool and discard < steps-10 and np.isfinite(theta).all(),
            "Incomplete retained pilot")
    chain, kind, move = theta[:, discard:], branch[:, discard:], accepted[:, discard:]
    cuts = tuple(map(float, short["cuts"]))
    by_cut = regions(chain[:, :, 9], kind, cuts)
    masks = {"local": kind != 0, "global": kind == 0}
    masks.update({name: kind == i for i,name in enumerate(BRANCH_NAMES)})
    rates = {}
    for label, use in masks.items():
        accept = (use & move).sum(axis=1)
        attempts = use.sum(axis=1)
        rates[label] = dict(
            attempted=int(attempts.sum()), accepted=int(accept.sum()),
            rate=float(accept.sum() / attempts.sum()) if attempts.sum() else None,
            attempted_by_chain=attempts.tolist(), accepted_by_chain=accept.tolist(),
            rate_by_chain=[float(i/j) if j else None for i,j in zip(accept, attempts, strict=True)],
        )
    mid = chain.shape[1] // 2
    halves = []
    equal = np.all(chain[:, 1:] == chain[:, :-1], axis=-1)
    for c in range(n_chain):
        detail = {"chain": c+1, "longest_identical_state_segment": int(lengths_of_runs(equal[c]).max())}
        for label, sl in (("first", slice(0, mid)), ("second", slice(mid, None))):
            used = kind[c, sl] == 0
            attempted = int(used.sum())
            num = int(np.sum(used & move[c, sl]))
            detail[label] = dict(steps=[discard+1+(0 if label=="first" else mid),
                                        discard+(mid if label=="first" else chain.shape[1])],
                                 global_attempts=attempted, global_accepted=num,
                                 global_rate=num/attempted if attempted else None)
        halves.append(detail)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        stats = diagnose(theta, discard)
        tails = {str(p): finite(az.ess(chain[:, :, 9], method="quantile", prob=p)) for p in (.05, .95)}
        per_chain_tail = [
            [finite(az.ess(chain[c, :, j], method="tail")) for j in range(dim)]
            for c in range(n_chain)
        ]
        per_chain_quantiles = [
            {str(p): finite(az.ess(chain[c, :, 9], method="quantile", prob=p)) for p in (.05, .95)}
            for c in range(n_chain)
        ]
        half_tail = [
            {
                label: [finite(az.ess(chain[c, sl, j], method="tail")) for j in range(dim)]
                for label,sl in (("first",slice(0,mid)),("second",slice(mid,None))
                )
            }
            for c in range(n_chain)
        ]
    counts = short["min_crossings"]
    limits = list(np.broadcast_to(counts, (len(cuts),)))
    gates = {
        "pooled_acceptance": (rates["local"]["rate"] is not None and
                              rates["local"]["rate"] >= short["local_acceptance_min"] and
                              rates["global"]["rate"] is not None and
                              rates["global"]["rate"] >= short["global_acceptance_min"]),
        "crossings": all(min(r["crossing_counts"]) >= m for r,m in zip(by_cut.values(),limits,strict=True)),
        "occupied_both_sides": all(q["below"] > 0 and q["above_or_equal"] > 0
                                   for r in by_cut.values() for q in r["per_chain"]),
        "finite_region_ess_mcse": all(r["indicator_ess"] is not None and r["indicator_mcse"] is not None
                                     for r in by_cut.values()),
        "global_accept_both_halves": all(q[h]["global_accepted"] > 0
                                        for q in halves for h in ("first", "second")),
    }
    thresholds = None
    if formal is not None:
        thresholds = dict(
            rank_rhat=all(v is not None and v <= formal["rhat_rank_max"] for v in stats["rhat_rank"]),
            bulk_ess=all(v is not None and v >= formal["ess_bulk_min"] for v in stats["ess_bulk"]),
            tail_ess=all(v is not None and v >= formal["ess_tail_min"] for v in stats["ess_tail"]),
            crossings=all(min(r["crossing_counts"]) >= formal["region_crossings_per_chain"]
                          for r in by_cut.values()),
            region_ess=all(r["indicator_ess"] is not None and r["indicator_ess"] >= formal["region_ess_min"]
                           for r in by_cut.values()),
            region_mcse=all(r["indicator_mcse"] is not None and r["indicator_mcse"] <= formal["region_mcse_max"]
                            for r in by_cut.values()),
        )
    return dict(passed=all(gates.values()), retained_per_chain=chain.shape[1], gates=gates,
                branches=rates, peak_frequency=by_cut, half_chains=halves, diagnostics=stats,
                peak_frequency_quantile_ess=tails, per_chain_tail_ess_descriptive=per_chain_tail,
                per_chain_half_tail_ess_descriptive=half_tail,
                per_chain_peak_frequency_quantile_ess_descriptive=per_chain_quantiles,
                formal_gates_descriptive=thresholds)


class IndependentMixture:
    """Use SciPy marginal and joint Student t distributions for Hastings replay."""

    def __init__(self, item, rules, bounds):
        self.weights = np.asarray(item["weights"],dtype=float)
        self.parts = item["components"]
        self.lower,self.upper = np.asarray(bounds,dtype=float).T
        self.edges = np.asarray(rules["fp_region_edges"],dtype=float)
        self.mass = np.asarray(rules["fp_region_mass"],dtype=float)
        self.use = np.asarray(rules["branch_probabilities"],dtype=float)
        self.axes = tuple(np.asarray(a,dtype=int) for a in rules["conditional_axes"])
        self.walk = np.asarray(rules["random_walk_scale"],dtype=float)
        require(len(self.parts)==len(self.weights) and self.weights.shape==(len(self.parts),)
                and (self.weights>0.).all() and np.isclose(self.weights.sum(),1,rtol=0,atol=1e-14),
                "Invalid mixture weights")
        require(self.edges.shape==(5,) and self.edges[0]==self.lower[9]
                and self.edges[-1]==self.upper[9] and (np.diff(self.edges)>0).all()
                and self.mass.shape==(4,) and (self.mass>0).all()
                and abs(self.mass.sum()-1)<=1e-14, "Invalid physical peak frequency proposal")
        require(self.use.shape==(6,) and (self.use>0).all() and abs(self.use.sum()-1)<=1e-14
                and np.isfinite(self.walk).all() and (self.walk>0).all(), "Invalid branch probabilities or steps")
        self.centers = np.asarray([x["center"] for x in self.parts])
        self.shapes = np.asarray([x["shape"] for x in self.parts])
        self.df = np.asarray([x["df"] for x in self.parts])
        require(self.centers.shape==(len(self.parts),10) and self.shapes.shape==(len(self.parts),10,10)
                and np.isfinite(self.centers).all() and np.isfinite(self.shapes).all()
                and (self.df > 0).all(), "Malformed ten-dimensional Student t proposal")
        self.roots = np.linalg.cholesky(self.shapes)
        self.joint = [multivariate_t(m,s,d) for m,s,d in zip(self.centers,self.shapes,self.df,strict=True)]
        self.conditioning = []
        for chosen in self.axes:
            fixed = np.setdiff1d(np.arange(10),chosen)
            storage = []
            for center,shape,df in zip(self.centers,self.shapes,self.df,strict=True):
                restrict = shape[np.ix_(fixed,fixed)]
                cross = shape[np.ix_(chosen,fixed)]
                selected = shape[np.ix_(chosen,chosen)]
                regression = np.linalg.solve(restrict,cross.T).T
                complement = selected - regression @ cross.T
                root = np.linalg.cholesky((complement+complement.T)/2)
                storage.append((multivariate_t(center[fixed],restrict,df),restrict,regression,root))
            self.conditioning.append((chosen,fixed,storage))

    def transform(self, eta):
        return self.lower + (self.upper-self.lower)*expit(eta)

    def log_joint(self, eta):
        return logsumexp(np.stack([np.log(w)+law.logpdf(eta)
                                   for w,law in zip(self.weights,self.joint,strict=True)]),axis=0)

    def log_frequency(self, values):
        x = self.lower[9]+(self.upper[9]-self.lower[9])*expit(values)
        j = np.clip(np.searchsorted(self.edges,x,side="right")-1,0,len(self.mass)-1)
        return (np.log(self.mass[j]/np.diff(self.edges)[j]) + np.log(self.upper[9]-self.lower[9])
                - np.logaddexp(0.,values) - np.logaddexp(0.,-values))

    def conditional(self, eta, branch):
        selected,fixed,kernels = self.conditioning[branch-1]
        weights = np.asarray([np.log(w)+params[0].logpdf(eta[fixed])
                              for w,params in zip(self.weights,kernels,strict=True)])
        return selected,fixed,kernels,np.exp(weights-logsumexp(weights))

    def draw(self, eta, rng):
        branch = int(rng.choice(len(self.use),p=self.use))
        if branch==0:
            j = int(rng.choice(len(self.weights),p=self.weights))
            u = rng.standard_normal(len(eta))
            scale = np.sqrt(self.df[j]/rng.chisquare(self.df[j]))
            return branch,self.centers[j] + (self.roots[j]@u)*scale
        nxt = eta.copy()
        if branch in (1,2,3):
            selected,fixed,kernels,probabilities = self.conditional(eta,branch)
            j = int(rng.choice(len(probabilities),p=probabilities))
            _,R,regression,factor = kernels[j]
            delta = eta[fixed]-self.centers[j,fixed]
            squared = delta @ np.linalg.solve(R,delta)
            median = self.centers[j,selected] + regression@delta
            u = rng.standard_normal(len(selected))
            radius = rng.chisquare(self.df[j]+len(fixed))
            nxt[selected] = median + (factor@u)*np.sqrt((self.df[j]+squared)/radius)
        elif branch==4:
            j = int(rng.choice(len(self.mass),p=self.mass))
            value = rng.uniform(self.edges[j],self.edges[j+1])
            x = (value-self.lower[9])/(self.upper[9]-self.lower[9])
            nxt[9] = np.log(x)-np.log1p(-x)
        else:
            nxt += self.walk*rng.standard_normal(len(eta))
        return branch,nxt

    def ratios(self, old, new, branch):
        ratio = np.zeros(branch.shape)
        joint_moves = branch < 4
        ratio[joint_moves] = self.log_joint(old[joint_moves])-self.log_joint(new[joint_moves])
        for i,(chosen,fixed,_) in enumerate(self.conditioning,start=1):
            np.testing.assert_array_equal(old[branch==i][:,fixed],new[branch==i][:,fixed],
                                          err_msg=f"Conditional branch {i} modified held coordinates")
        fp = branch == 4
        np.testing.assert_array_equal(old[fp][:,:9],new[fp][:,:9],
                                      err_msg="Peak-frequency branch modified held coordinates")
        ratio[fp] = self.log_frequency(old[fp,9])-self.log_frequency(new[fp,9])
        return ratio


def numeric_gap(found, expected, label, tolerance):
    found = np.asarray(found)
    expected = np.asarray(expected)
    require(found.shape == expected.shape, f"Wrong shape of {label}")
    np.testing.assert_array_equal(np.isfinite(found),np.isfinite(expected),err_msg=label)
    use = np.isfinite(expected)
    np.testing.assert_array_equal(found[~use],expected[~use],err_msg=label)
    delta = np.max(abs(found[use]-expected[use])) if use.any() else 0.
    require(delta<=tolerance,f"{label} numerical mismatch {delta}")
    return float(delta)


def check_shapes(a, n, name):
    keys = set(TRAJECTORY)|{"starts","start_target","rng_json","next_step","likelihood_calls","wall_seconds"}
    require(keys <= a.keys(),f"{name} checkpoint missing required fields")
    for field in TRAJECTORY:
        shape = (4,n,10) if field in ("theta","eta","proposal_eta") else (4,n)
        require(a[field].shape==shape,f"Incomplete {name}/{field}")
    require(a["starts"].shape==(4,10) and a["start_target"].shape==(4,) and a["accepted"].dtype==bool
            and a["branch"].dtype.kind in "iu" and np.isin(a["branch"],np.arange(len(BRANCH_NAMES))).all()
            and int(a["next_step"])==n and float(a["wall_seconds"])>=0.
            and np.isfinite(a["wall_seconds"]),f"Invalid shape or state encoding for {name}")
    for field in ("theta","eta","proposal_eta","target","log_hastings","starts","start_target"):
        require(np.isfinite(a[field]).all(),f"Nonfinite {name}/{field}")
    require((a["log_uniform"]<0).all() and not np.isnan(a["log_uniform"]).any(),
            f"Positive or NaN log uniform in {name}")


def exact_checkpoints(archives, split):
    longer, shorter, resumed = (archives[x] for x in KINDS)
    require(longer.keys()==shorter.keys()==resumed.keys(),"Checkpoint fields changed across recovery")
    agree = sorted(longer.keys()-{"wall_seconds"})
    for field in agree:
        np.testing.assert_array_equal(longer[field],resumed[field],err_msg=f"Failed exact recovery of {field}")
    prefix_fields = []
    for field in agree:
        if longer[field].ndim>=2 and longer[field].shape[:2]==longer["branch"].shape:
            np.testing.assert_array_equal(longer[field][:,:split],shorter[field],err_msg=f"Prefix {field}")
            prefix_fields.append(field)
        elif field not in ("rng_json","next_step","likelihood_calls","terminal_eta","terminal_target"):
            if longer[field].shape==shorter[field].shape:
                np.testing.assert_array_equal(longer[field],shorter[field],err_msg=f"Prefix identity {field}")
    return agree,prefix_fields


def replay_path(raw, prefix, reference, seeds, split, score_eta, law):
    """Independently replay every proposal, uniform, acceptance, state, and RNG."""
    starts,eta,branch = (raw[x] for x in ("starts","eta","branch"))
    starts_val = raw["start_target"]
    state = np.concatenate((starts[:,None],eta[:,:-1]),axis=1)
    curr = np.column_stack((starts_val,raw["target"][:,:-1]))
    prop_eta, prop_val, uni, ratio, yes = (
        raw[k] for k in ("proposal_eta","proposal_target","log_uniform","log_hastings","accepted"))
    x = reference.transform(eta)
    px = reference.transform(prop_eta)
    bound = np.all((px > reference.lower) & (px < reference.upper),axis=-1)
    np.testing.assert_array_equal(np.isfinite(prop_val),bound)
    require((prop_val[~bound] == -np.inf).all(),"Out-of-prior target must be -infinity")
    require(np.all((x>reference.lower) & (x<reference.upper)),"Retained state left frozen prior")
    coord_gap = numeric_gap(x,raw["theta"],"physical-to-logit chart",5e-14)
    startup = reference.transform(starts)
    require((startup[:2,9]<-2.95).all() and (startup[2:,9]>-2.5).all(),
            "Starts do not straddle the registered two tails")
    reconstructed_ratio=reference.ratios(state,prop_eta,branch)
    ratio_gap=numeric_gap(reconstructed_ratio,ratio,"independent Hastings ratios",1e-8)
    np.testing.assert_array_equal(yes,uni<np.minimum(0.,prop_val-curr+reconstructed_ratio),
                                  err_msg="MH decisions do not match independent ratios and RNG uniforms")
    np.testing.assert_array_equal(eta,np.where(yes[...,None],prop_eta,state),
                                  err_msg="Rejected proposals changed eta or accepted move was not retained")
    np.testing.assert_array_equal(raw["target"],np.where(yes,prop_val,curr),
                                  err_msg="Retained target does not match MH walk")
    for a,limit in ((raw,yes.shape[1]),(prefix,split)):
        require(int(a["likelihood_calls"])==4+np.count_nonzero(bound[:,:limit]),"Incorrect likelihood call count")
    gap = 0.
    saved_prefix = json.loads(str(prefix["rng_json"]))
    saved_final = json.loads(str(raw["rng_json"]))
    require(len(saved_prefix)==len(saved_final)==4 and len(set(seeds))==4,"Incomplete independent RNG streams")
    for i,seed in enumerate(seeds):
        rng = np.random.Generator(np.random.PCG64(seed))
        for j,previous in enumerate(state[i]):
            kind, candidate = reference.draw(previous,rng)
            require(kind==int(branch[i,j]),f"RNG branch mismatch at chain {i}, step {j}")
            error=float(np.max(abs(candidate-prop_eta[i,j])))
            require(error <= 1e-8,f"RNG proposal coordinate mismatch at chain {i}, step {j}: {error}")
            gap=max(gap,error)
            drawn = np.log(rng.random())
            require(drawn==uni[i,j] or abs(drawn-uni[i,j])<=5e-15,f"RNG uniform mismatch at chain {i}, step {j}")
            if j+1==split:
                require(rng.bit_generator.state == saved_prefix[i],f"RNG prefix mismatch for chain {i}")
        require(rng.bit_generator.state == saved_final[i],f"RNG terminal mismatch for chain {i}")
    score = None
    if score_eta is not None:
        sentinel = {(c,k) for c in range(4) for k in (0,split-1,eta.shape[1]-1)}
        for c in range(4):
            for b in range(len(BRANCH_NAMES)):
                rows = np.flatnonzero((branch[c]==b)&bound[c])
                if rows.size:
                    sentinel.add((c,int(rows[0])))
        picks=tuple(np.array(sorted(sentinel)).T)
        s_gap=numeric_gap(score_eta(law,starts),starts_val,"independent start likelihood plus Jacobian",1e-8)
        a_gap=numeric_gap(score_eta(law,eta[picks]),raw["target"][picks],"independent retained likelihood plus Jacobian",1e-8)
        candidates=sorted(p for p in sentinel if bound[p])
        p_gap=0.
        if candidates:
            picks=tuple(np.array(candidates).T)
            p_gap=numeric_gap(score_eta(law,prop_eta[picks]),prop_val[picks],"independent proposal likelihood plus Jacobian",1e-8)
        score=dict(witness_target_max_error=max(s_gap,a_gap,p_gap),accepted_or_retained_witnesses=len(sentinel),
                   proposed_witnesses=len(candidates),start_targets=4)
    return dict(hastings_max_error_nat=ratio_gap, transform_max_error=coord_gap,
                rng_proposed_coordinates_max_error=gap, exact_rng_prefix_and_final=True,
                rng_transitions_replayed=int(branch.size), valid_proposals=int(bound.sum()),
                invalid_proposals=int((~bound).sum()), score_replay=score)


def independent_score(cfg):
    """Build a frozen same-coordinate likelihood oracle plus the logit prior."""
    from tdcii_item04_grid import independent_density

    data = load_arrays(cfg["observation_path"])
    center = cfg["observation_center"]
    obs = {law: data["obs"][center, :1, i, :] for i,law in enumerate(LAWS)}
    bounds = np.asarray(cfg["prior_bounds"])
    span = np.ptp(bounds,axis=1)
    oracle = independent_density()
    seeds = [int(seed) for seed in data["seeds"]]
    model = 1+seeds.index(cfg["seed"])

    def score(law, eta):
        out = np.full(len(eta),-np.inf)
        for i,z in enumerate(eta):
            point = bounds[:,0]+span*expit(z)
            if np.isfinite(z).all() and np.all((point>bounds[:,0]) & (point<bounds[:,1])):
                log_prior = -(np.logaddexp(0.,-z)+np.logaddexp(0.,z)).sum()
                out[i] = oracle.at(point,obs[law])[0,model]+log_prior
        return out

    return score


def verify(out, cfg, *, score_eta=None):
    """Verify pilot outputs against the frozen settings, including scientific gates."""
    from matplotlib.style import core  # ensure Matplotlib style is loaded before older ArviZ
    import arviz as az

    out = Path(out)
    short = cfg["short"]
    bounds = np.asarray(cfg["prior_bounds"])
    require(bounds.shape==(10,2) and (np.diff(bounds,axis=1)>0.).all()
            and short["steps"]==1024 and short["discard"]==128 and short["split"]==137
            and short["cuts"]==[-2.95,-2.8,-2.5]
            and np.array_equal(np.broadcast_to(short["min_crossings"],(3,)),[2,2,2])
            and short["local_acceptance_min"]==.08 and short["global_acceptance_min"]==.05,
            "Inherited pilot thresholds changed")
    root_streams = [seed for law in LAWS for seed in cfg["pilot_seeds"][law]]
    require(len(root_streams)==len(set(root_streams))==8,"Overlapping pilot transition seeds")
    reports = {}
    for law in LAWS:
        source = out/law
        spec = source/"proposal.json"
        body = json.loads(spec.read_text())
        ref = IndependentMixture(body["tail_mixture"],cfg["proposal"],bounds)
        paths = {kind: source/f"{kind}.npz" for kind in KINDS}
        a = {kind: load_arrays(path) for kind,path in paths.items()}
        for kind in KINDS:
            count = short["split"] if kind=="prefix" else short["steps"]
            check_shapes(a[kind],count,kind)
        primary = a["continuous"]
        expected_starts = body.get("starts",body.get("start_logits"))
        require(expected_starts is not None,"Proposal has no frozen initial states")
        np.testing.assert_array_equal(primary["starts"],expected_starts)
        non_wall_fields, prefix_fields = exact_checkpoints(a,short["split"])
        replay = replay_path(primary,a["prefix"],ref,cfg["pilot_seeds"][law],short["split"],score_eta,law)
        diagnostics = mixing(primary["theta"],primary["branch"],primary["accepted"],short,
                             cfg.get("formal_gates",cfg.get("formal")))
        reports[law] = dict(
            **diagnostics, replay=replay, exact_checkpoint_recovery=True,
            non_wall_fields_exact=non_wall_fields, prefix_fields_exact=prefix_fields,
            proposal_sha256=digest(spec), checkpoint_sha256={kind:digest(path) for kind,path in paths.items()},
            likelihood_calls=int(primary["likelihood_calls"]),
            wall_seconds={kind:float(fields["wall_seconds"]) for kind,fields in a.items()},
        )
    return dict(independent_replay_passed=True, pilot_passed=all(r["passed"] for r in reports.values()),
                formal_admission_support=all(r["passed"] for r in reports.values()),
                diagnostics_arviz_version=az.__version__, branches=list(BRANCH_NAMES), laws=reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--config",type=Path,required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    data = verify(args.out,config,score_eta=independent_score(config))
    data["protocol_sha256"] = digest(args.config)
    data["verifier_sha256"] = digest(Path(__file__))
    print(json.dumps(data,allow_nan=False,indent=2))


if __name__=="__main__":
    main()
