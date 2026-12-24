"""Independent custody and diagnostics for the ACC-aware Item 05 sampler."""

import numpy as np
from scipy.special import expit, logsumexp

import tdcii_item05_audit as legacy
from tdcii_item05_audit import exact_checkpoints, numeric_gap, replay_path, require


ACC_BRANCH = 6
BRANCH_NAMES = (*legacy.BRANCH_NAMES, "physical_acc_regions")


class IndependentACCProposal(legacy.IndependentMixture):
    """Replay the seven kernels from their normalized densities and stored RNGs."""

    def __init__(self, spec, design, bounds):
        probabilities = np.asarray(design["branch_probabilities"], dtype=float)
        require(probabilities.shape == (len(BRANCH_NAMES),)
                and np.isfinite(probabilities).all() and (probabilities > 0).all()
                and abs(probabilities.sum() - 1.) <= 1e-14, "Invalid ACC-aware branch probabilities")
        legacy_probabilities = probabilities[:ACC_BRANCH]
        super().__init__(spec["tail_mixture"],
                         {**design, "branch_probabilities": legacy_probabilities / legacy_probabilities.sum()},
                         bounds)
        self.use = probabilities
        weights = spec.get("conditional_weights", {})
        require(set(weights) <= {"1"}, "Unexpected conditional mixture branch")
        self.acc_weights = np.asarray(weights.get("1", self.weights), dtype=float)
        require(self.acc_weights.shape == self.weights.shape and np.isfinite(self.acc_weights).all()
                and (self.acc_weights > 0).all() and abs(self.acc_weights.sum() - 1.) <= 1e-14,
                "Invalid ACC–AST conditional weights")
        require(len(self.axes) == 3 and tuple(self.axes[0]) == (0, 6, 7),
                "ACC–AST block coordinates changed")
        self.acc_edges = np.asarray(design["acc_region_edges"], dtype=float)
        self.acc_mass = np.asarray(design["acc_region_mass"], dtype=float)
        require(self.acc_edges.shape == (5,) and self.acc_mass.shape == (4,)
                and np.isfinite(self.acc_edges).all()
                and self.acc_edges[0] == self.lower[0] and self.acc_edges[-1] == self.upper[0]
                and (np.diff(self.acc_edges) > 0).all() and (self.acc_mass > 0).all()
                and abs(self.acc_mass.sum() - 1.) <= 1e-14,
                "Invalid piecewise ACC proposal in physical coordinates")

    def conditional(self, eta, branch):
        if branch != 1:
            return super().conditional(eta, branch)
        selected, fixed, kernels = self.conditioning[0]
        weighted = np.asarray([np.log(w) + spec[0].logpdf(eta[fixed])
                               for w, spec in zip(self.acc_weights, kernels, strict=True)])
        probabilities = np.exp(weighted - logsumexp(weighted))
        return selected, fixed, kernels, probabilities

    def draw(self, eta, rng):
        branch = int(rng.choice(len(self.use), p=self.use))
        if branch == 0:
            component = int(rng.choice(len(self.weights), p=self.weights))
            normal = rng.standard_normal(eta.size)
            radius = rng.chisquare(self.df[component])
            return branch, self.centers[component] + (self.roots[component] @ normal)*np.sqrt(
                self.df[component] / radius)
        next_eta = eta.copy()
        if branch in (1, 2, 3):
            selected, fixed, kernels, probabilities = self.conditional(eta, branch)
            component = int(rng.choice(len(probabilities), p=probabilities))
            _, marginal, regression, root = kernels[component]
            centered = eta[fixed] - self.centers[component, fixed]
            squared_distance = centered @ np.linalg.solve(marginal, centered)
            conditional_center = self.centers[component, selected] + regression @ centered
            normal = rng.standard_normal(len(selected))
            radius = rng.chisquare(self.df[component] + len(fixed))
            next_eta[selected] = conditional_center + (root @ normal)*np.sqrt(
                (self.df[component] + squared_distance) / radius)
        elif branch == 5:
            next_eta += self.walk * rng.standard_normal(eta.size)
        elif branch in (4, ACC_BRANCH):
            axis, edges, weights = (9, self.edges, self.mass) if branch == 4 else (0, self.acc_edges, self.acc_mass)
            component = int(rng.choice(len(weights), p=weights))
            physical = rng.uniform(edges[component], edges[component + 1])
            unit = (physical - self.lower[axis]) / (self.upper[axis] - self.lower[axis])
            next_eta[axis] = np.log(unit) - np.log1p(-unit)
        else:
            raise ValueError(f"Unregistered proposal branch {branch}")
        return branch, next_eta

    def log_acc(self, values):
        span = self.upper[0] - self.lower[0]
        x = self.lower[0] + span*expit(values)
        j = np.clip(np.searchsorted(self.acc_edges, x, side="right") - 1, 0, len(self.acc_mass) - 1)
        return (np.log(self.acc_mass[j] / np.diff(self.acc_edges)[j]) + np.log(span)
                - np.logaddexp(0., values) - np.logaddexp(0., -values))

    def log_joint_acc_weights(self, eta):
        return logsumexp(np.stack([np.log(w) + law.logpdf(eta)
                                  for w, law in zip(self.acc_weights, self.joint, strict=True)]), axis=0)

    def ratios(self, old, new, branch):
        ratio = np.zeros(branch.shape)
        for i, (_, fixed, _) in enumerate(self.conditioning, start=1):
            selected = branch == i
            np.testing.assert_array_equal(old[selected][:, fixed], new[selected][:, fixed],
                                          err_msg=f"Conditional branch {i} modified held coordinates")
        joint = (branch == 0) | (branch == 2) | (branch == 3)
        if joint.any():
            ratio[joint] = self.log_joint(old[joint]) - self.log_joint(new[joint])
        acc_ast = branch == 1
        if acc_ast.any():
            # The complementary marginal cancels since those coordinates do not move.
            ratio[acc_ast] = self.log_joint_acc_weights(old[acc_ast]) - self.log_joint_acc_weights(new[acc_ast])
        fp = branch == 4
        np.testing.assert_array_equal(old[fp][:, :9], new[fp][:, :9],
                                      err_msg="Peak-frequency branch modified held coordinates")
        ratio[fp] = self.log_frequency(old[fp, 9]) - self.log_frequency(new[fp, 9])
        acc = branch == ACC_BRANCH
        np.testing.assert_array_equal(old[acc][:, 1:], new[acc][:, 1:],
                                      err_msg="Physical ACC branch modified held coordinates")
        ratio[acc] = self.log_acc(old[acc, 0]) - self.log_acc(new[acc, 0])
        return ratio


def check_shapes(raw, n, name):
    """Enforce the inherited archive format and the new branch alphabet."""
    branch = raw["branch"]
    require(branch.dtype.kind in "iu" and np.isin(branch, np.arange(len(BRANCH_NAMES))).all(),
            f"Invalid transition branch in {name}")
    legacy.check_shapes({**raw, "branch": np.minimum(branch, ACC_BRANCH-1)}, n, name)


def verify_chain(raw, prefix, body, design, bounds, seeds, split, score, law):
    """Replay every transition and check independent target witnesses on all kernels."""
    n = int(raw["next_step"])
    require(0 < split <= n, "Invalid restart split")
    check_shapes(raw, n, "full")
    check_shapes(prefix, split, "prefix")
    np.testing.assert_array_equal(raw["starts"], body.get("starts", body.get("start_logits")),
                                  err_msg="Replay initial coordinates differ from the proposal")
    for field in legacy.TRAJECTORY:
        np.testing.assert_array_equal(raw[field][:, :split], prefix[field], err_msg=f"Prefix identity {field}")
    for field in ("starts", "start_target"):
        np.testing.assert_array_equal(raw[field], prefix[field], err_msg=f"Prefix identity {field}")
    reference = IndependentACCProposal(body, design, bounds)
    receipt = replay_path(raw, prefix, reference, seeds, split, score, law)
    if score is not None:
        valid_acc = (raw["branch"] == ACC_BRANCH) & np.isfinite(raw["proposal_target"])
        witnesses = [(c, int(indices[0])) for c, row in enumerate(valid_acc)
                     if (indices := np.flatnonzero(row)).size]
        if witnesses:
            coords = tuple(np.asarray(witnesses).T)
            retain_error = numeric_gap(score(law, raw["eta"][coords]), raw["target"][coords],
                                       "ACC branch retained witness", 1e-8)
            candidate_error = numeric_gap(score(law, raw["proposal_eta"][coords]), raw["proposal_target"][coords],
                                          "ACC branch proposal witness", 1e-8)
            receipt["score_replay"]["witness_target_max_error"] = max(
                receipt["score_replay"]["witness_target_max_error"], retain_error, candidate_error)
        receipt["score_replay"]["acc_branch_witnesses"] = len(witnesses)
    receipt["branches_replayed"] = np.bincount(raw["branch"].ravel(), minlength=len(BRANCH_NAMES)).tolist()
    return receipt


def mixing(theta, branch, accepted, short, formal=None):
    """Use the original gates and add the seventh branch to the accounting."""
    report = legacy.mixing(theta, branch, accepted, short, formal)
    discard = short["discard"]
    kind = branch[:, discard:]
    moved = accepted[:, discard:]
    use = kind == ACC_BRANCH
    tries, moves = use.sum(axis=1), (use & moved).sum(axis=1)
    report["branches"][BRANCH_NAMES[ACC_BRANCH]] = dict(
        attempted=int(tries.sum()), accepted=int(moves.sum()),
        rate=float(moves.sum() / tries.sum()) if tries.sum() else None,
        attempted_by_chain=tries.tolist(), accepted_by_chain=moves.tolist(),
        rate_by_chain=[float(n/d) if d else None for n, d in zip(moves, tries, strict=True)],
    )
    for record in report["peak_frequency"].values():
        low = theta[:, discard:, 9] < record["threshold"]
        crossings = (np.diff(low, axis=1) & use[:, 1:]).sum(axis=1)
        require(not crossings.any(), "Physical ACC branch crossed the peak-frequency cut")
        record["crossings_by_branch"][BRANCH_NAMES[ACC_BRANCH]] = crossings.tolist()
    return report
