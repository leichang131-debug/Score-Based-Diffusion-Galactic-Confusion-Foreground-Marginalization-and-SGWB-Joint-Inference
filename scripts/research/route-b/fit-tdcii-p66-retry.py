#!/usr/bin/env python3
"""Build a frozen P6.6 retry proposal using an archived chain for development."""
import argparse
import json
from pathlib import Path
import runpy

import numpy as np
from scipy.special import logit

from sgwb_diffusion.inference.p66_evidence import stream_keys

HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE / "sample-tdcii-p66.py"))
F = runpy.run_path(str(HERE / "fit-tdcii-p66-weighted-mixture.py"))["fit"]
CONFIG = S["M"]["read"](S["M"]["CONFIG"])


def fit_retry(args):
    protocol, matrix, _, _ = S["P"]["registry"]()
    checkpoint = args.attempt / "formal/checkpoint.npz"
    audit = json.loads((args.attempt / "formal/audit.json").read_text())
    source_sha = S["digest"](checkpoint)
    if audit["passed"] or source_sha != audit["checkpoint_sha256"]:
        raise ValueError("Expected an intact, failed formal attempt for proposal development")
    proposal_path = args.attempt / "proposal.json"
    proposal = json.loads(proposal_path.read_text())
    digest = S["digest"](proposal_path)
    if digest != audit["identity"]["proposal_sha256"]:
        raise ValueError("Source proposal does not match the source audit")
    low, high = np.asarray(matrix["prior"]["bounds_code"]).T
    with np.load(checkpoint, allow_pickle=False) as data:
        if json.loads(data["identity"].item()) != audit["identity"]:
            raise ValueError("Source chain and audit have different identities")
        draws = data["draws"][:, protocol["discard"]::4].reshape(-1, len(low))
    coordinates = logit((draws - low) / (high - low))
    if not np.isfinite(coordinates).all():
        raise ValueError("Invalid source chain coordinates")

    mean = coordinates.mean(axis=0)
    root = np.linalg.cholesky(np.cov(coordinates.T))
    white = np.linalg.solve(root, (coordinates - mean).T).T
    weights = np.full(len(white), 1 / len(white))
    binding = dict(source_checkpoint_sha256=source_sha, source_proposal_sha256=digest,
                   target_sha256=audit["identity"]["receipt_sha256"], block=args.block,
                   probability=args.probability)
    fit_key, check_key = (stream_keys(args.seed, ["proposal-fit", purpose], binding, count=1)[0]
                          for purpose in ("mixture", "validation"))
    centers, shapes, proportions, objective = F(white, weights, 18, fit_key)
    fitted = [dict(center=(mean + root @ center).tolist(), shape=(root @ cov @ root.T).tolist(), df=12)
              for center, cov in zip(centers, shapes, strict=True)]

    names = matrix["prior"]["parameter_order"]
    log_a2, log_fp = names.index("log_A2"), names.index("log_fp")
    tail_masks = {
        "log_A2 lower decile": draws[:, log_a2] < np.quantile(draws[:, log_a2], .1),
        "log_A2 upper decile": draws[:, log_a2] > np.quantile(draws[:, log_a2], .9),
        "log_fp below -2.95": draws[:, log_fp] < -2.95,
        "log_fp above -2.5": draws[:, log_fp] > -2.5,
    }
    tails = []
    counts = {}
    for label, mask in tail_masks.items():
        block = coordinates[mask]
        counts[label] = int(len(block))
        if len(block) < 60:
            continue
        shape = .92 * np.cov(block.T) + .08 * (root @ root.T)
        tails.append(dict(center=block.mean(axis=0).tolist(), shape=shape.tolist(), df=8))
    old = proposal["tail_mixture"]
    defensive_mass = .30 if audit["identity"]["method"] == "B-affine-VP" else .15
    tail_mass = .12
    mixture_weights = np.r_[(1-defensive_mass-tail_mass)*proportions,
                           np.full(len(tails),tail_mass/len(tails)), defensive_mass*np.array(old["weights"])]
    proposal["tail_mixture"] = dict(version=1, weights=mixture_weights.tolist(),
                                    components=fitted+tails+old["components"])
    axes = [names.index(x) for x in args.block]
    proposal.pop("directional_slice", None)
    proposal.pop("difference_bank", None)
    proposal["conditional_axes"] = axes
    proposal["local_kernel"] = dict(version=1, probability=args.probability, axes=axes,
        covariance=(root @ root.T)[np.ix_(axes, axes)].tolist())
    proposal["retry_fit"] = dict(source_checkpoint_sha256=source_sha, source_proposal_sha256=digest,
        script_sha256=S["digest"](Path(__file__)), receipt_sha256=audit["identity"]["receipt_sha256"],
        discard=protocol["discard"], thin=4, mixture_fit_seed=args.seed,
        rng_plan=dict(master_seed=args.seed, mixture_key=fit_key, validation_key=check_key),
        fitted_components=len(fitted),
        local_block=args.block, source_selected_counts=counts, defensive_mass=defensive_mass,
        tail_mass=tail_mass, objective=objective, stage="proposal development only")
    mixture = S["M"]["Proposal"](proposal, CONFIG)
    conditional = S["ConditionalProposal"](mixture, axes)
    rng = np.random.default_rng(check_key)
    error = 0.
    for state in mixture.draw(rng, 128):
        proposed, ratio = conditional.draw(state, rng)
        np.testing.assert_array_equal(proposed[conditional.fixed], state[conditional.fixed])
        exact = mixture.logpdf(state) - mixture.logpdf(proposed)
        # The two equivalent densities use different matrix factorizations.
        np.testing.assert_allclose(ratio, exact, atol=1e-8, rtol=0.)
        error = max(error, abs(ratio-exact))
    proposal["retry_fit"]["conditional_ratio_max_abs_error"] = float(error)
    with args.output.open("x") as stream:
        json.dump(proposal, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(args.output, "proposal verified", error, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--probability", type=float, default=.5)
    parser.add_argument("--block", nargs="+", required=True)
    fit_retry(parser.parse_args())
