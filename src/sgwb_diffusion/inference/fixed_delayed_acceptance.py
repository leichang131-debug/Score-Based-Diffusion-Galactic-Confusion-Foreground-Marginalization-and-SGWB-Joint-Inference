"""Fixed-target direct and two-stage Metropolis–Hastings with split RNG streams."""

from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from ..data.checkpoint import atomic_npz


STREAMS = ("proposal", "stage1", "stage2")
HISTORY = {
    "eta": float,
    "target": float,
    "proxy": float,
    "proposal_eta": float,
    "proposal_target": float,
    "proposal_proxy": float,
    "log_q_ratio": float,
    "log_u1": float,
    "log_u2": float,
    "branch": np.uint16,
    "inside": bool,
    "stage_one": bool,
    "accepted": bool,
}
TIMINGS = frozenset(("timing_json", "checkpoint_write_seconds"))
SCHEMA = "fixed-delayed-acceptance-v1"


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _cache_key(binding, eta, target, proxy):
    digest = sha256(binding.encode())
    for value in (eta, target, proxy):
        digest.update(np.ascontiguousarray(value, dtype="<f8").tobytes())
    return digest.hexdigest()


def _rngs(seed_keys, chains):
    if set(seed_keys) != set(STREAMS):
        raise ValueError("Register proposal, first-stage and second-stage random streams")
    seeds = [[int(x) for x in seed_keys[name]] for name in STREAMS]
    if any(len(group) != chains for group in seeds) or len(set(sum(seeds, []))) != chains * 3:
        raise ValueError("Each chain and transition role requires a distinct registered seed")
    return [[np.random.default_rng(seed) for seed in group] for group in seeds]


def _evaluate(evaluator, points, role):
    values = np.asarray(evaluator(points), dtype=float)
    if values.shape != (len(points),) or not np.isfinite(values).all():
        raise ValueError(f"{role} produced an invalid value within registered support")
    return values


def _inside(inside, points):
    result = np.asarray(inside(points))
    if result.dtype != np.bool_ or result.shape != (len(points),):
        raise ValueError("Support predicate must return one Boolean per candidate")
    return result


def log_acceptance(candidate, current, log_correction):
    """Return the clipped log acceptance with errors on numerical overflow."""
    with np.errstate(over="raise", invalid="raise"):
        return np.minimum(0., (candidate - current) + log_correction)


def _read(path):
    with np.load(path, allow_pickle=False) as file:
        return dict(file)


def _counts(history, n_chains, delayed):
    inside = history["inside"]
    stage_one = history["stage_one"]
    accepted = history["accepted"]
    return {
        "proposed": int(inside.size),
        "prior_rejections": int(inside.size - inside.sum()),
        "proxy_initial_calls": n_chains if delayed else 0,
        "proxy_proposal_calls": int(inside.sum()) if delayed else 0,
        "full_initial_calls": n_chains,
        "full_proposal_calls": int(stage_one.sum()),
        "stage_one_passes": int(stage_one.sum()),
        "stage_one_rejections": int(inside.sum() - stage_one.sum()),
        "stage_two_rejections": int(stage_one.sum() - accepted.sum()),
        "accepted": int(accepted.sum()),
    }


def sample_fixed(target, proxy, inside, draw, starts, seed_keys, steps, identity, path, *,
                 restart=None):
    """Evaluate the same target in direct and delayed modes.

    `draw(x, rng)` returns (branch, proposal, log q(x|proposal)/q(proposal|x)).
    A fixed mixture of reversible kernels can supply the ratio for its selected
    branch. The target, proxy and support callbacks evaluate batches of rows.
    `identity` binds the target, support/prior, proxy and proposal to the caller's
    frozen inputs. The two uniform streams are advanced independently each step.
    """
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite checkpoint {path}")
    if not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ValueError("Checkpoint endpoint must be a positive integer")
    starts = np.asarray(starts, dtype=float)
    if (starts.ndim != 2 or not all(starts.shape) or not np.isfinite(starts).all()
            or not _inside(inside, starts).all()):
        raise ValueError("Initial states must lie inside registered support")
    if not isinstance(identity, dict) or not identity:
        raise ValueError("A frozen target and proposal identity is required")
    chains, dim = starts.shape
    proposal_rng, stage1_rng, stage2_rng = rngs = _rngs(seed_keys, chains)
    delayed = proxy is not None
    binding = _json({"schema": SCHEMA, "sampler": "delayed" if delayed else "direct", "inputs": identity,
                     "seed_keys": {k: [int(x) for x in seed_keys[k]] for k in STREAMS}})
    history = {name: np.empty((chains, steps, dim) if name in ("eta", "proposal_eta") else
                              (chains, steps), dtype=dtype) for name, dtype in HISTORY.items()}
    clock = {"wall_seconds": 0., "full_seconds": 0., "proxy_seconds": 0.,
             "restart_read_seconds": 0.}
    if restart is None:
        first = 0
        begin = perf_counter()
        started = perf_counter()
        values = _evaluate(target, starts, "Full target")
        clock["full_seconds"] += perf_counter() - started
        proxy_values = np.full(chains, np.nan)
        if delayed:
            started = perf_counter()
            proxy_values = _evaluate(proxy, starts, "Proxy")
            clock["proxy_seconds"] += perf_counter() - started
        position = starts.copy()
        start_target = values.copy()
        start_proxy = proxy_values.copy()
        clock["wall_seconds"] += perf_counter() - begin
    else:
        started = perf_counter()
        saved = _read(restart)
        if saved["identity_json"].item() != binding or not np.array_equal(saved["starts"], starts):
            raise ValueError("Frozen checkpoint input, seed, proposal or start identity mismatch")
        first = int(saved["next_step"])
        if not 0 < first < steps:
            raise ValueError("Checkpoint boundary must lie inside the requested run")
        for key in HISTORY:
            if history[key][:, :first].shape != saved[key].shape or history[key].dtype != saved[key].dtype:
                raise ValueError(f"Malformed checkpoint history field {key}")
            history[key][:, :first] = saved[key]
        position, values, proxy_values = [saved[name][:, -1].copy() for name in ("eta", "target", "proxy")]
        expected_key = _cache_key(binding, position, values, proxy_values)
        if saved["cache_key"].item() != expected_key or not _inside(inside, position).all():
            raise ValueError("Last retained cached density or state changed")
        if _json(_counts(saved, chains, delayed)) != saved["counts_json"].item():
            raise ValueError("Checkpoint call ledger disagrees with stored history")
        for group, role in zip(rngs, STREAMS, strict=True):
            states = json.loads(saved[f"{role}_rng_json"].item())
            for rng, state in zip(group, states, strict=True):
                rng.bit_generator.state = state
        start_target = saved["start_target"]
        start_proxy = saved["start_proxy"]
        clock.update(json.loads(saved["timing_json"].item()))
        clock["restart_read_seconds"] += perf_counter() - started

    begin = perf_counter()
    for step in range(first, steps):
        proposed = [draw(x, rng) for x, rng in zip(position, proposal_rng, strict=True)]
        branch, proposal, q_ratio = map(np.asarray, zip(*proposed, strict=True))
        if (branch.shape != (chains,) or branch.dtype.kind not in "ui" or
                np.any(branch < 0) or np.any(branch > np.iinfo(np.uint16).max) or
                proposal.shape != starts.shape or not np.isfinite(proposal).all() or
                q_ratio.shape != (chains,) or np.isnan(q_ratio).any() or np.isposinf(q_ratio).any()):
            raise ValueError("Proposal or reverse-forward ratio is invalid")

        valid = _inside(inside, proposal)
        log_u1 = np.log1p(-np.fromiter((rng.random() for rng in stage1_rng), float, chains))
        log_u2 = np.log1p(-np.fromiter((rng.random() for rng in stage2_rng), float, chains))
        proposed_proxy = np.full(chains, np.nan)
        proposed_values = np.full(chains, np.nan)
        stage_one = valid.copy()
        delta_proxy = np.zeros(chains)
        if delayed and valid.any():
            started = perf_counter()
            proposed_proxy[valid] = _evaluate(proxy, proposal[valid], "Proxy")
            clock["proxy_seconds"] += perf_counter() - started
            with np.errstate(over="raise", invalid="raise"):
                delta_proxy[valid] = proposed_proxy[valid] - proxy_values[valid]
            stage_one[valid] = log_u1[valid] <= log_acceptance(
                delta_proxy[valid], 0., q_ratio[valid],
            )

        accepted = np.zeros(chains, dtype=bool)
        if stage_one.any():
            started = perf_counter()
            proposed_values[stage_one] = _evaluate(target, proposal[stage_one], "Full target")
            clock["full_seconds"] += perf_counter() - started
            correction = (-delta_proxy if delayed else q_ratio)[stage_one]
            accepted[stage_one] = log_u2[stage_one] <= log_acceptance(
                proposed_values[stage_one], values[stage_one], correction,
            )
        position[accepted] = proposal[accepted]
        values[accepted] = proposed_values[accepted]
        proxy_values[accepted] = proposed_proxy[accepted]
        fields = (position, values, proxy_values, proposal, proposed_values, proposed_proxy,
                  q_ratio, log_u1, log_u2, branch, valid, stage_one, accepted)
        for name, value in zip(HISTORY, fields, strict=True):
            history[name][:, step] = value
    clock["wall_seconds"] += perf_counter() - begin

    info = {f"{role}_rng_json": np.asarray(_json([rng.bit_generator.state for rng in group]))
            for role, group in zip(STREAMS, rngs, strict=True)}
    info.update(starts=starts, start_target=start_target, start_proxy=start_proxy,
                identity_json=np.asarray(binding), cache_key=np.asarray(_cache_key(binding, position, values, proxy_values)),
                counts_json=np.asarray(_json(_counts(history, chains, delayed))),
                timing_json=np.asarray(_json(clock)), next_step=np.asarray(steps))
    result = {**history, **info}
    path.parent.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    atomic_npz(path, **result)
    result["checkpoint_write_seconds"] = np.asarray(perf_counter() - started)
    return result


def assert_exact_restart(continuous, resumed):
    """Compare all persisted values and random states, excluding only elapsed times."""
    fine = _read(continuous) if isinstance(continuous, (str, Path)) else continuous
    split = _read(resumed) if isinstance(resumed, (str, Path)) else resumed
    expected = set(fine) - TIMINGS
    if expected != set(split) - TIMINGS:
        raise ValueError("Continuous and resumed checkpoint fields differ")
    for field in sorted(expected):
        first, second = np.asarray(fine[field]), np.asarray(split[field])
        if (first.shape != second.shape or first.dtype != second.dtype or first.tobytes() != second.tobytes()):
            raise ValueError(f"Exact checkpoint replay differs at {field}")
    return True
