"""Numerical nominal frontier. The interval decisions remain in the archived v1.9.6 receipts."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize, minimize_scalar


def frontier(G, b, d, record):
    h = np.mean(record["label_receipt"]["bounds_from_prior_trace_receipt"])
    witness = record["trace_bands"][-1]["strict_witnesses"][0]
    x0 = np.r_[witness["m"], witness["pi_group0"]]
    cap = .97**4
    A = np.c_[np.eye(256), np.repeat([-cap, cap], 128)]
    constraints = LinearConstraint(A, -np.inf, np.repeat([0., cap], 128))

    def difference(m):
        return m @ G @ m - 2 * m @ b

    solution = minimize(
        lambda x: -x[:-1] @ d, x0, jac=lambda x: np.r_[-d, 0.], method="SLSQP",
        bounds=Bounds(0., 1.),
        constraints=[constraints, dict(
            type="ineq", fun=lambda x: -difference(x[:-1]),
            jac=lambda x: np.r_[2 * (b - G @ x[:-1]), 0.],
        )],
        options={"maxiter": 300, "ftol": 1e-11},
    )
    # A feasible point and a linear support bound can be obtained even after an iteration limit.
    pi = np.clip(solution.x[-1], 0., 1.)
    m = np.clip(solution.x[:-1], 0., np.repeat([pi, 1 - pi], 128) * cap)
    m *= min(1., 2 * m @ b / (m @ G @ m)) * (1 - 1e-10)
    assert difference(m) < 0
    grad = 2 * (G @ m - b)

    def support(t):
        # For t >= 0, bound (d - t*grad).z over the grouped box simplex.
        return (t * (m @ G @ m) + cap * np.maximum(0, d - t * grad).reshape(2, 128).sum(axis=1).max()) / h

    dual = minimize_scalar(support, bounds=(0., 1e4), method="bounded", options={"xatol": 1e-13})
    lower, upper = m @ d / h, support(dual.x)
    assert upper >= lower and dual.x >= 0
    return dict(trace_nominal=h, lower=lower, upper=upper, t=dual.x, point_f=difference(m),
                prob0=pi, iterations=int(solution.nit), gap=upper - lower)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    source = Path("results/research/route-b/v196-first-parallel/capacity")
    raw = (source / "reachability.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "a4083f386b6c223f0d179a9788847e19acc90e08d231ab03f3ec2e793d00bb69"
    table = {}
    for c, record in json.loads(raw)["controls"].items():
        path = source / f"{c}-labels.npz"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["label_receipt"]["npz_sha256"]
        with np.load(path, allow_pickle=False) as terms:
            table[c] = frontier(terms["gram"], terms["label"], terms["trace"], record)
        print(c, table[c], flush=True)
    (Path(__file__).parent / "frontier.json").write_text(json.dumps(table, indent=2, allow_nan=False) + "\n")
