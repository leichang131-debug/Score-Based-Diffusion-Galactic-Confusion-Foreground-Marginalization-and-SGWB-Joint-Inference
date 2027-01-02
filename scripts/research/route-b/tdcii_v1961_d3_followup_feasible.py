"""Certified joint tensor and signed weak-risk feasibility on the fixed D3 axes."""

from fractions import Fraction
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from scipy.optimize import LinearConstraint, minimize

from tdcii_v1961_d3_feasible import CAP, certify, dyadic_vector, rounded_bound, solve_bound
from tdcii_v1961_d3_tensor import label_arrays, load_center, require


SCHEMA = "tdcii-v1961-d3-followup-feasible-input-v1"
ROLES = ("fit", "selection", "independent_retest")
PROTOCOL = Path("configs/research/route-b/v1961-d3-followup/protocol.json")
WEAK_COUNT = 64
RISK_LIMIT = Fraction(1, 10000)
FLOOR = Fraction(1, 10**12)


def digest(path):
    with Path(path).open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    text = json.dumps(value, allow_nan=False, indent=2) + "\n"
    with Path(path).open("x", encoding="utf-8") as output:
        output.write(text)


def input_rows(path):
    """Bind each admissible input to its signed full-cohort axis receipt."""
    path = Path(path)
    manifest = read(path)
    plan_path = Path(manifest.get("protocol_path", PROTOCOL))
    registry_path = Path(manifest.get("registry_path", path.parent / "registry.json"))
    audit_path = Path(manifest.get("formal_axis_audit_path", path.parent / "axes/formal-axis-audit.json"))
    require(manifest["schema"] == SCHEMA and plan_path.resolve() == PROTOCOL.resolve()
            and manifest["weak_count"] == WEAK_COUNT and manifest["risk_limit"] == float(RISK_LIMIT),
            "Different frozen D3 joint feasibility protocol")
    for name, artifact in (("protocol", plan_path), ("registry", registry_path),
                           ("formal_axis_audit", audit_path)):
        require(manifest[f"{name}_sha256"] == digest(artifact), f"Altered joint input {name}")
    plan, registry, audit = map(read, (plan_path, registry_path, audit_path))
    limits = plan["joint_feasibility"]
    require(limits["weak_count"] == WEAK_COUNT and limits["risk_limit"] == float(RISK_LIMIT)
            and limits["denominator_floor"] == float(FLOOR) and limits["strictly_negative_tensor_upper"],
            "Different threshold or weak-axis scope")
    rows = manifest["centers"]
    identifiers = [row["id"] for row in rows]
    records = registry["centers"]
    center_count = len(records)
    require(center_count == len(set(identifiers)) == len(rows) == 48
            and identifiers == [record["id"] for record in records]
            and set(audit["centers"]) == set(identifiers) and audit["formal_axis_condition_passed"]
            and audit["registry_sha256"] == manifest["registry_sha256"]
            and registry["protocol_sha256"] == audit["protocol_sha256"] == manifest["protocol_sha256"],
            "Incomplete role registry or axis admission")
    admission_limits = {key: plan["numerical"][key] for key in ("arithmetic", "whitening", "source", "total")}
    require(audit["limits"] == admission_limits, "Axis proof used different numerical limits")
    for role in ROLES:
        require(sum(record["role"] == role for record in records) == 16, f"Unfrozen {role} denominator")
    require(audit["axes_passed"] == 48 * 256 and not audit["any_held_prior_stream_opened"]
            and audit["original_sha256_failure_preserved"],
            "Axis receipt coverage or sealed-stream status differs")
    for row, record in zip(rows, records, strict=True):
        center = row["id"]
        signed = audit["centers"][center]
        path = Path(row["axis_path"])
        source = path.with_suffix(".json")
        closed = read(source)
        require(row["role"] == record["role"] == signed["role"]
                and row.get("layer", record["layer"]) == record["layer"] == signed["layer"]
                and signed["axes_passed"] == closed["axes_passed"] == 256
                and closed["center"] == record and closed["registry_sha256"] == manifest["registry_sha256"]
                and closed["payload_sha256"] == row["axis_sha256"]
                and digest(path) == row["axis_sha256"] == signed["axis_file_sha256"]
                and digest(source) == signed["axis_receipt_sha256"],
                f"Uncertified or changed joint input for {center}")
    return rows


def arrays(pack):
    labels, _ = label_arrays(pack)
    # The independent recheck constructs this same center-input radius in
    # exact arithmetic. Round up its one binary floating addition once here.
    radius = np.nextafter(pack["phase_arithmetic_radius"] + pack["phase_white_radius"], np.inf)
    require(np.all(labels > radius), "A joint axis label has no certified positive lower bound")
    return pack["gram"], pack["gram_radius"], labels, radius


def fit_weak_axes(rows):
    """Freeze the original stable 64-axis ranking using new fit labels only."""
    labels = np.stack([load_center(row["axis_path"])["phase"] for row in rows if row["role"] == "fit"])
    return np.argsort(np.median(labels, axis=0), kind="stable")[:WEAK_COUNT].tolist()


def signed_risks(g, gr, b, br, m, weak):
    """Direct rational intervals for both center-local weak risks."""
    mass = dyadic_vector(m)
    denominator = [Fraction(0), Fraction(0)]
    squared_positive = [Fraction(0), Fraction(0)]
    squared_negative = [Fraction(0), Fraction(0)]
    for i in weak:
        label, width = Fraction(float(b[i])), Fraction(float(br[i]))
        residual = sum(x * y for x, y in zip(dyadic_vector(g[i]), mass, strict=True)) - label
        radius = sum(x * y for x, y in zip(dyadic_vector(gr[i]), mass, strict=True)) + width
        lower, upper = residual - radius, residual + radius
        denominator[0] += max(0, label - width)**2
        denominator[1] += (label + width)**2
        squared_positive[0] += max(0, lower)**2
        squared_positive[1] += max(0, upper)**2
        squared_negative[0] += max(0, -upper)**2
        squared_negative[1] += max(0, -lower)**2
    denominator = [max(FLOOR, value) for value in denominator]

    def interval(numerator):
        return [rounded_bound(numerator[0] / denominator[1], False),
                rounded_bound(numerator[1] / denominator[0], True)]

    return {"positive": interval(squared_positive), "negative": interval(squared_negative),
            "denominator": [rounded_bound(denominator[0], False), rounded_bound(denominator[1], True)]}


def passes(weak_risk):
    return all(Fraction(weak_risk[sign][1]) <= RISK_LIMIT for sign in ("positive", "negative"))


def strictly_inside_displacement_cap(mass, probability):
    p = Fraction(probability)
    for i, value in enumerate(dyadic_vector(mass)):
        ceiling = CAP * (p if i < len(mass) // 2 else 1 - p)
        require(value == 0 or value < ceiling, "A mass attains an open displacement cap")


def openness(mass, probability, risk, tensor_upper):
    """Record strict margins that permit an interior approach to the witness."""
    boundary = sum(1 for value in mass if value == 0)
    weak_margin = {sign: rounded_bound(RISK_LIMIT - Fraction(risk[sign][1]), False)
                   for sign in ("positive", "negative")}
    closed_probability = probability in (0., 1.)
    return {
        "zero_axes": boundary,
        "group_probability_on_boundary": closed_probability,
        "finite_logits_witness": boundary == 0 and not closed_probability,
        "strict_risk_margins": weak_margin,
        "strict_negative_tensor_margin": -tensor_upper,
        "strict_risks_allow_interior_approach": min(weak_margin.values()) > 0,
    }


def admissible_risks(risks, open_status):
    return passes(risks) and (open_status["finite_logits_witness"]
                             or open_status["strict_risks_allow_interior_approach"])


def constrained_candidate(g, gr, b, br, weak, pure):
    """Find a witness under conservative squared-sign constraints using SLSQP."""
    n = len(b)
    cap = float(CAP) - 2e-10
    group_slope = np.repeat([-cap, cap], n // 2)
    group_upper = np.repeat([0., cap], n // 2)
    group_constraint = LinearConstraint(np.column_stack((np.eye(n), group_slope)), -np.inf, group_upper)
    weak = np.asarray(weak)
    upper_rows = g[weak] + gr[weak]
    negative_rows = gr[weak] - g[weak]
    positive_target = b[weak] - br[weak]
    negative_target = -b[weak] - br[weak]
    denominator = max(float(FLOOR), float(positive_target @ positive_target))
    objective_scale = max(float(FLOOR), float(b @ b))

    def objective(x):
        weight = x[:-1]
        projected = g @ weight
        return (weight @ projected - 2 * b @ weight) / objective_scale, np.r_[2 * (projected - b) / objective_scale, 0.]

    def risk(x, matrix, target):
        positive = np.maximum(0., matrix @ x[:-1] - target)
        return positive @ positive / denominator

    def risk_jacobian(x, matrix, target):
        positive = np.maximum(0., matrix @ x[:-1] - target)
        return np.r_[2 * positive @ matrix / denominator, 0.]

    # This small inward margin is only used in the numerical search. Exact
    # rational admission below always compares to the frozen original bound.
    limit = float(RISK_LIMIT) * (1. - 1e-5)
    constraints = [group_constraint]
    for matrix, target in ((upper_rows, positive_target), (negative_rows, negative_target)):
        constraints.append({
            "type": "ineq",
            "fun": lambda x, a=matrix, z=target: limit - risk(x, a, z),
            "jac": lambda x, a=matrix, z=target: -risk_jacobian(x, a, z),
        })
    initial = np.r_[pure["m"], pure["pi_group0"]]
    result = minimize(objective, initial, jac=True, method="SLSQP", constraints=constraints,
                      bounds=[(0., cap)] * n + [(0., 1.)], options={"maxiter": 500, "ftol": 1e-13})
    probability = float(np.clip(result.x[-1], 0., 1.))
    ceilings = cap * np.repeat([probability, 1. - probability], n // 2)
    mass = np.clip(result.x[:-1], 0., ceilings)
    return mass, probability, {"success": bool(result.success), "iterations": int(result.nit),
                               "status": int(result.status), "message": str(result.message)}


def joint_bounds(g, gr, b, br, weak, pure=None):
    if pure is None:
        pure = solve_bound(g, gr, b, br)
    mass, probability = pure["m"], float(pure["pi_group0"])
    tensor = certify(g, gr, b, br, mass, probability)
    strictly_inside_displacement_cap(mass, probability)
    lower = tensor["lower"]
    pure_risks = signed_risks(g, gr, b, br, mass, weak)
    open_status = openness(mass, probability, pure_risks, tensor["upper"])
    risks, method, solver = pure_risks, "pure_tensor_qp", None
    if not admissible_risks(pure_risks, open_status):
        mass, probability, solver = constrained_candidate(g, gr, b, br, weak, pure)
        risks = signed_risks(g, gr, b, br, mass, weak)
        tensor = certify(g, gr, b, br, mass, probability)
        strictly_inside_displacement_cap(mass, probability)
        lower = max(lower, tensor["lower"])
        method = "joint_signed_slsqp"
    open_status = openness(mass, probability, risks, tensor["upper"])
    # A zero mass or group probability belongs to the closed optimization
    # domain. For any t>0 blend the witness with p=(1/2,1/2), m_i=CAP/4.
    # The blend is strictly interior, and continuity with strict risk margin
    # proves its joint membership for all sufficiently small t. The reported
    # closed-witness objective upper bounds the infimum on that open domain.
    upper = tensor["upper"] if admissible_risks(risks, open_status) else None
    require(upper is None or upper >= lower, "Invalid relaxed lower and joint feasible upper interval")
    return {
        "pure": {"m": pure["m"], "pi_group0": pure["pi_group0"], "signed_weak_risk": pure_risks},
        "witness": {"m": list(map(float, mass)), "pi_group0": probability,
                    "signed_weak_risk": risks, "tensor_upper": tensor["upper"], "open_density": open_status},
        "method": method,
        "solver": solver,
        "lower": lower,
        "upper": upper,
        "width": None if upper is None else rounded_bound(Fraction(upper) - Fraction(lower), True),
        "status": ("pass" if upper is not None and upper < 0
                   else "hold_no_certified_joint_improvement"),
    }


def known_answers():
    """Exercise all legal branches and check independently simple known values."""
    fixtures = (
        ("unconstrained_joint_pass", [.1, .16, .11, .2], [0, 2], "pure_tensor_qp", "pass"),
        ("constrained_joint_pass", [.35, .1, .8, .75], [0], "joint_signed_slsqp", "pass"),
        ("no_witness_holds", [.65, .1, .65, .1], [0, 2], "joint_signed_slsqp",
         "hold_no_certified_joint_improvement"),
        ("zero_tensor_holds", [0., 0., 0., 0.], [0, 2], "pure_tensor_qp",
         "hold_no_certified_joint_improvement"),
    )
    answers = {}
    for name, labels, weak, method, status in fixtures:
        g = np.eye(4)
        b = np.asarray(labels)
        result = joint_bounds(g, np.zeros_like(g), b, np.zeros_like(b), weak)
        require(result["method"] == method and result["status"] == status, f"Failed branch fixture {name}")
        answers[name] = {key: result[key] for key in ("method", "status", "lower", "upper")}
        answers[name]["signed_weak_risk"] = result["witness"]["signed_weak_risk"]
        answers[name]["open_density"] = result["witness"]["open_density"]

    pure = -sum(x*x for x in (Fraction(v) for v in fixtures[0][1]))
    interior = answers["unconstrained_joint_pass"]
    require(Fraction(interior["lower"]) <= pure <= Fraction(interior["upper"]), "Interior exact QP escaped")
    # With G=I, the first weak mass must be >=(.35)*(1-.01).
    # The second group's two masses saturate at the same cap when p is minimal,
    # while the second mass in the first group attains b[1]. The objective
    # increases for larger first-group probability or first-axis mass here.
    b = tuple(Fraction(v) for v in fixtures[1][1])
    required = Fraction(99, 100) * b[0]
    vertex = [required, b[1], CAP - required, CAP - required]
    active = sum(x*x - 2*y*x for x, y in zip(vertex, b, strict=True))
    constrained = answers["constrained_joint_pass"]
    require(Fraction(constrained["lower"]) <= active <= Fraction(constrained["upper"]),
            "Analytic fixed-cap weak-active result escaped")
    require(answers["no_witness_holds"]["upper"] is None, "Invalid upper for unresolved synthetic input")
    require(answers["zero_tensor_holds"]["upper"] == 0.0,
            "A zero Gauss-relative complete tensor difference escaped the strict gate")
    answers["unconstrained_joint_pass"]["analytic_delta"] = float(pure)
    answers["constrained_joint_pass"]["analytic_delta"] = float(active)
    return answers
