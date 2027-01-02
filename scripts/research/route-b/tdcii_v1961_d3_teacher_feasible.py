"""Bind teacher joint feasibility to a single, already authorized physical role."""

from pathlib import Path

from tdcii_v1961_d3_followup_feasible import FLOOR, RISK_LIMIT, ROLES, WEAK_COUNT, digest, read, require


ROOT = Path("results/research/route-b/v1961-d3-teacher")
PROTOCOL = Path("configs/research/route-b/v1961-d3-teacher/protocol.json")
PROTOCOL_SHA = "48c2af725609fb916e9df947f7f4e23dda65cc73fd405190ce8cfede45da77c2"
OLD_FRAME = Path("results/research/route-b/v193-step064/frames.npz")
INPUT = "tdcii-v1961-d3-teacher-feasible-input-v1"
RESULT = "tdcii-v1961-d3-teacher-feasible-v1"
INDEPENDENT = "tdcii-v1961-d3-teacher-feasible-independent-v1"
TOKEN = "tdcii-v1961-d3-teacher-feasible-token-v1"
LABELS = "tdcii-v1961-d3-teacher-labels-v1"
COUNT = 16
AXES = 256
SHARED_NORM_LIMITS = {"arithmetic": 4e-11, "whitening": 2e-11, "source": 4e-11, "total": 1e-10}


def role_dir(role):
    require(role in ROLES, "Invalid or sealed teacher role")
    return ROOT / "cohort" / role


def bind_path(path, wanted, message):
    require(Path(path).resolve() == wanted.resolve(), message)
    return wanted


def role_inputs(manifest_path):
    manifest = read(manifest_path)
    role = manifest["role"]
    directory = role_dir(role)
    if role == "independent_retest":
        lock = ROOT / "selection-lock.json"
        require(lock.is_file(), "Independent retest has no qualified teacher selection lock")
        authorize(role, read(lock), PROTOCOL_SHA)
    bind_path(manifest_path, directory / "feasible-input.json", "Cross-role feasibility input")
    require(manifest["schema"] == INPUT and manifest["weak_count"] == WEAK_COUNT
            and manifest["risk_limit"] == float(RISK_LIMIT), "Different frozen joint teacher limits")
    auth_by_role = {"fit": PROTOCOL, "selection": PROTOCOL,
                    "independent_retest": ROOT / "selection-lock.json"}
    paths = {}
    for key, wanted in (("protocol", PROTOCOL), ("registry", directory / "registry.json"),
                        ("formal_axis_audit", directory / "axes" / "formal-axis-audit.json"),
                        ("isolation", directory / "isolation.json"), ("authorization", auth_by_role[role])):
        current = bind_path(manifest[f"{key}_path"], wanted, f"Wrong {key} path for {role}")
        require(digest(current) == manifest[f"{key}_sha256"], f"Changed {role} {key}")
        paths[key] = current
    protocol, registry, axes, isolation = (read(paths[key]) for key in (
        "protocol", "registry", "formal_axis_audit", "isolation",
    ))
    protocol_sha = manifest["protocol_sha256"]
    registry_sha = manifest["registry_sha256"]
    frames_sha = digest(OLD_FRAME)
    require(protocol_sha == PROTOCOL_SHA
            and frames_sha == protocol["input_sha256"][str(OLD_FRAME)],
            "Unfrozen protocol or axes")
    require(registry["role"] == isolation["role"] == role and isolation["passed"]
            and protocol_sha == registry["protocol_sha256"] == isolation["protocol_sha256"]
            == axes["protocol_sha256"] and isolation["registry_sha256"] == axes["registry_sha256"] == registry_sha,
            "Role isolation uses a different frozen manifest")
    held = isolation["held"]
    require(all(protocol["held"].values()) and held["old_retained_flows_unchanged"]
            and held["new_roles_not_promoted_to_held_physical_confirmation"]
            and not held["held_out_physical_confirmation_opened"]
            and all(held["legacy_sampling"].get(key, False)
                    for key in ("LC5.9_formal_paused", "P6.6.6_original_paused")),
            "Role isolation receipt opened a retained stream")
    require(axes["formal_axis_condition_passed"] and axes["terminal_centers"] == COUNT
            and axes["axes_passed"] == COUNT * AXES and not axes["any_held_prior_stream_opened"]
            and axes["original_sha256_failure_preserved"] and axes["limits"] == SHARED_NORM_LIMITS,
            "Incomplete original numerical chart or changed intervals")
    reread_path = directory / "axes" / "independent-bounds.json"
    numerical_reread = read(reread_path)
    require(numerical_reread["exact_rational_replay_passed"]
            and numerical_reread["n_centers"] == COUNT and numerical_reread["n_axes"] == COUNT * AXES
            and numerical_reread["formal_axis_audit_sha256"] == manifest["formal_axis_audit_sha256"]
            and numerical_reread["protocol_sha256"] == protocol_sha and numerical_reread["role"] == role
            and digest(reread_path) == manifest["independent_axis_audit_sha256"],
            "Original all-axis independent numerical reread is missing")
    numerical = protocol["numerical"]
    require(all(numerical[key] == lim for key, lim in SHARED_NORM_LIMITS.items()),
            "Teacher numerical budgets differ from the original chart")
    limits = protocol["joint_feasibility"]
    require(limits["weak_count"] == WEAK_COUNT and limits["risk_limit"] == float(RISK_LIMIT)
            and limits["denominator_floor"] == float(FLOOR) and limits["strictly_negative_tensor_upper"],
            "Teacher weak-risk admissibility limits differ")
    require(protocol["model"]["axes_per_group"] == 128 and protocol["model"]["delta_cap"] == .97
            and protocol["model"]["lambda"] == .50 and protocol["model"]["dimension"] == 4740,
            "Changed teacher density, axis count or chart dimension")
    records, rows = registry["centers"], manifest["centers"]
    identifiers = [row["id"] for row in rows]
    require(len(records) == len(identifiers) == len(set(identifiers)) == COUNT
            and identifiers == [row["id"] for row in records] and set(identifiers) == set(axes["centers"]),
            "Teacher role has an incomplete set of distinct centers")
    for row, record in zip(rows, records, strict=True):
        name = row["id"]
        axis_path = bind_path(row["axis_path"], directory / "axes" / f"{name}-axes.npz", "Foreign axis input")
        receipt_path = axis_path.with_suffix(".json")
        closed, signed = read(receipt_path), axes["centers"][name]
        require(row["role"] == record["role"] == closed["center"]["role"] == signed["role"] == role
                and row["layer"] == record["layer"] == signed["layer"] and closed["center"] == record
                and closed["axes_passed"] == signed["axes_passed"] == AXES
                and closed["protocol_sha256"] == protocol_sha and closed["registry_sha256"] == registry_sha
                and closed["frames_sha256"] == frames_sha
                and closed["axes_payload_sha256"] == protocol["chart"]["axes_payload_sha256"]
                and row["axis_sha256"] == closed["payload_sha256"] == signed["axis_file_sha256"] == digest(axis_path)
                and signed["axis_receipt_sha256"] == digest(receipt_path),
                f"No full original chart receipt for {name}")
    return role, rows


def authorize(role, receipt, protocol_sha):
    if role != "independent_retest":
        return
    fit_path = ROOT / "fit.json"
    require(fit_path.is_file(), "Teacher fit must be immutable before later roles")
    fit = read(fit_path)
    require(fit["schema"] == "tdcii-v1961-d3-teacher-fit-v1" and fit["role"] == "fit"
            and fit["protocol_sha256"] == protocol_sha,
            "Teacher fit must be immutable before later roles")
    selection = ROOT / "selection.json"
    selected = read(selection)
    summary = selected["summary"]
    candidate = receipt["locked_candidate"]
    require(receipt["schema"] == "tdcii-v1961-d3-teacher-selection-lock-v1"
            and receipt["fit_sha256"] == digest(fit_path)
            and receipt["selection_sha256"] == digest(selection)
            and receipt["model_states"] == fit["model_states"] and receipt["candidate_passed_both_seeds"]
            and candidate in ("combined", "mass", "bilateral") and summary[candidate]["passed"]
            and selected["role"] == "selection" and selected["protocol_sha256"] == protocol_sha
            and selected["locked_candidate"] == candidate and selected["passed"] is True,
            "Retest requires a qualified immutable teacher selection")


def frozen_fit_mask():
    """Load the verified fit mask from the summary receipt only."""
    directory = role_dir("fit")
    verified = read(directory / "joint-feasible-token.json")
    require(verified["schema"] == TOKEN and verified["role"] == "fit" and verified["fully_passed"]
            and verified["passed_centers"] == verified["verified_centers"] == COUNT
            and verified["input_sha256"] == digest(directory / "feasible-input.json")
            and verified["result_sha256"] == digest(directory / "joint-feasible.json")
            and verified["independent_sha256"] == digest(directory / "joint-feasible-independent.json")
            and verified["fit_labels_sha256"] == digest(directory / "teacher-labels.json"),
            "No independently signed fit-only weak mask")
    weak = verified["weak_axes"]
    require(len(weak) == len(set(weak)) == WEAK_COUNT and all(0 <= i < AXES for i in weak),
            "Malformed signed weak mask")
    return weak
