#!/usr/bin/env python3
"""Audit a frozen D3 role split from actual development-only G/P artifacts."""
import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime
from hashlib import file_digest, sha256
import json
from pathlib import Path
import runpy

import numpy as np

from tdcii_v193_step062_gaussian import DenseGaussian

RESULTS = Path("results/research/route-b")
CONFIG = Path("configs/research/route-b")
SCRIPTS = Path("scripts/research/route-b")
OLD_RUNNER = CONFIG / "v193-step065a/protocol.json"
OLD_MODEL = CONFIG / "v193-step064/protocol.json"
FRAMES = RESULTS / "v193-step064/frames.npz"
GENERATOR = SCRIPTS / "run-tdcii-v1961-d3-cohort.py"
STATIONARY_BUILD = SCRIPTS / "audit-tdcii-v193-step065a-cholesky-rounding.py"
OLD_CHECK = SCRIPTS / "audit-tdcii-v1961-d2-round7-d3.py"
OLD_ROLE_CONFIG = CONFIG / "v1961-d2-round7/d3/protocol.json"
OLD_ROLE_INVENTORY = RESULTS / "v1961-d2-round7/d3/role-inventory.json"
OLD_OBSERVATIONS = RESULTS / "v193-step065a/development-a"
D2_CONFIRMATION = RESULTS / "v1961-d2-independent-confirmation/closeout.json"
NUMERICAL_HANDOFF = RESULTS / "v195-step065a-a800-handoff/final/numerical-handoff.json"
ROLES = ("fit", "selection", "independent_retest")
LATENT_FIELDS = {
    "random_phase": "phase_sha256",
    "stationary": "stationary_innovations_sha256",
    "matched_foreground": "matched_gaussian_coefficient_sha256",
}
RESERVED = ("development_b", "confirmation_a", "confirmation_b")
LEGACY = {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True}
STATIC_SHARING = ("catalogue_response", "window", "model_coordinates")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def array_sha(data):
    return sha256(np.ascontiguousarray(data, dtype="<f8")).hexdigest()


def value_sha(data):
    # Check numeric duplicates even if the supplied signed-zero bytes differ.
    x = np.array(data, dtype="<f8", order="C", copy=True)
    x[x == 0] = 0.
    return array_sha(x)


def uint32(value):
    return type(value) is int and 0 <= value < 2**32


def require_fingerprint(value, description):
    require(isinstance(value, str) and len(value) == 64 and
            all(c in "0123456789abcdef" for c in value), f"Invalid {description}")


def check_plan_roots(role_roots, root_roles, old):
    opts = old["physical_runner"]
    training = read(OLD_MODEL)["training"]
    historical_model_roots = {training["center_root"], training["data_root"], *training["seeds"]}
    reserved_roots = set(opts["stream_roots"].values()) | {opts["tail_projection_root"]} | historical_model_roots
    require(tuple(sorted(role_roots)) == tuple(sorted(ROLES)), "Missing D3 role namespace")
    roots = tuple(role_roots.values())
    require(all(uint32(x) for x in roots) and len(roots) == len(set(roots))
            and not reserved_roots.intersection(roots), "D3 roots collide with prior/held namespaces")
    expected = {k: opts["root_roles"][k] for k in LATENT_FIELDS}
    require({k: root_roles[k] for k in LATENT_FIELDS} == expected,
            "Changed registered physical random-draw roles")


def draw_rng(key):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(key)))


def latent_block(root, roles, ordinal, first, stop, dimension, source_count):
    """Replay just the random variates, never call an observation/model generator."""
    keys = {name: [(root, roles[name], ordinal, i) for i in range(first, stop)] for name in LATENT_FIELDS}
    value = {
        "random_phase": np.column_stack([
            draw_rng(k).uniform(0., 2 * np.pi, source_count) for k in keys["random_phase"]
        ]),
        "stationary": np.column_stack([
            draw_rng(k).standard_normal(dimension) for k in keys["stationary"]
        ]),
        "matched_foreground": np.stack([
            draw_rng(k).standard_normal((2, source_count)) for k in keys["matched_foreground"]
        ], axis=-1) / np.sqrt(2.),
    }
    block = {field: array_sha(value[name]) for name, field in LATENT_FIELDS.items()}
    draws = [{
        "index": i,
        "keys": {name: list(keys[name][j]) for name in LATENT_FIELDS},
        "latent": {name: array_sha(value[name][..., j]) for name in LATENT_FIELDS},
    } for j, i in enumerate(range(first, stop))]
    return block, draws


def check_record_draws(packet, raw, *, root, root_roles, ordinal, draws_per_center,
                       dimension, source_count, block_size):
    require(raw.shape == (2, draws_per_center, dimension) and raw.dtype == np.float64
            and np.isfinite(raw).all(), "Invalid raw G/P witness")
    require(packet["raw_GP_sha256"] == array_sha(raw.transpose(0, 2, 1)),
            "Raw G/P witness differs from its receipt")
    blocks = packet["draw_blocks"]
    want = [(first, min(first + block_size, draws_per_center))
            for first in range(0, draws_per_center, block_size)]
    require(len(blocks) == len(want), "Wrong complete draw-block denominator")
    decoded = []
    for (first, stop), record in zip(want, blocks, strict=True):
        require((record["draw_index_first"], record["draw_index_stop"]) == (first, stop)
                and record["ordinal"] == ordinal and record["source_count"] == source_count,
                "Wrong block lineage or draw boundaries")
        require(array_sha(raw[:, first:stop].transpose(0, 2, 1)) == record["raw_pair_sha256"],
                "G/P pair block differs from raw witness")
        expected, draws = latent_block(root, root_roles, ordinal, first, stop, dimension, source_count)
        require(all(record[name] == pin for name, pin in expected.items()),
                "Phase, instrument or matched-G block differs from independent random-key replay")
        for draw in draws:
            index = draw["index"]
            draw["observations"] = {
                "G": value_sha(raw[0, index]),
                "P": value_sha(raw[1, index]),
                "paired": value_sha(raw[:, index]),
            }
        decoded.extend(draws)
    return decoded


def disjoint_keyset(centers):
    # Store actual variate fingerprints as well as namespace keys. A different
    # root alone cannot certify independence if observations were replayed.
    seen = {k: set() for k in ("center_id", "theta", "random_key", "stationary",
                              "random_phase", "matched_foreground", "observation", "paired")}
    for row in centers:
        for name, key in (("center_id", row["id"]), ("theta", row["theta_sha256"])):
            require(key not in seen[name], f"Duplicate {name}")
            seen[name].add(key)
        for draw in row["draws"]:
            for key in draw["keys"].values():
                key = tuple(key)
                require(key not in seen["random_key"], "Duplicate draw key")
                seen["random_key"].add(key)
            for name, key in draw["latent"].items():
                require(key not in seen[name], f"Duplicate {name} realization")
                seen[name].add(key)
            obs = draw["observations"]
            for name in ("G", "P"):
                key = obs[name]
                require(key not in seen["observation"], "Duplicate observation across laws or roles")
                seen["observation"].add(key)
            require(obs["paired"] not in seen["paired"], "Duplicate paired observation")
            seen["paired"].add(obs["paired"])
    return {k: len(v) for k, v in seen.items()}


def check_archive(old):
    preflight = runpy.run_path(str(OLD_CHECK))
    manifest = preflight["inventory"](read(OLD_ROLE_CONFIG), old)
    require(manifest == read(OLD_ROLE_INVENTORY), "Opened A differs from original isolated inventory")
    counters = preflight["check_manifest"](manifest, allow_pending=True, allow_synthetic=False)
    require(counters["counts"]["center"] == 52 and counters["counts"]["pair"] == 832
            and counters["counts"]["random_key"] == 2496, "Wrong opened A denominator")
    opts = old["physical_runner"]
    rows = []
    for ordinal, archived in enumerate(manifest["centers"]):
        stem = OLD_OBSERVATIONS / f"center-{ordinal:03d}"
        path, witness = stem.with_suffix(".json"), stem.with_suffix(".npz")
        packet = read(path)
        with np.load(witness, allow_pickle=False) as arrays:
            raw = arrays["raw_GP"]
        theta = np.asarray(packet["center"]["theta"], dtype=float)
        require(np.isfinite(theta).all() and theta.shape == (10,)
                and array_sha(theta) == archived["theta"], "Wrong opened A parameter identity")
        decoded = check_record_draws(
            packet, raw, root=opts["stream_roots"]["development_a"], root_roles=opts["root_roles"],
            ordinal=ordinal, draws_per_center=opts["draws_per_center"],
            dimension=4740, source_count=218547, block_size=opts["draw_block_size"],
        )
        rows.append({"id": archived["id"], "theta_sha256": value_sha(theta), "draws": decoded})
    return rows, counters


def check_design(plan, registry, old):
    """Require the complete frozen factorial stratum/role design and first box draw."""
    role_roots = plan["role_roots"]
    root_roles = plan["root_roles"]
    check_plan_roots(role_roots, root_roles, old)
    require(root_roles["center"] == old["physical_runner"]["root_roles"]["center"],
            "Changed center namespace role")
    layers = old["center_layers"]
    boxes = {x["id"]: np.asarray(x["bounds"], dtype=float) for x in layers}
    require(len(boxes) == 13, "Wrong historical stratum definition")
    centers = registry["centers"]
    require(len(centers) == 39 and Counter((c["role"], c["layer"]) for c in centers)
            == Counter({(role, layer): 1 for role in ROLES for layer in boxes}),
            "Need one registered center from every stratum in each role")
    prior = np.asarray(old["prior_bounds"], dtype=float)
    old_model_theta = {value_sha(row["theta"]) for row in read(OLD_MODEL)["centers"]}

    def within(theta, box):
        return np.all((theta >= box[:, 0]) & (theta <= box[:, 1]))

    for ordinal, row in enumerate(centers):
        require(type(row["ordinal"]) is int and row["ordinal"] == ordinal
                and row["id"] == f"d3-{ordinal:03d}", "Wrong registered row identity")
        theta = np.asarray(row["theta"], dtype=float)
        layer = row["layer"]
        box = boxes[layer]
        require(theta.shape == (10,) and np.isfinite(theta).all() and within(theta, prior)
                and within(theta, box) and array_sha(theta) == row["theta_sha256"],
                "Unregistered parameter or out-of-domain center")
        require(value_sha(theta) not in old_model_theta, "Center repeats the prior 06.4 model registry")
        earlier = list(boxes.values())[:list(boxes).index(layer)]
        require(not any(within(theta, earlier_box) for earlier_box in earlier),
                "Center belongs to an earlier frozen stratum")
        center_key = [role_roots[row["role"]], root_roles["center"], ordinal]
        require(row["center_key"] == center_key, "Wrong center key")
        trials = row["box_draw_attempts"]
        require(type(trials) is int and 1 <= trials <= 1000, "Invalid preregistered draw attempts")
        rng = draw_rng(center_key)
        for attempt in range(1, trials + 1):
            reconstructed = rng.uniform(box[:, 0], box[:, 1])
            if not any(within(reconstructed, earlier_box) for earlier_box in earlier):
                break
        require(attempt == trials and not any(within(reconstructed, b) for b in earlier)
                and np.array_equal(theta, reconstructed),
                "Center does not match first accepted fixed key draw")
    return centers


def compare_packet_pairs(packet, decoded, raw):
    issued = packet["pairs"]
    require(len(issued) == len(decoded), "Wrong per-draw registration size")
    for row, expected in zip(issued, decoded, strict=True):
        index = expected["index"]
        pins = {label: array_sha(raw[law, index]) for law, label in enumerate(("G", "P"))}
        pins.update(pair=array_sha(raw[:, index]),
                    source_phase=expected["latent"]["random_phase"],
                    stationary_innovation=expected["latent"]["stationary"],
                    matched_gaussian=expected["latent"]["matched_foreground"])
        require(row["index"] == index and row["seed_keys"] == expected["keys"]
                and all(row[key] == fp for key, fp in pins.items()),
                "Per-draw role fingerprint differs from actual input")


def known_answers(new_rows, opened_rows):
    """Check the collider with altered copies of already verified witnesses."""
    first = next(row for row in new_rows if row["role"] == "fit")
    second = next(row for row in new_rows if row["role"] == "independent_retest")
    prior = opened_rows[0]

    def mutate(target, source, kind):
        if kind in ("id", "theta_sha256"):
            target[kind] = source[kind]
        elif kind in ("stationary", "random_phase", "matched_foreground"):
            target["draws"][0]["latent"][kind] = source["draws"][0]["latent"][kind]
        elif kind == "key":
            target["draws"][0]["keys"]["stationary"] = source["draws"][0]["keys"]["stationary"]
        elif kind == "G_from_P":
            target["draws"][0]["observations"]["G"] = source["draws"][0]["observations"]["P"]
        else:
            target["draws"][0]["observations"]["paired"] = source["draws"][0]["observations"]["paired"]

    cases = {}
    for name, host, kind in (
        ("duplicate_center", first, "id"),
        ("same_theta_old_A", prior, "theta_sha256"),
        ("phase_across_roles", first, "random_phase"),
        ("instrument_old_A", prior, "stationary"),
        ("matched_G_across_roles", first, "matched_foreground"),
        ("random_key_old_A", prior, "key"),
        ("observation_across_laws", first, "G_from_P"),
        ("paired_observation_old_A", prior, "paired"),
    ):
        target = deepcopy(second)
        mutate(target, host, kind)
        try:
            disjoint_keyset([prior, first, target])
        except ValueError as exc:
            cases[name] = str(exc)
        else:
            raise ValueError(f"Invalid fixture accepted: {name}")
    return cases


PLAN_SHA256 = "40138472fe861263fe28ef8dc5cdccac77d6e1a2162a635179dd4c54531cb500"
DEFAULT_PLAN = CONFIG / "v1961-d3-admission/protocol.json"
DEFAULT_RESULTS = RESULTS / "v1961-d3-admission"


def verify_protocol(path):
    require(digest(path) == PLAN_SHA256, "D3 isolation requires the original frozen scope")
    protocol = read(path)
    require(protocol["schema"] == "tdcii-v1961-d3-admission-v1"
            and protocol["scope"] == "d3_new_development_training_admission_only",
            "This auditor accepts only D3 development material")
    for name, pin in protocol["input_sha256"].items():
        require(digest(Path(name)) == pin, f"Frozen input changed: {name}")
    old = read(OLD_RUNNER)
    require(protocol["original_old_roots"] == old["physical_runner"]["stream_roots"]
            and protocol["sealed_streams"] == list(RESERVED), "Original retained-stream policy changed")
    require(protocol["held"] == {
        "physical_fit_started": False, "held_out_physical_confirmation_opened": False,
        "old_retained_flows_unchanged": True, "legacy_sampling": LEGACY,
        "new_roles_not_promoted_to_held_physical_confirmation": True,
    }, "Invalid training or retained-stream status")
    require(protocol["sharing"]["across_roles"] == list(STATIC_SHARING)
            and protocol["sharing"]["stochastic_exceptions"] == []
            and protocol["sharing"]["unit"] == "whole physical center", "Invalid allowed sharing")
    require(protocol["draws_per_center"] == 16 and protocol["draw_block_size"] == 8
            and protocol["total_centers"] == 39 and protocol["total_gp_pairs"] == 624
            and protocol["chart"]["real_dimension"] == 4740 and protocol["bank"]["sources"] == 218547,
            "Changed physical denominator")
    require(protocol["role_order"] == list(ROLES) and protocol["center_layers"] == old["center_layers"]
            and protocol["prior_bounds"] == old["prior_bounds"], "Changed physical strata or prior")
    d2 = read(D2_CONFIRMATION)
    handoff = read(NUMERICAL_HANDOFF)
    require(d2["confirmed"] and d2["confirmation_completed_once"] and d2["no_size_change"]
            and d2["no_candidate_change"] and not d2["new_physical_observations"]
            and handoff["numerical_handoff_issued"] and not handoff["formal_streams_opened"]
            and not handoff["held"]["original_sha256_gate_passed"], "D3 previous prerequisites not bound")
    return protocol, old


def check_registry(protocol, path, old):
    registry = read(path)
    require(registry["schema"] == "tdcii-v1961-d3-admission-registry-v1"
            and registry["protocol_sha256"] == PLAN_SHA256,
            "Role registry has a different identity or protocol")
    prereg = datetime.fromisoformat(protocol["freeze_utc"])
    registered = datetime.fromisoformat(registry["registration_utc"])
    require(prereg.tzinfo is not None and registered.tzinfo is not None and prereg <= registered,
            "Center registry is not subsequent to the protocol freeze")
    for field in ("role_roots", "sealed_streams", "draws_per_center", "draw_block_size", "held"):
        require(registry[field] == protocol[field], f"Registry changed frozen {field}")
    centers = check_design(protocol, registry, old)
    require([c["role"] for c in centers] == [role for role in ROLES for _ in range(13)]
            and [c["layer"] for c in centers] == [x["id"] for x in old["center_layers"]] * len(ROLES),
            "Changed role/stratum registration order")
    return centers


def check_witness_lineage(packet, center, witness, registry_pin, protocol):
    root = protocol["role_roots"][center["role"]]
    custody = packet["custody"]
    expected = {
        "protocol_sha256": PLAN_SHA256, "registry_sha256": registry_pin,
        "stream_root": root, "role": center["role"],
        "bank_manifest_sha256": protocol["bank"]["bank_manifest_sha256"],
        "axes_payload_sha256": protocol["chart"]["axes_payload_sha256"],
        "frames_sha256": protocol["input_sha256"][str(FRAMES)],
        "runner_sha256": digest(GENERATOR),
        "held": protocol["held"],
    }
    require(all(custody[key] == value for key, value in expected.items()),
            "Observation custody differs from frozen role, chart, bank or held policy")
    require(packet["center"] == center and packet["witness_file"] == witness.name,
            "Raw witness assigned to the wrong registered center")
    require_fingerprint(packet["witness_sha256"], "witness receipt fingerprint")


def stationary_realizations(protocol, center, packet, covariance_builder, draws):
    """Replay the shared ACC/OMS/SGWB noise draw before G/P foreground is added."""
    stationary, weights = covariance_builder(np.asarray(center["theta"], dtype=float),
                                             {"frequency_bins": protocol["chart"]["bins"]})
    require(array_sha(stationary) == packet["stationary_sha256"]
            and array_sha(weights) == packet["foreground_weights_sha256"],
            "Replayed stationary covariance or foreground weights differ from receipt")
    factor = DenseGaussian.factor(stationary)
    n = protocol["chart"]["real_dimension"]
    columns = np.column_stack([draw_rng(d["keys"]["stationary"]).standard_normal(n) for d in draws])
    realized = factor.unwhiten(columns)
    require(np.isfinite(realized).all(), "Replayed shared stationary realization is nonfinite")
    return [value_sha(realized[:, i]) for i in range(len(draws))]


def verify_new(protocol, rows, registry, generated_root):
    base = generated_root / "centers"
    require(base.is_dir() and not base.is_symlink(), "D3 receipt directory missing or aliased")
    require({p.name for p in base.iterdir()} == {r["id"] for r in rows},
            "Incomplete or extra registered D3 center products")
    registry_pin = digest(registry)
    bank = read(generated_root / "bank-recheck.json")
    require(bank["protocol_sha256"] == PLAN_SHA256
            and bank["bank_manifest_sha256"] == protocol["bank"]["bank_manifest_sha256"]
            and bank["fine_receipt_sha256"] == protocol["bank"]["fine_receipt_sha256"]
            and bank["verified_artifacts"] == 738 and bank["coefficient_batches"] == 720
            and bank["bands"] == 7 and not bank["historical_source_sha256_passed"],
            "Missing independently named rebuilt source custody")
    centers, products = [], {}
    realized = set()
    covariance_builder = runpy.run_path(str(STATIONARY_BUILD))["centered_stationary"]
    for center in rows:
        center_dir = base / center["id"]
        packet_path = center_dir / "receipt.json"
        witness = center_dir / "observations.npz"
        require(center_dir.is_dir() and not center_dir.is_symlink() and
                all(path.is_file() and not path.is_symlink() for path in (packet_path, witness)),
                "Missing observation receipt or witness, or unexpected alias")
        packet = read(packet_path)
        check_witness_lineage(packet, center, witness, registry_pin, protocol)
        witness_pin = digest(witness)
        require(witness_pin == packet["witness_sha256"], "Raw observation file differs from its custody receipt")
        with np.load(witness, allow_pickle=False) as arrays:
            raw = arrays["raw_GP"]
        draws = check_record_draws(
            packet, raw, root=protocol["role_roots"][center["role"]], root_roles=protocol["root_roles"],
            ordinal=center["ordinal"], draws_per_center=protocol["draws_per_center"],
            dimension=protocol["chart"]["real_dimension"], source_count=protocol["bank"]["sources"],
            block_size=protocol["draw_block_size"],
        )
        compare_packet_pairs(packet, draws, raw)
        require_fingerprint(packet["stationary_sha256"], "stationary covariance fingerprint")
        weights = np.asarray(packet["foreground_weights"], dtype=float)
        require(weights.shape == (7,) and np.isfinite(weights).all() and np.all(weights > 0)
                and array_sha(weights) == packet["foreground_weights_sha256"],
                "Foreground weights are missing or do not match receipt")
        for block in packet["draw_blocks"]:
            for field in ("foreground_action_relative", "stationary_action_relative"):
                require(0 <= block[field] <= protocol["numerical"]["total"],
                        f"Out-of-tolerance simulated covariance action: {field}")
        instrument = stationary_realizations(protocol, center, packet, covariance_builder, draws)
        require(len(set(instrument)) == len(instrument) and not realized.intersection(instrument),
                "Duplicate transformed stationary realization across registered roles")
        realized.update(instrument)
        centers.append({
            "id": center["id"], "role": center["role"], "layer": center["layer"],
            "theta_sha256": value_sha(center["theta"]), "draws": draws,
        })
        products[center["id"]] = {
            "receipt_sha256": digest(packet_path), "witness_sha256": witness_pin,
            "raw_GP_sha256": packet["raw_GP_sha256"],
            "stationary_sha256": packet["stationary_sha256"],
            "foreground_weights_sha256": packet["foreground_weights_sha256"],
            "shared_transformed_stationary_sha256_by_draw": instrument,
        }
    require(len(realized) == protocol["total_gp_pairs"], "Incomplete transformed stationary fingerprint panel")
    return centers, products


def verify(path, registry, generated_root):
    protocol, old = verify_protocol(path)
    freeze_path = generated_root / "freeze.sha256"
    expected_lock = {str(DEFAULT_PLAN): PLAN_SHA256, str(GENERATOR): digest(GENERATOR)}
    lock = [line.split(maxsplit=1) for line in freeze_path.read_text().splitlines()]
    require(len(lock) == len(expected_lock) and {name.strip(): pin for pin, name in lock} == expected_lock,
            "Different observation generation freeze lock")
    registered = check_registry(protocol, registry, old)
    opened, old_preflight = check_archive(old)
    rows, products = verify_new(protocol, registered, registry, generated_root)
    new_count = disjoint_keyset(rows)
    old_count = disjoint_keyset(opened)
    combined = disjoint_keyset(opened + rows)
    require(combined == {key: new_count[key] + old_count[key] for key in combined},
            "Detected reused opened or cross-role identity")
    require(new_count == {
        "center_id": 39, "theta": 39, "random_key": 1872, "stationary": 624,
        "random_phase": 624, "matched_foreground": 624, "observation": 1248, "paired": 624,
    }, "Wrong observed D3 denominator")
    tests = known_answers(rows, opened)
    case_roots = dict(protocol["role_roots"], selection=old["physical_runner"]["stream_roots"]["development_b"])
    try:
        check_plan_roots(case_roots, protocol["root_roles"], old)
    except ValueError as exc:
        tests["held_namespace"] = str(exc)
    else:
        raise ValueError("Synthetic test accepted a protected namespace")
    by_role = {role: {"centers": 13, "pairs": 208, "observations": 416,
                      "strata": dict(Counter(row["layer"] for row in rows if row["role"] == role))}
               for role in ROLES}
    return {
        "schema": "tdcii-v1961-d3-formal-isolation-v1",
        "protocol_sha256": PLAN_SHA256,
        "registry_sha256": digest(registry),
        "generator_freeze_sha256": digest(freeze_path),
        "auditor_sha256": digest(Path(__file__)),
        "observation_generator_sha256": digest(GENERATOR),
        "bank_recheck_sha256": digest(generated_root / "bank-recheck.json"),
        "bank_and_chart": {**protocol["bank"], **protocol["chart"]},
        "source_inputs": {
            "opened_A_role_inventory_sha256": digest(OLD_ROLE_INVENTORY),
            "historical_open_versus_held_roots_sha256": digest(OLD_RUNNER),
            "synthetic_confirmation_sha256": digest(D2_CONFIRMATION),
            "full_numerical_handoff_sha256": digest(NUMERICAL_HANDOFF),
        },
        "observed_role_denominators": by_role,
        "new_cohorts": new_count,
        "opened_A_compared": old_count,
        "opened_A_preflight_counts": old_preflight["counts"],
        "supplemental_064_registry": {
            "protocol_sha256": digest(OLD_MODEL),
            "parameters_checked": len(read(OLD_MODEL)["centers"]),
            "distinct_registered_center_and_data_roots": True,
            "prior_raw_observation_payloads_replayed": False,
        },
        "combined_identity_counts": combined,
        "identity_duplicates": 0,
        "source_phase_realization_duplicates": 0,
        "stationary_innovation_duplicates": 0,
        "shared_transformed_stationary": {
            "checked_new_GP_pairs": len({fp for c in products.values()
                                        for fp in c["shared_transformed_stationary_sha256_by_draw"]}),
            "duplicates": 0,
            "scope": "Joint ACC/OMS/SGWB draw common to G/P; actual new-role covariances match the "
                     "simulation receipt before deterministic positive-diagonal Cholesky replay.",
            "historical_A_comparison": "Exact archived innovations and observations were checked. "
                                      "Only the new roles' transformed stationary components were replayed.",
        },
        "matched_gaussian_realization_duplicates": 0,
        "parameter_duplicates": 0,
        "raw_observation_duplicates": 0,
        "identity_interpretation": "PCG64 raw variates independently reconstructed from allowed keys and "
                                   "verified against signed block and per-draw fingerprints. Raw G/P, "
                                   "paired observations and theta checked by actual bytes, including "
                                   "canonical signed zero for cross-cohort comparisons.",
        "allowed_sharing": protocol["sharing"],
        "negative_fixture_errors": tests,
        "centers": products,
        "formal_fit_selection_and_independent_retest_isolation": True,
        "physical_fit_started": False,
        "opens_held_streams": False,
        "original_sealed_streams": list(RESERVED),
        "held": protocol["held"],
        "axis_certification": "separate D3 admission gate",
        "authorizes_model_fitting_alone": False,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--protocol", type=Path, default=DEFAULT_PLAN)
    cli.add_argument("--registry", type=Path, default=DEFAULT_RESULTS / "registry.json")
    cli.add_argument("--generated-root", type=Path, default=DEFAULT_RESULTS)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    report = verify(args.protocol, args.registry, args.generated_root)
    with args.out.open("x") as out:
        json.dump(report, out, indent=2, sort_keys=True, allow_nan=False)
        out.write("\n")
    print(f"D3 isolation PASS: {report['new_cohorts']['center_id']} centers, "
          f"{report['new_cohorts']['paired']} pairs, no duplicate identities")


if __name__ == "__main__":
    main()
