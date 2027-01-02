"""Register and simulate the new D3 pre-fit cohorts on the rebuilt source library."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np

from tdcii_v193_step062_gaussian import DenseGaussian
from tdcii_v193_step065_physical import array_sha, digest, read, require, rng, walk_sources

CONFIG = Path("configs/research/route-b")
RESULT = Path("results/research/route-b")
SCRIPTS = Path("scripts/research/route-b")
PLAN = CONFIG / "v1961-d3-admission/protocol.json"
DEFAULT = RESULT / "v1961-d3-admission"
PIN = "40138472fe861263fe28ef8dc5cdccac77d6e1a2162a635179dd4c54531cb500"
OLD_PROTOCOL = CONFIG / "v193-step065a/protocol.json"
TRAIN_PROTOCOL = CONFIG / "v193-step064/protocol.json"
OLD_INDEX = RESULT / "v193-step065a/development-a-registry.json"
HANDOFF = RESULT / "v195-step065a-a800-handoff/final/numerical-handoff.json"
D2 = RESULT / "v1961-d2-independent-confirmation/closeout.json"
FRAMES = RESULT / "v193-step064/frames.npz"
CUSTODY = RESULT / "v193-step065a-development-reference/bank-custody.json"
N = 4740
ROLES = ("fit", "selection", "independent_retest")
STOCHASTIC = ("random_phase", "stationary", "matched_foreground")


def write(path, content):
    with NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as dst:
        name = Path(dst.name)
        dst.write((json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False)+"\n").encode())
        dst.flush()
        os.fsync(dst.fileno())
    try:
        os.link(name, path)
    finally:
        name.unlink()


def verify_plan(path):
    require(digest(path) == PIN, "Wrong D3 protocol fingerprint")
    plan, origin = read(path), read(OLD_PROTOCOL)
    for name, expected in plan["input_sha256"].items():
        require(digest(name) == expected, f"D3 frozen input differs: {name}")
    require(plan["schema"] == "tdcii-v1961-d3-admission-v1" and
            plan["scope"] == "d3_new_development_training_admission_only" and
            not plan["held"]["physical_fit_started"] and not plan["held"]["held_out_physical_confirmation_opened"]
            and plan["held"]["legacy_sampling"] == origin["legacy_sampling"] and
            plan["sealed_streams"] == ["development_b", "confirmation_a", "confirmation_b"], "Invalid scope")
    require(read(D2)["confirmed"] and read(D2)["d3"]["satisfied"] == 2 and
            read(HANDOFF)["numerical_handoff_issued"], "Missing two prior admission receipts")
    require(plan["chart"]["real_dimension"] == N and plan["center_layers"] == origin["center_layers"] and
            plan["prior_bounds"] == origin["prior_bounds"] and tuple(plan["role_order"]) == ROLES and
            len(plan["center_layers"]) == 13 and plan["centers_per_role_per_layer"] == 1 and
            plan["total_gp_pairs"] == 624 and plan["draw_block_size"] == 8, "Changed admission experiment")
    roots = set(plan["role_roots"].values())
    old_roots = origin["physical_runner"]["stream_roots"]
    require(plan["original_old_roots"] == old_roots and len(roots) == 3 and
            not roots & (set(old_roots.values()) | {origin["physical_runner"]["tail_projection_root"]}) and
            all(n == origin["physical_runner"]["root_roles"][k] for k,n in plan["root_roles"].items()),
            "Old or held stream root reused")
    return plan


def match(theta, limits):
    return bool(np.all((theta >= limits[:, 0]) & (theta <= limits[:, 1])))


def register(plan):
    layers = plan["center_layers"]
    prior = np.asarray(plan["prior_bounds"])
    bounds = [np.asarray(row["bounds"]) for row in layers]
    require(all(np.all((b[:, 0] >= prior[:, 0]) & (b[:, 1] <= prior[:, 1]) & (b[:, 0] <= b[:, 1]))
                for b in bounds), "Stratum outside original prior")
    exclusions = {array_sha(np.asarray(x["theta"])+0.) for source in (OLD_INDEX, TRAIN_PROTOCOL)
                  for x in read(source)["centers"]}
    used = set(exclusions)
    rows = []
    for role in ROLES:
        root = plan["role_roots"][role]
        for layer_position, spec in enumerate(layers):
            ordinal = len(rows)
            key = [root, plan["root_roles"]["center"], ordinal]
            g = rng(*key)
            box = bounds[layer_position]
            for attempt in range(1, 1001):
                theta = g.uniform(box[:, 0], box[:, 1])
                if not any(match(theta, earlier) for earlier in bounds[:layer_position]):
                    break
            else:
                raise ValueError(f"No center in registered layer: {spec['id']}")
            identity = array_sha(theta + 0.)
            require(identity not in used and match(theta, box), "Repeated or invalid new physical center")
            used.add(identity)
            rows.append(dict(id=f"d3-{ordinal:03d}", ordinal=ordinal, role=role, layer=spec["id"],
                             theta=theta.tolist(), theta_sha256=array_sha(theta),
                             box_draw_attempts=attempt, center_key=key))
    require(len(rows) == plan["total_centers"] == 39, "Incomplete new center registry")
    return dict(schema="tdcii-v1961-d3-admission-registry-v1", protocol_sha256=PIN, centers=rows,
                role_roots=plan["role_roots"], draws_per_center=plan["draws_per_center"],
                draw_block_size=plan["draw_block_size"], sealed_streams=plan["sealed_streams"],
                held=plan["held"], registration_utc=datetime.now(timezone.utc).isoformat())


def bank_check(path, plan):
    receipt = read(CUSTODY)
    require(receipt["primary_and_backup_verified"] and receipt["files"] == len(receipt["artifacts"]) == 738
            and digest(path/"source-bank.json") == plan["bank"]["bank_manifest_sha256"]
            and digest(path/"fine/receipt.json") == plan["bank"]["fine_receipt_sha256"], "Wrong rebuilt bank")
    start = perf_counter()
    for row in receipt["artifacts"]:
        file = path / row["file"]
        require(file.is_file() and not file.is_symlink() and file.stat().st_size == row["bytes"] and
                digest(file) == row["sha256"], f"Missing or altered rebuilt bank file: {row['file']}")
    return dict(schema="tdcii-v1961-d3-admission-bank-recheck-v1", protocol_sha256=PIN,
                archived_custody_sha256=digest(CUSTODY), bank_manifest_sha256=digest(path/"source-bank.json"),
                fine_receipt_sha256=digest(path/"fine/receipt.json"), verified_artifacts=738,
                coefficient_batches=720, bands=7, historical_source_sha256_passed=False,
                wall_seconds=perf_counter()-start)


def physical_inputs(path, plan):
    manifest = read(path/"source-bank.json")
    require(digest(path/"source-bank.json") == plan["bank"]["bank_manifest_sha256"] and
            manifest["source_count"] == plan["bank"]["sources"] and manifest["matrix_dimension"] == N and
            manifest["frequency_bins"] == plan["chart"]["bins"] and
            manifest["phase_epoch_tcb_s"] == plan["chart"]["phase_epoch_tcb_s"] and
            len(manifest["coefficient_files"]) == plan["bank"]["batches"], "Wrong source bank chart")
    ids = manifest["source_ids_file"]
    require(digest(path/ids["file"]) == ids["sha256"], "Wrong original source roster")
    roster = np.load(path/ids["file"], allow_pickle=False)
    require(array_sha(roster, "<i8") == manifest["source_ids_sha256"] and len(np.unique(roster)) == len(roster),
            "Wrong coherent source enumeration")
    covariance = runpy.run_path(str(SCRIPTS/"audit-tdcii-v193-step065a-cholesky-rounding.py"))
    planes = [np.load(path/x["file"], mmap_mode="r", allow_pickle=False) for x in manifest["moments"]]
    with np.load(FRAMES, allow_pickle=False) as f:
        axes = f[plan["chart"]["axes_key"]]
    require(axes.shape == (2, 128, N) and array_sha(axes) == plan["chart"]["axes_payload_sha256"],
            "Changed inherited observation axes")
    context = SimpleNamespace(source_dir=path, source=manifest, roster=roster, cache=None)
    return context, covariance["centered_stationary"], planes


def random_block(plan, row, start, stop, source_count):
    root, ordinal = plan["role_roots"][row["role"]], row["ordinal"]
    keys = {name: [[root, plan["root_roles"][name], ordinal, i] for i in range(start, stop)]
            for name in STOCHASTIC}
    phase = np.column_stack([rng(*k).uniform(0., 2*np.pi, source_count) for k in keys["random_phase"]])
    common = np.column_stack([rng(*k).standard_normal(N) for k in keys["stationary"]])
    matched = np.stack([rng(*k).standard_normal((2,source_count)) for k in keys["matched_foreground"]],
                       axis=-1)/np.sqrt(2.)
    return keys, phase, common, matched


def draw_observations(plan, row, physical):
    catalog, stationary_builder, planes = physical
    begin, start_cpu = perf_counter(), process_time()
    stationary, weights = stationary_builder(np.asarray(row["theta"]), catalog.source)
    f = DenseGaussian.factor(stationary)
    result, blocks, pairs = [], [], []
    probe = np.sin(np.arange(2*N,dtype=float)).reshape(N,2)
    action_expected = np.zeros_like(probe)
    for w, plane in zip(weights, planes, strict=True):
        action_expected += w * (plane @ probe)
    stationary_cert = np.linalg.norm(f.matvec(probe)-stationary@probe) / np.linalg.norm(stationary@probe)
    for start in range(0, plan["draws_per_center"], plan["draw_block_size"]):
        stop = min(start + plan["draw_block_size"], plan["draws_per_center"])
        keys, phase, common, match_draw = random_block(plan, row, start, stop, len(catalog.roster))
        cphase, sphase = np.cos(phase), np.sin(phase)
        instrument = f.unwhiten(common)
        paired = np.stack([instrument, instrument])
        action = np.zeros_like(probe)
        for _, _, columns, selected, c, s in walk_sources(catalog, weights):
            paired[0,columns] += c.T@match_draw[0,selected] + s.T@match_draw[1,selected]
            paired[1,columns] += c.T@cphase[selected] + s.T@sphase[selected]
            action[columns] += .5*(c.T@(c@probe[columns])+s.T@(s@probe[columns]))
        fg_cert = np.linalg.norm(action-action_expected) / np.linalg.norm(action_expected)
        require(np.isfinite(paired).all() and max(fg_cert, stationary_cert) <= plan["numerical"]["total"],
                "Original stationary or reconstructed foreground action failed")
        blocks.append(dict(raw_pair_sha256=array_sha(paired),
                           stationary_innovations_sha256=array_sha(common),
                           matched_gaussian_coefficient_sha256=array_sha(match_draw),
                           phase_sha256=array_sha(phase), foreground_action_relative=float(fg_cert),
                           stationary_action_relative=float(stationary_cert), ordinal=row["ordinal"],
                           draw_index_first=start, draw_index_stop=stop, source_count=len(catalog.roster)))
        for j, i in enumerate(range(start,stop)):
            pairs.append(dict(index=i, G=array_sha(paired[0,:,j]), P=array_sha(paired[1,:,j]),
                              pair=array_sha(paired[:,:,j]), source_phase=array_sha(phase[:,j]),
                              stationary_innovation=array_sha(common[:,j]), matched_gaussian=array_sha(match_draw[:,:,j]),
                              seed_keys={name: keys[name][j] for name in STOCHASTIC}))
        result.append(paired)
    packet = np.concatenate(result,axis=-1)
    return packet, dict(center=row, raw_GP_sha256=array_sha(packet), draw_blocks=blocks, pairs=pairs,
                        stationary_sha256=array_sha(stationary), foreground_weights=weights.tolist(),
                        foreground_weights_sha256=array_sha(weights),
                        wall_seconds=perf_counter()-begin, cpu_seconds=process_time()-start_cpu)


def execute(args, plan, roster):
    physical = physical_inputs(args.bank, plan)
    folder = args.out / "centers"
    for row in roster["centers"][args.worker::args.workers]:
        p = folder / row["id"]
        p.mkdir(exist_ok=True, parents=True)
        signature = dict(protocol_sha256=PIN, registry_sha256=digest(args.out / "registry.json"),
                         stream_root=plan["role_roots"][row["role"]], role=row["role"],
                         bank_manifest_sha256=plan["bank"]["bank_manifest_sha256"],
                         axes_payload_sha256=plan["chart"]["axes_payload_sha256"], frames_sha256=digest(FRAMES),
                         held=plan["held"], runner_sha256=digest(__file__))
        witness, receipt = p/"observations.npz", p/"receipt.json"
        if receipt.exists():
            saved = read(receipt)
            require(saved["custody"] == signature and saved["center"] == row
                    and saved["witness_sha256"] == digest(witness), "Observation resume identity differs")
            print(row["id"], "already committed", flush=True)
            continue
        require(not witness.exists(), "Unreceipted observation packet exists")
        array, record = draw_observations(plan, row, physical)
        partial = p/f"observations.{os.getpid()}.pending.npz"
        np.savez_compressed(partial, raw_GP=array.transpose(0,2,1))
        os.link(partial, witness)
        partial.unlink()
        write(receipt, dict(record, custody=signature, witness_sha256=digest(witness), witness_file=witness.name))
        print(row["id"], row["role"], f"{record['wall_seconds']:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PLAN)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--worker", type=int)
    parser.add_argument("stage", choices=("register", "draw"))
    args = parser.parse_args()
    require(1 <= args.workers <= 4, "Too many unregistered compute lanes")
    plan = verify_plan(args.protocol)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out/"registry.json"
    expected = register(plan)
    if args.stage == "register":
        write(manifest, expected)
        print("Registered 39 centers before any observation draws.", flush=True)
        return
    require(args.bank is not None, "Rebuilt source bank is required")
    roster = read(manifest)
    require(dict(roster, registration_utc=expected["registration_utc"]) == expected,
            "Frozen center registry changed")
    if args.worker is not None:
        require(0 <= args.worker < args.workers, "Wrong observation lane")
        receipt = read(args.out/"bank-recheck.json")
        require(receipt["protocol_sha256"] == PIN and
                receipt["bank_manifest_sha256"] == digest(args.bank/"source-bank.json") and
                receipt["verified_artifacts"] == 738, "Observation bank is not qualified")
        execute(args, plan, roster)
        return
    bank = args.out/"bank-recheck.json"
    if not bank.exists():
        write(bank, bank_check(args.bank, plan))
    cmd = [sys.executable, "-B", str(Path(__file__)), "--protocol", str(args.protocol), "--bank",
           str(args.bank), "--out", str(args.out), "--workers", str(args.workers), "draw"]
    started = perf_counter()
    jobs = [subprocess.Popen([*cmd, "--worker", str(i)]) for i in range(args.workers)]
    statuses = [job.wait() for job in jobs]
    require(not any(statuses), f"Physical preparation observed worker failure: {statuses}")
    records = {row["id"]: read(args.out/"centers"/row["id"]/"receipt.json") for row in roster["centers"]}
    require(dict(Counter(row["center"]["role"] for row in records.values())) == dict.fromkeys(ROLES,13),
            "Unexpected observed denominator")
    receipt = dict(schema="tdcii-v1961-d3-physical-generation-closeout-v1", protocol_sha256=PIN,
                   registry_sha256=digest(manifest), centers=len(records), pairs=624,
                   wall_seconds=perf_counter()-started, center_cpu_seconds=sum(x["cpu_seconds"] for x in records.values()),
                   center_receipts_sha256={k:digest(args.out/"centers"/k/"receipt.json") for k in records},
                   held=plan["held"], new_physical_draws=624)
    write(args.out/"generation.json", receipt)


if __name__ == "__main__":
    main()
