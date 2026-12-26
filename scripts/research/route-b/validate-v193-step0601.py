#!/usr/bin/env python3
"""Validate the frozen 06.0.1 observation, input and stream contracts."""
import argparse
import copy
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

CONFIG = Path("configs/research/route-b/v193-step0601")
HISTORICAL = Path("configs/research/route-b")
R = Path("results/research/route-b")
IT05 = R / "v191-step05-acc-confirmations"
METHODS = ("D", "B2")
STAGES = ("short", "restart", "formal", "confirmation_1", "confirmation_2")
LAWS = ("G", "P")
KINDS = ("proposal", "accept")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def array_sha(values, dtype="<f8"):
    return hashlib.sha256(np.asarray(values, dtype=dtype).tobytes()).hexdigest()


def scalar_seeds(cfg):
    """Collect integer transition/root keys in the original experiment ledgers."""
    candidates = [HISTORICAL / name for name in (
        "tdcii-v191-step05.json", "tdcii-v191-step05-formal.json",
        "tdcii-v191-step05-formal-retry.json", "tdcii-v191-step05-retry.json",
        "tdcii-v191-step05-acc-retry.json", "tdcii-v191-step05-acc-formal.json",
        "tdcii-v191-step05-confirmations.json", "tdcii-v191-step05-acc-confirmations.json",
        "tdcii-v191-step04.json",
    )]
    tokens = ("seed", "master", "historical_reserved", "root", "namespace", "stream")

    def integers(value, flagged=False):
        if isinstance(value, dict):
            for k, v in value.items():
                yield from integers(v, flagged or any(token in k for token in tokens))
        elif isinstance(value, list):
            for v in value:
                yield from integers(v, flagged)
        elif type(value) is int and flagged and value > 0:
            yield value

    known = {cfg["historical_observation_draw_namespace"]}
    for retired in cfg["retired_development_roots"].values():
        root = retired["root"]
        known.add(root)
        for law_idx in range(2):
            for kind_idx in range(2):
                known.update(expected_keys(root, 0, 0, law_idx, kind_idx))
    for path in candidates:
        known.update(integers(read(path)))
    return known


def expected_keys(root, method, stage, law, kind):
    prefix = (root, method, stage, law, kind)
    return [int(np.random.SeedSequence((*prefix, chain)).generate_state(
        1, dtype=np.uint64)[0]) for chain in range(4)]


def validate_streams(cfg, streams, known):
    """Check proposal/acceptance streams before they can be initialized."""
    roots = cfg["sampler_stream_roots"]
    require(set(roots) == set(streams) == set(METHODS), "Sampler method keys mismatch")
    reserved = list(cfg["physical_stream_roots_reserved_unopened"].values())
    seen = list(reserved)
    proposal_states = []
    for method_idx, method in enumerate(METHODS):
        require(set(roots[method]) == set(streams[method]) == set(STAGES),
                f"{method} stream stage mismatch")
        for stage_idx, stage in enumerate(STAGES):
            root = roots[method][stage]
            seen.append(root)
            require(set(streams[method][stage]) == set(LAWS), "G/P stream registration incomplete")
            for law_idx, law in enumerate(LAWS):
                group = streams[method][stage][law]
                require(set(group) == set(KINDS), f"{method}/{stage}/{law} random roles mismatch")
                for kind_idx, kind in enumerate(KINDS):
                    seeds = group[kind]
                    require(isinstance(seeds, list) and len(seeds) == 4 and
                            all(type(seed) is int and seed > 0 for seed in seeds),
                            "Invalid random seed syntax")
                    expected = expected_keys(root, method_idx, stage_idx, law_idx, kind_idx)
                    require(seeds == expected, f"Seed key changed for {method}/{stage}/{law}/{kind}")
                    seen.extend(seeds)
                    if stage in ("short", "restart", "formal"):
                        # Inspect ordinary sampling streams only. Confirmation keys stay unopened.
                        for seed in seeds:
                            state = np.random.PCG64(seed).state["state"]
                            proposal_states.append((state["state"], state["inc"]))
    require(len(seen) == len(set(seen)) and not set(seen) & known,
            "Random stream keys repeat or overlap the historical registry")
    require(len(proposal_states) == len(set(proposal_states)), "Identical PCG64 initial states")
    return {"sampler_transition_keys": len(seen)-len(reserved)-sum(map(len,roots.values())),
            "sampler_roots": sum(map(len, roots.values())), "held_physical_roots": len(reserved),
            "historical_keys":len(known), "overlap":0, "opened_held_roots":False,
            "checked_open_stage_pcg64_state_pairs":len(proposal_states)}


def expected_layout(cfg):
    layout = cfg["layout"]
    return dict(
        fft_bins=layout["projection_fft_bins"],
        day_starts=layout["raw_day_starts_tcb_s"],
        packing=layout["packing"],
        window=layout["processing"],
        source_ids_sha256=cfg["sources"]["source_coverage_sha256"],
        source_count=cfg["sources"]["source_count"],
        weight_sha256=cfg["pinned_sha256"][cfg["B2"]["weight_path"]],
    )


def validate_observation(cfg, candidate, y, scale, ids):
    expected = expected_layout(cfg)
    for key, want in expected.items():
        require(want == candidate[key], f"Changed observation contract {key}")
    shape = (2, 5, 2, 3)
    require(ids.size == expected["source_count"] and
            array_sha(ids, "<i8") == expected["source_ids_sha256"] and
            ids.size == np.unique(ids).size, "Source omission, reordering or duplication")
    require(list(cfg["positions"]) == cfg["layout"]["positions"] and
            np.array_equal(np.asarray(expected["fft_bins"]),
                           cfg["layout"]["full_fft_bin_inclusive"][0]+np.asarray(cfg["positions"])),
            "Frequency layout changed")
    require(scale.shape == (60,) and (scale > 0).all() and
            array_sha(scale) == cfg["fixed_scale_sha256"], "Invalid scaling")
    hashes = {}
    for law, observed in y.items():
        require(observed.shape == shape and np.isfinite(observed).all(), f"{law} shape or nonfinite values")
        scaled = array_sha(observed)
        raw = array_sha(observed.ravel() * scale)
        require(scaled == cfg["observation_sha256"][law] and
                raw == cfg["raw_observation_sha256"][law],
                f"{law} raw or transformed observation fingerprint mismatch")
        hashes[law] = dict(raw=raw, transformed=scaled)
    require(hashes["G"]["raw"] != hashes["P"]["raw"], "G/P must be distinct")
    return hashes


def verify_targets(directory, cfg, hashes):
    with (directory/"targets.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    require(len(rows) == 6, "Expected six frozen G/P rows")
    names = set()
    for row in rows:
        law, method = row["law"], row["method"]
        require(law in LAWS and method in ("D","B1","B2"), "Unknown target law or method")
        target_id = f"v193-0601-{law}-{method}"
        require(row["target_id"] == target_id and target_id not in names, "Target ID changed or repeated")
        names.add(target_id)
        weight_path = f"results/research/route-b/v191-step028-redo/weights/physical-B-{cfg[method]['seed']}.npz" if method != "D" else None
        want = {
            "geometry": cfg["layout"]["name"],
            "tdi_generation":str(cfg["layout"]["tdi_generation"]),
            "cadence_s":str(cfg["layout"]["cadence_s"]),
            "start_tcb_s":"180",
            "dimension":"60",
            "layout_sha256":cfg["pinned_sha256"][str(HISTORICAL/"tdcii-v19-step01.json")],
            "raw_observation_sha256":hashes[law]["raw"],
            "scaled_observation_sha256":hashes[law]["transformed"],
            "projection_sha256":array_sha(cfg["positions"],"<i8"),
            "source_ids_sha256":cfg["sources"]["source_coverage_sha256"],
            "prior_sha256":array_sha(cfg["prior_bounds"]),
            "solver_asset_sha256":cfg["pinned_sha256"][str(R/"p66-tdcii-lc57/kernel/kernel.npz")],
            "weight_sha256":cfg["pinned_sha256"][weight_path] if weight_path else "",
            "weight_seed":str(cfg[method]["seed"]) if weight_path else "",
        }
        require(all(row[key] == value for key,value in want.items()), f"Target {target_id} field changed")
    return sorted(names)


def rejection_evidence(cfg, streams, known, y, scale, ids, observation_contract):
    def rejects(test, fn):
        try:
            fn()
        except ValueError as exc:
            return {"test":test, "rejected":True, "reason":str(exc)}
        raise ValueError(f"Failure to reject {test}")

    # Exercise the same guards as real runs, using small in-memory copies.
    three = [copy.deepcopy(y) for _ in range(3)]
    three[0]["G"] = y["G"][:,[1,0,2,3,4],:,:].copy()
    three[1]["G"][:,:,1,:] *= -1
    three[2]["G"] = y["G"][:1]
    out = [
        rejects(test, lambda: validate_observation(cfg, observation_contract, modified, scale, ids))
        for test,modified in zip(cfg["reject_mutations"][:3],three,strict=True)
    ]
    duplicated = copy.deepcopy(streams)
    keys = duplicated["D"]["short"]["G"]
    keys["accept"][0] = keys["proposal"][0]
    out.extend([
        rejects("duplicated_sampler_seed",lambda:validate_streams(cfg, duplicated, known)),
        rejects("dropped_cross_band_source",lambda:validate_observation(cfg,observation_contract,y,scale,np.delete(ids,len(ids)//2))),
        rejects("changed_window",lambda:validate_observation(cfg,{**observation_contract,"window":["boxcar"]},y,scale,ids)),
        rejects("changed_B2_weight",lambda:validate_observation(cfg,{**observation_contract,"weight_sha256":"0"*64},y,scale,ids)),
    ])
    require([d["test"] for d in out] == cfg["reject_mutations"], "Incomplete mutation coverage")
    return out


def validate(directory=CONFIG):
    directory = Path(directory)
    cfg = read(directory/"protocol.json")
    require(cfg["sampling"] == {"LC5.9_formal_paused":True,"P6.6.6_original_paused":True}
            and not cfg["confirmation_streams_opened"], "Keep historical chains and held physical streams sealed")
    pins = {path: value for value,path in
            (line.split("  ",1) for line in (directory/"inputs.sha256").read_text().splitlines())}
    require(pins == cfg["pinned_sha256"], "Input hash list differs from registration")
    for path,wanted in pins.items():
        require(sha(Path(path)) == wanted, f"Input fingerprint mismatch {path}")
    for path,wanted in cfg["layout_binding_files"].items():
        require(sha(directory/path) == wanted, f"Layout binding fingerprint mismatch {path}")

    historical = read(HISTORICAL/"tdcii-v191-step05-acc-formal.json")
    frozen_fields = ("observation_path", "observation_pair", "observation_center", "observation_sha256",
                     "positions", "prior_bounds", "prior", "parameter_order", "checkpoint_steps",
                     "formal_gates", "extension", "peak_frequency_cuts", "proposal", "proposals")
    require(all(cfg[key] == historical[key] for key in frozen_fields),
            "Reading a different Item05 target, chart, proposal or gate")
    prior_confirm = read(HISTORICAL/"tdcii-v191-step05-acc-confirmations.json")
    require(prior_confirm["comparison"] == cfg["comparison"] and
            read(HISTORICAL/"tdcii-v191-step05.json")["short"] == cfg["short"],
            "Old endpoint or short-chain standards changed")
    item05 = read(IT05/"decision.json")
    require(item05["eligible_for_item_06"] and item05["independent_replay_passed"] and
            item05["passed_comparison_metrics"] == item05["total_comparison_metrics"] == 76 and
            sha(IT05/"independent-verification.json") == item05["independent_receipt_sha256"],
            "No valid Item 05 handoff")
    for batch, laws in cfg["B1"]["confirmation_paths"].items():
        for law, filename in laws.items():
            require(filename == str(IT05/item05["terminal_chain_files"][batch][law]) and
                    pins[filename] == item05["final_checkpoint_sha256"][batch][law],
                    f"Incorrect historical B1 {batch} {law} terminal digest")
    streams = read(directory/"streams.json")
    known = scalar_seeds(cfg)
    stream_results = validate_streams(cfg, streams, known)
    with np.load(cfg["observation_path"],allow_pickle=False) as probe:
        require(probe["obs"].shape == (4,1,2,60) and
                np.array_equal(probe["theta"][0],cfg["registered_truth"]),"Observation suite shape or truth changed")
        y = {law:probe["obs"][cfg["observation_center"],cfg["observation_pair"],i].reshape(2,5,2,3)
             for i,law in enumerate(LAWS)}
        scale, ids = probe["scale"], probe["source_ids"]
    contract = expected_layout(cfg)
    hashes = validate_observation(cfg,contract,y,scale,ids)
    targets = verify_targets(directory,cfg,hashes)
    failures = rejection_evidence(cfg,streams,known,y,scale,ids,contract)
    panel = cfg["difference_panel"]
    near, far = panel["near_indices"], panel["far_indices"]
    require(sorted(near+far) == list(range(26)) and len(list(itertools.combinations(near,2))) == panel["near_pairs"]
            and 325-panel["near_pairs"] == panel["far_pairs"] and 325*64 == panel["all_comparisons"],
            "Incomplete parameter-pair budget")
    return {"passed":True,"protocol_sha256":sha(directory/"protocol.json"),
            "input_hash_manifest_sha256":sha(directory/"inputs.sha256"),"pinned_inputs":len(pins),
            "target_ids":targets,"observations":hashes,"source_count":int(ids.size),
            "streams":stream_results,"rejected_mutations":failures,
            "held_physical_observations_read":0,"production_targets_evaluated":0}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir",type=Path,default=CONFIG)
    args=parser.parse_args()
    print(json.dumps(validate(args.config_dir),indent=2,allow_nan=False))
