#!/usr/bin/env python3
"""Check 06.0.1 archive custody, transition arrays, telemetry and receipt verdicts."""
import argparse
import hashlib
from importlib import import_module
import json
import math
from pathlib import Path

import numpy as np

CONFIG = Path("configs/research/route-b/v193-step0601")
OUT = Path("results/research/route-b/v193-step0601")
S = Path("scripts/research/route-b")
METHODS = ("D", "B2")
PHASES = ("short", "formal", "confirmation_1", "confirmation_2")
LAWS = ("G", "P")
TRANSITION_FIELDS = ("theta", "eta", "target", "proposal_eta", "proposal_target",
                     "log_hastings", "log_uniform", "branch", "accepted")
STATE_FIELDS = ("starts", "start_target", "rng_json", "accept_rng_json",
                "next_step", "likelihood_calls", "wall_seconds")
SHORT_ARCHIVES = ("continuous", "restart-continuous", "prefix", "resumed")


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def partial_chain(path, n, cfg):
    with np.load(path, allow_pickle=False) as raw:
        require(set(raw.files) == {*TRANSITION_FIELDS, *STATE_FIELDS}, f"Unexpected fields {path}")
        require(int(raw["next_step"]) == n, f"Stored step differs {path}")
        arrays = {k:raw[k] for k in TRANSITION_FIELDS}
        for name,a in arrays.items():
            expected = (4,n,10) if name in ("theta","eta","proposal_eta") else (4,n)
            require(a.shape == expected, f"Unexpected transition shape in {path}/{name}")
        values = arrays["theta"]
        bounds = np.asarray(cfg["prior_bounds"],dtype=float)
        require(np.isfinite(values).all() and (values > bounds[:,0]).all()
                and (values < bounds[:,1]).all(), f"Accepted coordinates out of support in {path}")
        require(np.isfinite(arrays["target"]).all()
                and not np.isnan(arrays["proposal_target"]).any(), f"Invalid target values in {path}")
        require(arrays["accepted"].dtype == np.bool_ and np.max(arrays["branch"]) < 7,
                f"Invalid accepted flags or branch in {path}")
        require(raw["starts"].shape == (4,10) and raw["start_target"].shape == (4,),
                f"Invalid start payload {path}")
        calls = 4 + np.isfinite(arrays["proposal_target"]).sum()
        elapsed = float(raw["wall_seconds"])
        require(int(raw["likelihood_calls"]) == calls and math.isfinite(elapsed) and elapsed > 0,
                f"Likelihood count or timing disagrees in {path}")
        for field in ("rng_json", "accept_rng_json"):
            states = json.loads(raw[field].item())
            require(len(states) == 4 and all(s["bit_generator"] == "PCG64" for s in states),
                    f"Incomplete RNG states {path}/{field}")
        return arrays, int(calls), elapsed


def check_registration(registration,method,phase,law,cfg,streams,config_sha,preflight_sha):
    reg = read(registration)
    expected = {
        "law":law,"method":method,"phase":phase,"protocol_sha256":config_sha,
        "streams_sha256":sha(CONFIG/"streams.json"),"preflight_sha256":preflight_sha,
        "proposal_sha256":cfg["proposals"][law]["sha256"],
        "observation_sha256":cfg["observation_sha256"][law],
        "sampling":cfg["sampling"],"keys":streams[method][phase][law],
        "restart_keys":streams[method]["restart"][law] if phase=="short" else None,
        "seed":cfg["B2"]["seed"] if method=="B2" else None,
    }
    require(all(reg[k] == v for k,v in expected.items()), f"Registration identity disagrees {registration}")
    return reg


def check_raw_prefix(prefix,final,n,label):
    for k in TRANSITION_FIELDS:
        require(np.array_equal(prefix[k],final[k][:,:n]), f"Chain prefix changed {label}/{k}")


def check_short(folder,audit,cfg):
    n, split = cfg["short"]["steps"], cfg["short"]["split"]
    copies = {}
    calls, times = {}, {}
    files = {f"{name}.npz" for name in SHORT_ARCHIVES}
    require({p.name for p in folder.glob("*.npz")} == files
            and set(audit["checkpoint_sha256"]) == files,
            f"Incomplete short-chain archive {folder}")
    for name in SHORT_ARCHIVES:
        path = folder/f"{name}.npz"
        require(sha(path) == audit["checkpoint_sha256"][path.name], f"Incorrect short-chain digest {path}")
        copies[name], calls[name], times[name] = partial_chain(path,split if name=="prefix" else n,cfg)
    check_raw_prefix(copies["prefix"],copies["resumed"],split,folder)
    check_raw_prefix(copies["resumed"],copies["restart-continuous"],n,folder)
    resumed = folder/"resumed.npz"
    uninterrupted = folder/"restart-continuous.npz"
    with np.load(resumed,allow_pickle=False) as a, np.load(uninterrupted,allow_pickle=False) as b:
        for field in STATE_FIELDS:
            if field != "wall_seconds":
                require(np.array_equal(a[field],b[field]),f"Short restart field differs {field}")
    require(audit["likelihood_calls"] == calls["continuous"] and audit["wall_seconds"] == times["continuous"],
            f"Wrong short-chain telemetry {folder}")
    require(all(calls[k] == v for k,v in audit["restart_calls"].items())
            and all(times[k] == v for k,v in audit["restart_wall_seconds"].items()),
            f"Wrong restart telemetry {folder}")
    # Prefix is reproduced inside the resumed trajectory. Count its execution once for this qualification.
    effort_calls = calls["continuous"] + calls["restart-continuous"] + calls["resumed"]
    effort_seconds = times["continuous"] + times["restart-continuous"] + times["resumed"]
    return dict(passed=audit["passed"],complete=True,planned_budget_per_chain=n,
                unique_run_calls=effort_calls,sum_sampling_seconds=effort_seconds,
                prefix_rechecked=True,exact_checkpoint_recovery=audit["exact_checkpoint_recovery"])


def formal_diagnostics(receipt,method,law,cfg):
    gates = cfg["formal_gates"]
    expected = receipt["result"]
    diag = expected["extrema"]
    cut_crossings = [
        int(value) for label in expected["regions"].values() for value in label["crossing_counts"]
    ]
    def below(value, limit):
        return value is not None and math.isfinite(value) and value <= limit
    def above(value, limit):
        return value is not None and math.isfinite(value) and value >= limit
    checks = [
        below(diag["rhat"]["value"],gates["rhat_rank_max"]),
        above(diag["bulk"]["value"],gates["ess_bulk_min"]),
        above(diag["tail"]["value"],gates["ess_tail_min"]),
        above(diag["regional_ess"]["value"],gates["region_ess_min"]),
        below(diag["regional_mcse"]["value"],gates["region_mcse_max"]),
        min(cut_crossings) >= gates["region_crossings_per_chain"],
    ]
    require(len(cut_crossings) == 12 and bool(receipt["formal_gates_passed"]) == all(checks),
            f"Formal verdict mismatch in {method}/{law}")
    focus = receipt["acc_focus"]
    if law == "G":
        acc = above(focus["acc_05_ess"],gates["ess_tail_min"])
    else:
        value = focus["acc_025_mcse"]
        acc = below(value,cfg["acc_focus"]["p_mcse_cap"]) and value > 0
    final = all(checks) and expected["finite_parameter_mean_mcse"] and acc
    require(final == receipt["passed"] and bool(receipt["acc_precision_passed"]) == acc,
            f"ACC precision or combined formal verdict mismatch in {method}/{law}")
    return {"min_crossings":min(cut_crossings),"max_rank_rhat":diag["rhat"]["value"],
            "min_bulk_ess":diag["bulk"]["value"],"min_tail_ess":diag["tail"]["value"],
            "min_region_ess":diag["regional_ess"]["value"],"max_region_mcse":diag["regional_mcse"]["value"],
            "acc_focus":focus}


def check_full(folder,audit,cfg,method,phase,law,compact):
    gates = cfg["formal_gates"]
    budget = audit["budget_per_chain"]
    discard = gates["discard"]
    require(budget in (gates["first_steps"], gates["limit_steps"]) and
            audit["retained_per_chain"] == budget-discard,
            f"Full chain budget differs {folder}")
    first = read(folder/"first-budget-verification.json")
    if budget > gates["first_steps"]:
        require(first["extend_eligible"] and not first["passed"] and
                first["budget_per_chain"] == gates["first_steps"] and first["independent_replay_passed"],
                f"Extension was not authorized {folder}")
    json_names = {f"checkpoint-{step:05d}.json" for step in range(1536,budget+1,1536)}
    require({p.name for p in folder.glob("checkpoint-*.json")} == json_names,
            f"Incomplete set of checkpoint receipts {folder}")
    previous_sha, previous_time = None, 0.
    previous_arrays, previous_steps = None, 0
    check_count, available = 0, 0
    terminal_calls, terminal_time = None,None
    present = set()
    archive_max_rss = 0.
    for name in sorted(json_names):
        path = folder/name
        data = path.with_suffix(".npz")
        record = read(path)
        step = int(path.stem.split("-")[-1])
        expected = {"method":method,"phase":phase,"law":law,"step":step,
                    "protocol_sha256":audit["protocol_sha256"],"prefix_sha256":previous_sha}
        require(all(record[k] == v for k,v in expected.items()) and
                sha(path) == audit["checkpoint_sha256"][name] and
                record["sha256"] == audit["checkpoint_sha256"][data.name],
                f"Hash-linked checkpoint receipt violation {path}")
        elapsed = record["wall_seconds"]
        require(elapsed >= previous_time and
                abs(elapsed-previous_time-record["segment_wall_seconds"]) <= 1e-6,
                f"Checkpoint timer inconsistency {path}")
        archive_max_rss = max(archive_max_rss,record["peak_rss_gib"])
        if data.is_file():
            present.add(data.name)
            require(sha(data) == record["sha256"], f"Wrong archived NPZ digest {data}")
            current, calls, times = partial_chain(data,step,cfg)
            available += 1
            require(calls == record["likelihood_calls"] and times == elapsed,
                    f"Checkpoint telemetry disagrees {data}")
            if previous_arrays is not None:
                check_raw_prefix(previous_arrays,current,previous_steps,data)
                check_count += 1
            previous_arrays, previous_steps = current,step
            if step == budget:
                terminal_calls,terminal_time = calls,times
        else:
            require(compact and step != budget, f"Missing checkpoint {data}")
        previous_sha, previous_time = record["sha256"], elapsed
    require(present == {p.name for p in folder.glob("*.npz")} and
            previous_sha == audit["final_checkpoint_sha256"] and
            terminal_calls == audit["likelihood_calls"] and terminal_time == audit["wall_seconds"],
            f"Terminal custody or accounting changed {folder}")
    diagnostics = formal_diagnostics(audit,method,law,cfg)
    return dict(passed=audit["passed"], complete=True, planned_budget_per_chain=budget,
                retained_per_chain=budget-discard, unique_run_calls=terminal_calls,
                sum_sampling_seconds=terminal_time, raw_checkpoints_verified=available,
                archived_segment_receipts=len(json_names), raw_prefixes_rechecked=check_count,
                terminal_sha256=previous_sha, peak_rss_gib=archive_max_rss, diagnostics=diagnostics)


def endpoint_from_chain(theta,key,limits):
    fields = key.split("/")
    axes = {name:i for i,name in enumerate(limits["parameter_order"])}
    if fields[0] == "parameter":
        return {"estimate":float(np.quantile(theta[...,axes[fields[1]]],float(fields[-1])))}
    if fields[0] == "peak_probability":
        mask = theta[...,axes["log_fp"]] < float(fields[-1])
    else:
        event = next(e for e in limits["joint_events"] if e["name"] == fields[-1])
        mask = np.ones(theta.shape[:2],dtype=bool)
        for term in event["terms"]:
            values = theta[...,axes[term["parameter"]]]
            mask &= values < term["cut"] if term["op"]=="lt" else values >= term["cut"]
    return dict(estimate=float(mask.mean()),hits=int(mask.sum()),
                misses=int(mask.size-mask.sum()),hits_by_chain=mask.sum(axis=1).tolist())


def check_confirmations(path,method_runs,limits,chain_root=None,discard=256):
    audit = read(path)
    require(audit["expected_metrics"] == 76, f"Unexpected batch comparison denominator {path}")
    summary = {}
    for law in LAWS:
        comparison = audit["laws"][law]
        expected_runs = [method_runs.get(batch,{}).get(law,{}) for batch in ("confirmation_1","confirmation_2")]
        if "metrics" not in comparison:
            require(not comparison["passed"] and not all(r.get("passed") for r in expected_runs),
                    f"Missing expected confirmation endpoints {path}/{law}")
            summary[law] = dict(passed=False,total=0,failed=[],status=comparison["status"])
            continue
        require(comparison["count"] == len(comparison["metrics"]) == 38 and
                comparison["chain_sha256"] == [x["terminal_sha256"] for x in expected_runs],
                f"Confirmation row count or terminal hash disagreement {path}/{law}")
        criteria = limits["quantile_absolute_criteria"]
        prob = limits["probability_absolute_criteria"]
        chains = []
        if chain_root is not None:
            for phase,run in zip(("confirmation_1","confirmation_2"),expected_runs,strict=True):
                budget = run["planned_budget_per_chain"]
                file = chain_root/phase/law/f"checkpoint-{budget:05d}.npz"
                with np.load(file,allow_pickle=False) as raw:
                    chains.append(raw["theta"][:,discard:])
                    require(chains[-1].shape[1] == run["retained_per_chain"],
                            f"Unexpected retained sample count {file}")
        failures = []
        families = {"parameter":0,"peak_probability":0,"joint_probability":0}
        for key,row in comparison["metrics"].items():
            fields = key.split("/")
            families[fields[0]] += 1
            caps = criteria[fields[1]] if fields[0]=="parameter" else prob
            require(row["absolute_criteria"] == caps, f"Endpoint threshold changed {path}/{law}/{key}")
            for batch,theta in zip(("first","second"),chains):
                observed = endpoint_from_chain(theta,key,limits)
                require(all(observed[k] == row[batch][k] for k in observed),
                        f"Endpoint estimate disagrees with terminal retained array {path}/{law}/{batch}/{key}")
            delta = abs(row["first"]["estimate"]-row["second"]["estimate"])
            x,y = row["first"]["mcse"], row["second"]["mcse"]
            finite = all(t is not None and math.isfinite(t) and t>0 for t in (x,y))
            accepts = (finite and delta <= caps["max_difference"] and max(x,y) <= caps["max_mcse_each"]
                       and delta <= limits["max_combined_mcse_multiple"]*math.hypot(x,y))
            require(row["difference"] == delta and row["passed"] == accepts,
                    f"Endpoint verdict differs {path}/{law}/{key}")
            if not accepts:
                failures.append(key)
        require(families == {"parameter":30,"peak_probability":3,"joint_probability":5}
                and comparison["failed_metrics"] == failures and comparison["passed"] == (not failures),
                f"Confirmation aggregation mismatch {path}/{law}")
        summary[law] = dict(passed=not failures,total=38,failed=failures,direct_endpoint_estimates_replayed=bool(chains))
    require(audit["passed"] == all(row["passed"] for row in summary.values()),
            f"Family confirmation verdict differs {path}")
    return dict(laws=summary, passed=audit["passed"])


def verify_manifest(root, manifest):
    paths = {}
    for line in manifest.read_text().splitlines():
        value,name = line.split("  ",1)
        rel = Path(name)
        require(not rel.is_absolute() and ".." not in rel.parts and name not in paths,
                f"Malformed duplicate or escaping release path {name}")
        require(value == sha(root/rel),f"Release file fingerprint differs {name}")
        paths[name] = value
    included = {p.relative_to(root).as_posix() for p in root.rglob("*")
                if p.is_file() and not p.name.startswith(".") and p.resolve() != manifest.resolve()}
    require(set(paths) == included, "Payload manifest has missing or extra release files")
    return len(paths)


def check_reciprocal(root,law,cfg,runs):
    path = root/"comparisons"/f"matched-{law}.json"
    if not path.exists():
        return None
    receipt = read(path)
    data = path.with_name(f"matched-{law}-likelihoods.npz")
    require(receipt["protocol_sha256"] == sha(CONFIG/"protocol.json") and
            receipt["streams_sha256"] == sha(CONFIG/"streams.json") and
            receipt["observation_sha256"] == cfg["observation_sha256"][law] and
            receipt["output_sha256"] == sha(data),
            f"Matched likelihood provenance disagrees {path}")
    source_script = S/"run-tdcii-v193-step0601-comparisons.py"
    density_script = S/"tdcii_v193_comparison_density.py"
    require(sha(source_script) == receipt["comparison_script_sha256"] and
            sha(density_script) == receipt["batched_likelihood_script_sha256"],
            f"Matched numerical script changed {path}")
    scope = receipt["numeric_checks"]
    weights = {}
    with np.load(data,allow_pickle=False) as arr:
        require(set(arr.files) == {*scope, "observation_sha256"} and
                arr["observation_sha256"].item() == cfg["observation_sha256"][law],
                f"Stored matched arrays differ {path}")
        for key,info in scope.items():
            npz = arr[key]
            require(npz.shape == (4,info["retained_per_chain"],3) and np.isfinite(npz).all() and
                    0 < info["unique_evaluated"] <= 4*info["retained_per_chain"] and
                    0 < info["scalar_witness_count"] <= 4*info["retained_per_chain"],
                    f"Matched likelihood array shape or coverage is invalid {path}/{key}")
            require(max(info["archived_source_max_error_nat"],info["scalar_witness_max_error_nat"])
                    <= cfg["numerical"]["local_density_witness_max_nat"],
                    f"Matched likelihood numerical agreement fails {path}/{key}")
            if key == "D" or key == "B2":
                require(info["archive_sha256"] == runs[key]["formal"][law]["terminal_sha256"],
                        f"Matched source differs from terminal chain {path}/{key}")
            elif key.startswith("B1_"):
                batch = key[3:]
                require(info["archive_sha256"] ==
                        cfg["pinned_sha256"][cfg["B1"]["confirmation_paths"][batch][law]],
                        f"Matched historical B1 source chain differs {path}/{key}")
        require(receipt["likelihood_columns"] == {"D":0,"B1":1,"B2":2}, f"Density columns changed {path}")
        for key, entry in receipt["comparisons"].items():
            weights[key] = {}
            for bridge in ("B_to_D","D_to_B"):
                direction = entry[bridge]
                from_array, to_array = (key, "D") if bridge=="B_to_D" else ("D", key)
                source = arr[from_array]
                delta = (source[...,receipt["likelihood_columns"][direction["destination"]]]
                         - source[...,receipt["likelihood_columns"][direction["source"]]])
                exp = np.exp(delta.ravel()-np.max(delta))
                normalized = exp/exp.sum()
                ess, maximum = float(1 / np.dot(normalized,normalized)),float(np.max(normalized))
                recorded = direction["weights"]
                require(math.isclose(ess,recorded["raw_kish_ess"],rel_tol=1e-12) and
                        math.isclose(maximum,recorded["maximum_normalized_weight"],rel_tol=1e-12) and
                        direction["source_sha256"] == scope[from_array]["archive_sha256"] and
                        direction["target_direct_sha256"] == scope[to_array]["archive_sha256"],
                        f"Stored overlap statistics disagree {path}/{key}/{bridge}")
                endpoints = direction["endpoints"]
                failures = [label for label,row in endpoints.items() if not row["consistent"]]
                require(len(endpoints) == direction["endpoint_count"] == 38 and
                        len(endpoints)-len(failures) == direction["consistent_count"] and
                        failures == direction["diagnostic_outside_gate"],
                        f"Matched comparison count differs {path}/{key}/{bridge}")
                weights[key][bridge] = {"raw_kish_ess":ess,"maximum_normalized_weight":maximum,
                                        "comparison_count":38,"consistent_count":38-len(failures)}
    return {"sha256":sha(path),"likelihood_array_sha256":sha(data),"weights":weights,
            "direct_B2_present":receipt["direct_B2_present"]}


def verify(root,allow_incomplete,compact,manifest):
    protocol = import_module("validate-v193-step0601").validate(CONFIG)
    cfg, streams = read(CONFIG/"protocol.json"),read(CONFIG/"streams.json")
    config_sha = protocol["protocol_sha256"]
    preflight = root/"numerical-preflight.json"
    require(read(preflight)["passed"] and read(preflight)["protocol_sha256"] == config_sha,
            "Numerical preflight required")
    require(read(root/"protocol-verification.json") == protocol,"Frozen protocol verification differs")
    preflight_sha = sha(preflight)
    with np.load(cfg["observation_path"],allow_pickle=False) as raw:
        ids = raw["source_ids"].astype("<i8")
    historical_support = read(Path("results/research/route-b/v19-step01/verification.json"))["source_and_phase"]
    ordered_ids_sha = hashlib.sha256(ids.tobytes()).hexdigest()
    sorted_ids_sha = hashlib.sha256(np.sort(ids).tobytes()).hexdigest()
    require(ordered_ids_sha == cfg["sources"]["source_coverage_sha256"] and
            sorted_ids_sha == historical_support["projected_support_ordered_ids_sha256"] and
            ids.size == historical_support["projected_unique_source_count"],
            "Item05 projected source support differs from v1.9 item 01")
    runs = {method:{} for method in METHODS}
    used = set()
    for method in METHODS:
        for phase in PHASES:
            for law in LAWS:
                run = root/method/phase/law
                if not (run/"registration.json").is_file():
                    continue
                reg = check_registration(run/"registration.json",method,phase,law,cfg,streams,config_sha,preflight_sha)
                keys = reg["keys"]["proposal"] + reg["keys"]["accept"]
                if phase=="short":
                    keys += reg["restart_keys"]["proposal"] + reg["restart_keys"]["accept"]
                require(not set(keys)&used and len(set(keys)) == len(keys), "Transition RNG keys overlap")
                used.update(keys)
                audited = run/"independent-verification.json"
                if not audited.is_file():
                    require(allow_incomplete and phase != "short", f"Missing independent audit {run}")
                    runs[method].setdefault(phase,{})[law] = {"complete":False,"passed":False}
                    continue
                audit = read(audited)
                for key in ("protocol_commit","protocol_sha256","streams_sha256","preflight_sha256",
                            "law","phase","method","keys","proposal_sha256","observation_sha256","sampling"):
                    require(audit[key] == reg[key], f"Audit differs from registration {run}/{key}")
                require(audit["registration_sha256"] == sha(run/"registration.json") and
                        audit["independent_replay_passed"] and
                        audit["verifier_sha256"] == sha(S/"verify-tdcii-v193-step0601-d.py"),
                        f"Missing original independent verifier receipt {run}")
                result = (check_short(run,audit,cfg) if phase=="short" else
                          check_full(run,audit,cfg,method,phase,law,compact))
                runs[method].setdefault(phase,{})[law] = result
    for method in METHODS:
        for phase in PHASES:
            stage = runs[method].get(phase,{})
            if phase == "short":
                require(set(stage) == set(LAWS), f"Missing qualification {method}")
            elif stage:
                prerequisite = "short" if phase == "formal" else "formal"
                require(all(runs[method].get(prerequisite,{}).get(law,{}).get("passed") for law in LAWS),
                        f"Opened {method}/{phase} before matching prerequisite")
    confirmations = {}
    for method in METHODS:
        path = root/"comparisons"/f"{method}-confirmations.json"
        if path.is_file():
            require(read(path)["protocol_sha256"] == config_sha, f"Comparison protocol changed {path}")
            confirmations[method] = check_confirmations(path,runs[method],cfg["comparison"],
                                                         root/method,cfg["formal_gates"]["discard"])
    matched = {law:check_reciprocal(root,law,cfg,runs) for law in LAWS}
    return {
        "archive_checks_passed":True,"protocol_sha256":config_sha,"preflight_sha256":preflight_sha,
        "method_run_custody":runs,"confirmation_endpoints_rechecked":confirmations,
        "matched_comparison_rechecked":matched,
        "total_executed_transition_keys":len(used),
        "source_support":{"count":int(ids.size),"item05_ordered_sha256":ordered_ids_sha,
                          "item01_canonical_order_sha256":sorted_ids_sha},"frozen_physical_streams_opened":False,
        "legacy_sampling":cfg["sampling"],
        "scope":"Independent custody and stored verdict check. Numerical likelihood/replay and inferential conclusions rely on separate named audits.",
        "verified_payload_manifest_entries":verify_manifest(root,manifest) if manifest else None,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results",type=Path,default=OUT)
    cli.add_argument("--manifest",type=Path)
    cli.add_argument("--allow-incomplete", action="store_true", help="Show ongoing status before archiving")
    cli.add_argument("--compact", action="store_true", help="Verify terminal-complete chains with nonterminal custody receipts")
    cli.add_argument("--output",type=Path)
    args = cli.parse_args()
    text = json.dumps(verify(args.results,args.allow_incomplete,args.compact,args.manifest),indent=2,allow_nan=False)+"\n"
    if args.output:
        args.output.write_text(text)
    else:
        print(text,end="")
