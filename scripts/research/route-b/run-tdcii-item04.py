#!/usr/bin/env python3
"""Run the preregistered v1.9.1 confirmation in fixed order."""

import argparse
from hashlib import file_digest
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
from scipy.stats import nct, t

from tdcii_budget_data import archive, read, require
from tdcii_item04_physical import Physical, generate
from tdcii_item04_power import plan
from tdcii_risk_physical import atomic_json, atomic_npz

CONFIG = Path("configs/research/route-b/tdcii-v191-step04.json")
ROOT = 2612691905
STAGES = ("risk", "lc1", "lc2", "lc3", "lc4")
PAUSED = {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True}


def digest(path):
    with Path(path).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args])


def derived(*role):
    return int(np.random.SeedSequence([ROOT, *role]).generate_state(1, dtype=np.uint64)[0])


def registration(root, item03, pressure):
    cfg = read(CONFIG)
    revision = git("log", "-1", "--format=%H", "--", str(CONFIG)).decode().strip()
    remote = git("rev-parse", "refs/remotes/origin/main").decode().strip()
    require(git("show", f"{revision}:{CONFIG}") == CONFIG.read_bytes() and
            subprocess.run(["git", "merge-base", "--is-ancestor", revision, remote], check=False).returncode == 0,
            "Commit and push the entire Item 04 protocol before opening the confirmation stream")
    require(cfg["sampling"] == PAUSED and cfg["stage_order"] == list(STAGES) and cfg["root_stream"] == ROOT,
            "Phase changed or sampling is not paused")
    for filename, checksum in cfg["pinned_sha256"].items():
        require(digest(filename) == checksum, f"Pinned input or code changed: {filename}")
    parent = read(Path(cfg["history"]["item03_receipt"]))
    require(parent["passed"] and parent["eligible_for_item_04"] and not parent["item_04_opened"]
            and parent["sampling"] == PAUSED, "Item 03 did not authorize this confirmation")
    require(digest(item03) == cfg["history"]["item03_payload_sha256"] ==
            parent["verified_file_sha256"]["physical.npz"], "Restored Item 03 archive differs")
    require(digest(pressure) == cfg["history"]["pressure_payload_sha256"], "Restored 02.10 archive differs")
    orig = read(CONFIG.with_name("tdcii-v19-step01.json"))["randomness"]["namespaces"]
    require(orig["later_confirmation_reserved"] == ROOT, "Wrong reserved confirmation namespace")
    labels = cfg["stream_labels"]
    require(len({tuple(x) for x in labels.values()}) == len(labels), "Duplicate random roles")
    require({name: derived(*label) for name, label in labels.items()} == cfg["streams"],
            "Derived namespace differs from preregistration")
    require(len(set(cfg["streams"].values())) == len(labels), "Random namespace collision")
    for lane, spec in enumerate(cfg["risk_strata"]):
        require(spec["center_namespace"] == [ROOT, 1, lane, 1] and
                spec["bootstrap_namespace"] == [ROOT, 1, lane, 3] and
                spec["pair_namespace"] == cfg["streams"][f"risk_pairs_{lane}"], "Incorrect risk namespace")
    power = read(Path(cfg["lc3"]["planning_receipt"]))
    require(power == plan(cfg) and min(power["selected"]["joint_equivalence_precision_power_lower"]) >= .8
            and not power["independently_frozen_stream_used"], "Insufficient locked LC3 design")
    root.mkdir(parents=True, exist_ok=True)
    receipt = dict(protocol_commit=revision, protocol_sha256=digest(CONFIG), item_04_opened=True,
                   item_05_started=False, sampling=PAUSED, active_root=ROOT)
    path = root / "registration.json"
    if path.is_file():
        require(receipt == read(path), "Output belongs to another confirmation run")
    else:
        atomic_json(path, receipt)
    return cfg, receipt, [Path(x) for x in cfg["history"]["physical_paths"]] + [pressure, item03]


def marker(root, stage, reg):
    path = root / f"{stage}-receipt.json"
    if not path.is_file():
        return None
    evidence = read(path)
    require(evidence["protocol_sha256"] == reg["protocol_sha256"] and evidence["stage"] == stage
            and evidence["sampling"] == PAUSED, f"Stale {stage} receipt")
    for f, h in evidence["artifacts"].items():
        require(digest(root / f) == h, f"Altered {stage} artifact {f}")
    return evidence


def finish_stage(root, stage, reg, outcome, outputs, seconds):
    record = dict(outcome, stage=stage, protocol_sha256=reg["protocol_sha256"], sampling=PAUSED,
                  artifacts={f: digest(root / f) for f in outputs}, elapsed_seconds=seconds)
    atomic_json(root / f"{stage}-receipt.json", record)
    print(f"Item 04 {stage} passed: {record['passed']}", flush=True)
    return record


def risk_statistics(cfg, data):
    options = cfg["risk"]
    pooled = data["physical"].mean(axis=(1,2))
    rows = []
    for lane, spec in enumerate(cfg["risk_strata"]):
        values = pooled[data["stratum_index"] == lane]
        require(len(values) == spec["centers"], "Missing risk centers")
        rng = np.random.Generator(np.random.PCG64(spec["bootstrap_namespace"]))
        index = rng.integers(len(values), size=(options["bootstrap_draws"], len(values)), dtype=np.uint16)
        samples = np.concatenate([values[batch].mean(axis=1) for batch in np.array_split(index, 125)])
        upper = np.quantile(samples, 1-options["alpha"], axis=0) + options["allowance"]
        rows.append(dict(name=spec["name"], upper=upper.tolist(),
                         passed=bool(np.all(upper <= options["margins"]))))
    return dict(passed=all(row["passed"] for row in rows), strata=rows)


def lc3_arrays(cfg, panel, model):
    data = np.asarray(panel["obs"])
    centers, pairs = data.shape[:2]
    numerical = np.empty((2, centers, pairs, 2, 3, 3))
    for i, (theta, y) in enumerate(zip(panel["theta"], data, strict=True)):
        for j,h in enumerate(cfg["lc3"]["steps"]):
            for k,v in enumerate(model.direction):
                before = model.clean_log_likelihood(y.reshape(-1,60), theta-h*v)
                after = model.clean_log_likelihood(y.reshape(-1,60), theta+h*v)
                numerical[j,i,:,:, :,k] = ((after-before)/(2*h)).reshape(pairs,2,3)
    analytic = np.concatenate((panel["direction_base_score"][...,None,:],
                               panel["direction_candidate_score"]), axis=-2)
    return dict(finite=numerical, analytic=analytic)


def lc3_statistics(cfg, scored, ode):
    spec = cfg["lc3"]
    n = spec["pairs"]
    target = scored["finite"][1, ..., 1:, :]
    mean = target.mean(axis=1)
    sd = target.std(axis=1,ddof=1)
    a = np.abs(target-scored["finite"][0, ..., 1:, :]).max(axis=1)
    b = np.abs(target-scored["analytic"][..., 1:, :]).max(axis=1)
    numerical = np.maximum(a,b)
    critical = t.isf(spec["alpha"]/(2*spec["family"]),n-1)
    half = sd/np.sqrt(n)*critical + numerical + ode
    signal = np.divide(spec["equivalence"]*np.sqrt(n),sd,out=np.full_like(sd, 1e4),where=sd>0)
    shift = np.minimum(signal,40.)
    power = np.clip(nct.sf(critical,n-1,shift)+nct.cdf(-critical,n-1,shift),0.,1.)
    gate = ((numerical <= spec["numerical_budget"]) & (ode <= spec["numerical_budget"]) &
            (half <= spec["halfwidth"]) & (abs(mean)+half <= spec["equivalence"]) &
            (power >= spec["power_min"]))
    return dict(passed=bool(gate.all()), mean=mean.tolist(), width=half.tolist(), gate=gate.tolist(),
                step_max=float(a.max()), analytic_max=float(b.max()), pf_max=float(ode.max()))


def run(root, cfg, reg, histories):
    from tdcii_item04_controls import lc2_physical, mixture
    from tdcii_item04_grid import run_lc1, run_lc4, lc3_ode_witness

    engine = Physical(cfg)
    protocol = reg["protocol_sha256"]
    for stage in STAGES:
        for prior in STAGES[:STAGES.index(stage)]:
            parent = marker(root, prior, reg)
            require(parent is not None and parent["passed"], f"Cannot open {stage} after {prior}")
        previous = marker(root, stage, reg)
        if previous is not None:
            if not previous["passed"]:
                break
            if stage in ("risk", "lc1"):
                role = "risk" if stage == "risk" else "probe"
                engine.panels[role] = archive(root / f"{role}-physical.npz")
            continue
        tick = perf_counter()
        if stage == "risk":
            obs, _ = generate(root, "risk", engine, histories, protocol, digest)
            physical = risk_statistics(cfg, obs)
            control = mixture(root, cfg, protocol, "risk_mixture")
            outcome = dict(passed=physical["passed"] and control["passed"], physical=physical, mixture=control)
            outputs = ["risk-physical.npz","risk-physical-receipt.json","risk-physical-chunks.json",
                       "risk-mixture.npz","risk-mixture-receipt.json"]
        elif stage == "lc1":
            obs, _ = generate(root, "probe", engine, histories, protocol, digest)
            outcome = run_lc1(root, cfg, obs, engine.model)
            outputs = ["probe-physical.npz","probe-physical-receipt.json","probe-physical-chunks.json","lc1-values.npz"]
        elif stage == "lc2":
            obs = engine.panels["probe"]
            physical = lc2_physical(root, cfg, protocol, obs["theta"], obs["obs"][:,:,0,:],
                                    obs["directions"], engine.model)
            control = mixture(root, cfg, protocol, "lc2_mixture")
            outcome = dict(passed=physical["passed"] and control["passed"], physical=physical, mixture=control)
            outputs = ["lc2-physical.npz","lc2-physical-receipt.json","lc2-mixture.npz","lc2-mixture-receipt.json"]
        elif stage == "lc3":
            obs, _ = generate(root, "lc3", engine, histories, protocol, digest)
            scored = lc3_arrays(cfg, obs, engine.model)
            pf, ode = lc3_ode_witness(root, cfg, obs, engine.model)
            atomic_npz(root / "lc3-scores.npz", **scored, ode_buffer=ode)
            outcome = lc3_statistics(cfg, scored, ode)
            outcome["passed"] &= pf["passed"]
            outcome["pf"] = pf
            outputs = ["lc3-physical.npz","lc3-physical-receipt.json","lc3-physical-chunks.json",
                       "lc3-scores.npz","lc3-pf-witnesses.npz"]
        else:
            outcome = run_lc4(root, cfg, engine.panels["probe"], engine.model)
            outputs = ["lc4-grids.npz"]
        record = finish_stage(root, stage, reg, outcome, outputs, perf_counter()-tick)
        if not record["passed"]:
            break


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("register","run","verify","decide"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--item03-payload", type=Path, required=True)
    ap.add_argument("--pressure-payload", type=Path, required=True)
    a = ap.parse_args()
    cfg, reg, histories = registration(a.out, a.item03_payload, a.pressure_payload)
    if a.action == "run":
        run(a.out, cfg, reg, histories)
    if a.action in ("verify","decide"):
        from tdcii_item04_verify import verify, decide
        fn = verify if a.action == "verify" else decide
        fn(a.out, cfg, reg, histories, digest, marker)


if __name__ == "__main__":
    main()
