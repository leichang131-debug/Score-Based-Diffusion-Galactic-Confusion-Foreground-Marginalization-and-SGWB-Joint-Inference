#!/usr/bin/env python3
"""Run only the Item 05 G/P short-chain qualification and exact restart."""
import argparse
from hashlib import file_digest
from pathlib import Path
import subprocess

from tdcii_budget_data import read, require
from tdcii_item05_sampler import sample
from tdcii_item05_target import Target
from tdcii_risk_physical import atomic_json

CONFIG = Path("configs/research/route-b/tdcii-v191-step05.json")
PHASES = ("continuous","prefix","resumed")
PAUSES = {"LC5.9_formal_paused":True,"P6.6.6_original_paused":True}


def sha(path):
    with Path(path).open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def git(*args):
    return subprocess.check_output(["git",*args])


def registered():
    cfg = read(CONFIG)
    commit = git("log","-1","--format=%H","--",str(CONFIG)).decode().strip()
    require(git("show",f"{commit}:{CONFIG}")==CONFIG.read_bytes() and
            subprocess.run(["git","merge-base","--is-ancestor",commit,"refs/remotes/origin/main"],
                           check=False).returncode==0,"Complete protocol and proposals must be on GitHub main")
    require(cfg["sampling"]==PAUSES and not cfg["formal_sampling_authorized"],"Only short chains are authorized")
    for name,checksum in cfg["pinned_sha256"].items():
        require(sha(name)==checksum,f"Frozen dependency changed: {name}")
    for spec in cfg["proposals"].values():
        require(sha(spec["path"])==spec["sha256"],"Frozen proposal changed")
    parent = read(Path(cfg["item04_receipt"]))
    require(parent["eligible_for_item_05"] and parent["item_04_completed"] and
            not parent["item_05_started"] and parent["sampling"]==PAUSES,"Missing Item 04 admission")
    seeds=[s for group in cfg["pilot_seeds"].values() for s in group]
    reserved=set(cfg["new_formal_reserved"].values())|set(cfg["historical_reserved"])
    require(len(seeds)==len(set(seeds))==8 and not (set(seeds)&(set(cfg["fit_seeds"].values())|reserved)),
            "Development, pilot and formal streams must stay disjoint")
    return cfg,commit


def primary(root,law,cfg,commit,phase):
    law_dir=root/law
    law_dir.mkdir(parents=True,exist_ok=True)
    spec=cfg["proposals"][law]
    target=Target(cfg,law)
    fit=read(Path(spec["path"]))
    require(fit["observation_sha256"]==target.observation_sha256 and fit["training_seed"]==cfg["seed"]
            and fit["law"]==law and fit["rng"]["seed"]==cfg["fit_seeds"][law],"Proposal target binding differs")
    info = dict(protocol_commit=commit,protocol_sha256=sha(CONFIG),proposal_sha256=spec["sha256"],
                observation_sha256=target.observation_sha256,law=law,seed=cfg["seed"],
                transition_keys=cfg["pilot_seeds"][law],formal_streams_opened=False,sampling=PAUSES)
    stamp=law_dir/"registration.json"
    if stamp.exists():
        require(info==read(stamp),"Existing checkpoint belongs to another target")
    else:
        atomic_json(stamp,info)
    phi = cfg["short"]
    path=law_dir/f"{phase}.npz"
    steps=phi["split"] if phase=="prefix" else phi["steps"]
    restart=law_dir/"prefix.npz" if phase=="resumed" else None
    require(restart is None or restart.is_file(),"A saved step-137 checkpoint is required")
    sample(target,{**fit,"starts":fit["start_logits"]},cfg["proposal"],cfg["pilot_seeds"][law],steps,path,restart)
    print(f"Item 05 {law} {phase} committed {steps} steps/chain, {target.calls} likelihood calls",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--law",choices=("G","P"),required=True)
    parser.add_argument("--phase",choices=PHASES,required=True)
    args=parser.parse_args()
    cfg,commit=registered()
    primary(args.out,args.law,cfg,commit,args.phase)


if __name__=="__main__":
    main()
