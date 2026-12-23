#!/usr/bin/env python3
"""Run the registered first-budget G/P chains with durable exact continuations."""
import argparse
import fcntl
from hashlib import file_digest
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np

from tdcii_budget_data import read, require
from tdcii_item05_sampler import sample
from tdcii_item05_target import Target
from tdcii_risk_physical import atomic_json

CONFIG = Path("configs/research/route-b/tdcii-v191-step05-formal.json")
SETTINGS = (1536,3072,4608,6144,7680,9216,10752,12288)


def sha(path):
    with Path(path).open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def git(*args):
    return subprocess.check_output(["git",*args])


def seeds(root,law):
    return [int(np.random.SeedSequence([root,"GP".index(law),i]).generate_state(1,dtype=np.uint64)[0])
            for i in range(4)]


def register():
    cfg=read(CONFIG)
    rev=git("log","-1","--format=%H","--",str(CONFIG)).decode().strip()
    require(rev and git("show",f"{rev}:{CONFIG}")==CONFIG.read_bytes() and
            subprocess.run(["git","merge-base","--is-ancestor",rev,"refs/remotes/origin/main"],
                           check=False).returncode==0,"Publish the formal protocol before opening production")
    for name,digest in cfg["pinned_sha256"].items():
        require(sha(name)==digest,f"Frozen input differs: {name}")
    pilot=read(Path(cfg["item05_pilot_config"]))
    evidence=read(Path(cfg["short_parent_path"]))
    require(evidence["eligible_to_register_new_formal"] and all(evidence["law_passed"].values())
            and not evidence["new_formal_streams_opened"] and not evidence["new_target_formal_started"]
            and evidence["pinned_config_sha256"]==sha(cfg["item05_pilot_config"]),"Pilot admission is incomplete")
    audit=read(Path(cfg["short_independent_path"]))
    require(evidence["independent_receipt_sha256"]==sha(cfg["short_independent_path"])
            and audit["independent_replay_passed"] and audit["pilot_passed"],"Pilot independent receipt differs")
    shared=("observation_path","observation_center","observation_pair","observation_sha256","prior_bounds",
            "prior","seed","parameter_order","positions","proposals","proposal","formal_gates","sampling")
    require(all(pilot[k]==cfg[k] for k in shared) and cfg["sampling"]==evidence["sampling"]
            and all(cfg["sampling"].values()),"Target, priors, proposal, gates, or the two pauses changed")
    reserved=pilot["new_formal_reserved"]
    require(cfg["streams"]==dict(production_master=reserved["production"],
                                confirmation_1_reserved=reserved["confirmation_1"],
                                confirmation_2_reserved=reserved["confirmation_2"])
            and not cfg["confirmation_streams_opened"],"Use only the registered production root")
    require(tuple(cfg["checkpoint_steps"])==SETTINGS and cfg["formal_gates"]["first_steps"]==SETTINGS[-1]
            and cfg["formal_gates"]["discard"]==256,"Formal run budget changed")
    rng={law:seeds(reserved["production"],law) for law in "GP"}
    previous=set(pilot["fit_seeds"].values()) | set(pilot["pilot_seeds"]["G"]) | set(pilot["pilot_seeds"]["P"])
    previous |= set(reserved.values()) | set(pilot["historical_reserved"])
    new=rng["G"]+rng["P"]
    require(cfg["production_seeds"]==rng and len(set(new))==8 and not (set(new)&previous),
            "Formal G/P chain RNG streams overlap")
    for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
        require(os.environ.get(key)=="1","Use the fixed one-thread numeric runtime")
    return cfg,rev


def rss_gib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**30 if sys.platform=="darwin" else 2**20)


def run(cfg,rev,root,law):
    law_dir=root/law
    law_dir.mkdir(parents=True,exist_ok=True)
    spec=cfg["proposals"][law]
    target=Target(cfg,law)
    fit=read(Path(spec["path"]))
    require(sha(spec["path"])==spec["sha256"]==read(Path(cfg["short_root"])/law/"registration.json")["proposal_sha256"]
            and fit["observation_sha256"]==target.observation_sha256 and fit["training_seed"]==cfg["seed"],
            "Formal proposal or observed data differs from the pilot")
    info=dict(law=law,protocol_commit=rev,protocol_sha256=sha(CONFIG),proposal_sha256=spec["sha256"],
              observation_sha256=target.observation_sha256,seed=cfg["seed"],
              transition_keys=cfg["production_seeds"][law], sampling=cfg["sampling"],
              confirmation_streams_opened=False, first_budget_steps=cfg["formal_gates"]["first_steps"],
              host=platform.platform(), python=platform.python_version(), numpy=np.__version__,
              device="CPU", gpu_memory_bytes=0)
    stamp=law_dir/"registration.json"
    if stamp.is_file():
        require(info==read(stamp),"Checkpoint identity or numeric runtime mismatch")
    else:
        atomic_json(stamp,info)
    previous_path=None
    previous_digest=None
    for step in cfg["checkpoint_steps"]:
        path=law_dir/f"checkpoint-{step:05d}.npz"
        receipt=path.with_suffix(".json")
        identity=dict(step=step,prefix_sha256=previous_digest,law=law,protocol_sha256=info["protocol_sha256"],
                      proposal_sha256=spec["sha256"])
        if receipt.is_file():
            saved=read(receipt)
            require(path.is_file() and sha(path)==saved["sha256"]
                    and all(saved[k]==v for k,v in identity.items()),"Checkpoint or its parent changed")
        else:
            # A completed atomic file can be re-used if the process stopped while sealing its receipt.
            start=perf_counter()
            if not path.is_file():
                sample(target,{**fit,"starts":fit["start_logits"]},cfg["proposal"],cfg["production_seeds"][law],
                       step,path,previous_path)
            with np.load(path,allow_pickle=False) as a:
                require(int(a["next_step"])==step and a["theta"].shape==(4,step,10)
                        and np.array_equal(a["starts"],fit["start_logits"]),"Incomplete formal checkpoint")
                cumulative=float(a["wall_seconds"])
                calls=int(a["likelihood_calls"])
            previous_time=float(read(previous_path.with_suffix(".json"))["wall_seconds"]) if previous_path else 0.
            saved=dict(identity,sha256=sha(path),likelihood_calls=calls,wall_seconds=cumulative,
                       segment_wall_seconds=cumulative-previous_time, receipt_overhead_seconds=perf_counter()-start,
                       peak_rss_gib=rss_gib(),confirmation_streams_opened=False)
            atomic_json(receipt,saved)
        print(f"{law} formal checkpoint {step}/{SETTINGS[-1]} per chain, calls={saved['likelihood_calls']}, "
              f"sampling_seconds={saved['wall_seconds']:.2f}",flush=True)
        previous_path,previous_digest=path,saved["sha256"]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--law",choices=("G","P"),required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    cfg,rev=register()
    directory=args.out/args.law
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/".run.lock").open("a") as locked:
        fcntl.flock(locked,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(cfg,rev,args.out,args.law)


if __name__=="__main__":
    main()
