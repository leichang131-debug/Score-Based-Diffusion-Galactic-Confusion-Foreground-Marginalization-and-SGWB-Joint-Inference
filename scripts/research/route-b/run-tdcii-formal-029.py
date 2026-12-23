#!/usr/bin/env python3
"""Produce and assess only the registered formal 02.9 cohorts."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import platform
import resource
import runpy
import shutil
import subprocess
import sys

import numpy as np

CONFIG = Path("configs/research/route-b/tdcii-v191-step029-formal.json")
SCRIPT = Path("scripts/research/route-b")
SEALED = {2612691904,2612691905}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def save(path,value):
    tmp=path.with_name("."+path.name+".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+"\n")
    tmp.replace(path)


def need(condition,message):
    if not condition:
        raise ValueError(message)


def registration():
    cfg=read(CONFIG)
    commit=subprocess.check_output(["git","log","-1","--format=%H","--",str(CONFIG)],text=True).strip()
    need(subprocess.check_output(["git","show",f"{commit}:{CONFIG}"])==CONFIG.read_bytes(),
         "Formal protocol must be committed before using its streams")
    remote=subprocess.check_output(["git","rev-parse","refs/remotes/origin/main"],text=True).strip()
    need(subprocess.run(["git","merge-base","--is-ancestor",commit,remote],check=False).returncode==0,
         "Formal protocol needs recorded ancestry on GitHub main")
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
        need(os.environ.get(key)=="1",f"Set {key}=1 before running")
    for name,digest in cfg["pinned_sha256"].items():
        need(sha(name)==digest,f"Frozen input changed {name}")
    b=Path(cfg["development_b"])
    path=b/"formal-029-sample-lock.json"
    lock=read(path)
    decision=read(b/"decision.json")
    need(sha(path)==cfg["sample_lock_sha256"] and lock==cfg["sample_lock"]
         and lock==decision["formal_sample_size_lock"] and decision["eligible_for_formal_02_9"]
         and not lock["executed"],"Sample-size authority from development B")
    need(cfg["phase_policy"]["allow_generation"]==["formal_02_9"]
         and all(cfg["phase_policy"]["sampling"].values())
         and set(cfg["sealed_streams"]["item_03_and_later"])==SEALED,
         "Formal 02.9 is the only permitted data stage")
    namespaces=list(cfg["streams"].values())
    need(cfg["streams"]==lock["formal_streams"] and len(set(namespaces))==len(namespaces)
         and not set(namespaces)&SEALED and cfg["sealed_streams"]["unused_formal_stress"]==cfg["streams"]["stress"],
         "Formal stream isolation")
    need([lock[name] for name in ("physical_centers","physical_pairs_per_center","mixture_centers","mixture_repeats",
                                  "physical_dimension","bootstrap_resamples")]==[512,32,64,16,60,16000]
         and cfg["statistics"]["methods"]==[lock["risk_interval"]]
         and cfg["statistics"]["risk_margins"]==lock["physical_risk_margins"],
         "Only the signed formal sample size and statistic")
    return cfg,dict(protocol_commit=commit,protocol_sha256=sha(CONFIG),remote_registration_ancestor=remote,
                    active_stream="formal_02_9",formal_02_9_stream_opened=True,
                    reserved_item_03_opened=False,formal_stress_stream_opened=False,
                    sampling=cfg["phase_policy"]["sampling"])


def init(root,receipt):
    root.mkdir(parents=True,exist_ok=True)
    path=root/"registration.json"
    if path.exists():
        old=read(path)
        need({k:v for k,v in old.items() if k!="remote_registration_ancestor"}
             =={k:v for k,v in receipt.items() if k!="remote_registration_ancestor"},
             "Existing output belongs to another registration")
    else:
        save(path,receipt)


def mixture(root,cfg,digest):
    from scipy.spatial import cKDTree
    from tdcii_budget_data import archive

    path=root/"mixture.npz"
    receipt_path=root/"mixture-receipt.json"
    if receipt_path.exists():
        receipt=read(receipt_path)
        need(sha(path)==receipt["panel_sha256"] and digest==receipt["protocol_sha256"],
             "Existing formal mixture integrity")
        return
    stage=root/".mixture-implementation"
    stage.mkdir(exist_ok=True)
    # The open B implementation accepts an explicit set of mixture streams and
    # frozen weights. Here the only supplied streams are the formal lock's.
    generator=runpy.run_path(str(SCRIPT/"run-tdcii-risk-b.py"))["generate_mixture"]
    body=generator(stage,cfg,digest)
    formal=archive(stage/"mixture.npz")
    old=archive(Path(cfg["development_b"])/"mixture.npz")
    distance=float(cKDTree(old["q"]).query(formal["q"],p=np.inf)[0].min())
    dup=len(set(formal["observation_hashes"])&set(old["observation_hashes"]))
    need(distance>cfg["physical"]["near_duplicate_prior_fraction"] and dup==0,
         "Formal known mixture duplicates development B")
    tmp=path.with_name(".mixture-publish.npz")
    shutil.copyfile(stage/"mixture.npz",tmp)
    tmp.replace(path)
    body.update(active_stream="formal_02_9",reserves_opened=False,formal_02_9_stream_opened=True,
                reserved_item_03_opened=False,development_b_distance=distance,
                development_b_duplicate_observations=dup,
                development_b_mixture_sha256=sha(Path(cfg["development_b"])/"mixture.npz"),
                formal_wrapper_sha256=sha(Path(__file__)))
    save(receipt_path,body)
    print(f"Formal 02.9 same-moment mixture complete. RMSE {body['rmse_nat']}; limit {body['limit_nat']:.6f}",flush=True)


def decide(root,cfg,registration_info):
    s=read(root/"screening.json")
    v=read(root/"independent-verification.json")
    p=read(root/"physical-receipt.json")
    m=read(root/"mixture-receipt.json")
    code=Path(__file__).parent
    digest=registration_info["protocol_sha256"]
    need(s["protocol_sha256"]==v["protocol_sha256"]==p["protocol_sha256"]==m["protocol_sha256"]==digest,
         "Formal result and independent replay identity")
    need(v["passed"] and v["verifier_sha256"]==sha(code/"verify-tdcii-formal-029.py"),
         "Independent verifier provenance")
    evidence=("registration.json","physical.npz","physical-receipt.json","moment-tail-diagnostics.npz",
              "mixture.npz","mixture-receipt.json","screening.json","screening-statistics.npz","risk-and-tail-diagnostics.json")
    need(set(evidence)<=v["verified_file_sha256"].keys(), "Independent file coverage")
    for file,checksum in v["verified_file_sha256"].items():
        need(sha(root/file)==checksum,f"File changed after independent verification {file}")
    passed=all(s["gates"].values())
    need(passed==s["passed_statistical_screen"]==v["independent_admission"],
         "Primary and independent acceptance disagree")
    need(m["passed"]==s["gates"]["mixture_two_seeds"],"Mixture primary acceptance discrepancy")
    resident=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**30 if sys.platform=="darwin" else 2**20)
    peak=max(resident,*(data.get("peak_rss_gib",0.) for data in (p,s,v)))
    physical_wall=max(p["run_seconds"],p["library_seconds"]+sum(p["center_compute_seconds"].values()))
    parts=dict(physical=physical_wall,mixture=m["seconds"],
               statistics=s["wall_seconds"],independent_replay=v["elapsed_seconds"])
    wall=sum(parts.values())
    resource_gate=peak<=cfg["cost"]["peak_rss_gib"] and wall<=cfg["cost"]["development_wall_seconds"]
    complete=passed and resource_gate
    files=sorted(x for x in root.rglob("*") if x.is_file()
                 and not any(k.startswith(".") for k in x.relative_to(root).parts)
                 and x.name not in {"decision.json","README.md","SHA256SUMS"})
    result=dict(protocol_sha256=digest,protocol_commit=registration_info["protocol_commit"],
                formal_02_9_executed=True,formal_02_9_passed=complete,
                eligible_for_02_10=complete,step_02_10_executed=False,
                reserved_item_03_opened=False,formal_stress_stream_opened=False,
                sampling=registration_info["sampling"],independent_replay_passed=v["passed"],
                statistical_gates=s["gates"],resource_gate=resource_gate,
                aggregate_wall_seconds=wall,wall_components_seconds=parts,peak_rss_gib=peak,platform=platform.platform(),
                scope=cfg["scope"],denominators=cfg["design"],
                code_sha256={name:sha(code/name) for name in ("run-tdcii-formal-029.py","verify-tdcii-formal-029.py",
                                  "tdcii_formal_029_physical.py","tdcii_formal_029_statistics.py")},
                evidence_sha256={str(f.relative_to(root)):sha(f) for f in files})
    save(root/"decision.json",result)
    print(f"Formal 02.9 passed: {complete}; eligible for 02.10: {complete}.",flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("register","physical","mixture","screen","decide"))
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    cfg,rec=registration()
    init(args.out,rec)
    if args.stage=="register":
        print(json.dumps(rec,indent=2))
    elif args.stage=="physical":
        from tdcii_formal_029_physical import generate_physical
        generate_physical(args.out,cfg,rec["protocol_sha256"])
    elif args.stage=="mixture":
        mixture(args.out,cfg,rec["protocol_sha256"])
    elif args.stage=="screen":
        from tdcii_formal_029_statistics import screen
        screen(args.out,cfg,rec["protocol_sha256"])
    else:
        decide(args.out,cfg,rec)


if __name__=="__main__":
    main()
