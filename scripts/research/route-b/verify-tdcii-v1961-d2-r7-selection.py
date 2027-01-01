"""Offline audit of R7 keys, update traces and original statistical decision."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np

CFG = Path("configs/research/route-b/v1961-d2-round7")
SRC = Path("scripts/research/route-b")
RES = Path("results/research/route-b")
FAMILIES = ("exact_zero", "sparse_weak", "mixed_weak", "strong")
PIN = "febbb5c871c2aa675f622a749461d3a0a963cabef26608afc2e5c14f7fc59398"


def read(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix==".gz" else raw)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def need(test, msg):
    if not test:
        raise ValueError(msg)


def keys_used():
    archives = [RES/f"v194-step065a-d2-round{r}/weak-development.json" for r in (3,4)]
    archives += [RES/"v196-first-parallel/d2-round5/development.json.gz",
                 RES/"v1961-first-parallel/d2/development.json.gz"]
    previous = [r for path in archives for g in read(path)["families"].values() for r in g]
    return {r["episode_seed"] for r in previous}, {r["paired_input_sha256"] for r in previous}


def units(sub, phase, replicas):
    old = read(CFG.parent/"v1961-first-parallel/d2/protocol.json")["training"]
    streams = sub["streams"]
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([streams["root"],streams[phase]])))
    for family in FAMILIES:
        weak = old["weak_H"] if family in FAMILIES[1:3] else (0.,)
        strong = old["strong_H"] if family in FAMILIES[2:] else (0.,)
        idx = 0
        for angle in old["overlap_angles"]:
            for w in weak:
                for s in strong:
                    for rep in range(replicas):
                        key = int(rng.integers(0,2**63,dtype=np.int64))
                        yield family,f"{family}-{idx:03d}-{rep:02d}","|".join(f"{x:.12g}" for x in (angle,w,s)),rep,key
                    idx += 1


def check_runs(path, sub, phase, replicas, arms, seen, fingerprints, verifier):
    data = read(path)
    roster = data["families"]
    need(set(roster)==set(FAMILIES),"Wrong families")
    lines = [(f,r) for f in FAMILIES for r in roster[f]]
    n, cap = 0, 0.
    for expected,(f,row) in zip(units(sub,phase,replicas),lines,strict=True):
        entry = f,row["episode_id"],row["cell"],row["replica"],row["episode_seed"]
        need(entry==expected,"Wrong episode or key")
        sha = row["paired_input_sha256"]
        need(entry[-1] not in seen and sha not in fingerprints,"Duplicate input")
        seen.add(entry[-1])
        fingerprints.add(sha)
        table = row["arms"]
        need(list(table)==arms,"Wrong arm roster")
        for arm in arms:
            cap = max(cap,verifier["run_trace"](table[arm]))
            n += table[arm]["updates"]
    need(n==len(lines)*24*len(arms)==data["updates"],"Wrong number of updates")
    return roster,n,cap


def audit(out):
    child = CFG/"d2/protocol.json"
    need(digest(child)==PIN,"Wrong freeze")
    sub,parent = read(child),read(CFG/"protocol.json")
    need(sub["held"]==parent["restrictions"],"Scope")
    for pinset in (sub["inputs_sha256"],parent["inputs_sha256"]):
        for path, fingerprint in pinset.items():
            need(digest(Path(path))==fingerprint,path)
    dec = read(out/"decision.json")
    dev, conf = (out/(f+".json.gz") for f in ("development","confirmation"))
    no_runs = dict(protocol=PIN,development_updates=0,confirmation_updates=0,
                   confirmation_passed=False,locked=None)
    if not dev.is_file():
        need(not conf.exists() and dec["locked"] is None and not dec["development_opened"]
             and not dec["confirmation_opened"],"Phase opened without a result")
        return no_runs
    shadow = read(out/"shadow-summary.json")
    eligible = shadow["eligible"]
    need(shadow["passed"] and dec["engineering_passed"] and eligible,"Development without admission")
    need(set(eligible)<=set(sub["priority"]), "Wrong eligible arm")
    keys,printset = keys_used()
    engineering = read(out/"engineering.json")
    keys.update(r["key"] for r in engineering["panels"].values())
    printset.update(r["panel"] for r in engineering["panels"].values())
    verify = runpy.run_path(str(SRC/"verify-tdcii-v1961-d2-round6.py"))
    compare = runpy.run_path(str(SRC/"tdcii_v194_d2_r3_selection.py"))
    rows,steps,peak = check_runs(dev,sub,"development",2,sub["arms"],keys,printset,verify)
    need(steps==12960 and dec["development_opened"],"Wrong budget")
    spec = parent["acceptance"]

    def judge(rows,arm):
        output = compare["comparison"](rows,spec,arm)
        ind = verify["evaluate"](rows,arm,output)
        need(ind["power_repeats"]==compare["planning_n"](spec,output),"Power")
        return ind

    recorded = read(out/"selection.json")
    need(recorded["eligible"]==eligible and recorded["safe"] and recorded["dev"]==digest(dev)
         and recorded["locked"]==dec["locked"],"Recorded selection")
    scores = {a:judge(rows,a) for a in sub["priority"]}
    for arm in scores:
        result = compare["comparison"](rows,spec,arm)
        need(result==recorded["tests"][arm]["measure"] and
             scores[arm]["power_repeats"]==recorded["tests"][arm]["replicates"],
             "Selection output or denominators changed")
    lock = next((a for a in sub["priority"] if a in eligible and not scores[a]["failed"]
                 and scores[a]["power_repeats"] is not None),None)
    need(dec["locked"]==lock,"Incorrect lock")
    verification, confirm_steps = None, 0
    if lock is None:
        need(not conf.exists() and not dec["confirmation_opened"],"Independent stream opened")
    else:
        need(conf.exists() and dec["confirmation_opened"],"Locked arm lacks independent data")
        rows,confirm_steps,_ = check_runs(conf,sub,"confirmation",scores[lock]["power_repeats"],
                                         ["baseline","uniform",lock],keys,printset,verify)
        verification = judge(rows,lock)
    return dict(protocol=PIN, development_updates=steps, max_gradient_fraction=peak, eligible=eligible,
                scores=scores, locked=lock, confirmation_updates=confirm_steps, confirmation_metrics=verification,
                confirmation_passed=bool(verification and not verification["failed"]))


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("directory",type=Path)
    print(json.dumps(audit(a.parse_args().directory),indent=2,allow_nan=False))
