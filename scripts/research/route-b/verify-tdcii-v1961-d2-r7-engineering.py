"""Independent check of fixed engineering denominators, shadows, and R7 Gram bounds."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import runpy
from statistics import median

SRC = Path("scripts/research/route-b")
RES = Path("results/research/route-b")
CFG = Path("configs/research/route-b/v1961-d2-round7")


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()) if path.suffix==".gz" else path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_gram(folder):
    data=read(folder/"gram.json")
    new,old=data["witness_rows"],data["old"]["rows"]
    require(len(new)==300 and len(old)==816,"Gram denominators")
    require(bool(data["coupling_rejected"]),"Missing unsupported geometry rejection")
    inherited=all(x["passed"] and x["bound"]<=x["tau"] for x in old)
    qualified=all(x["passed"] and max(x["bound"],x["measurement"])<=x["tau"] for x in new)
    maximum=max(x["bound"]/x["tau"] for x in new)
    require(math.isclose(maximum,data["maximum_probe_bound_over_tau"],rel_tol=1e-14),"Gram budget")
    require(any(x["box_change"] for x in new) and any(x["hinge_change"] for x in new),"Missing transitions")
    require(data["passed"]==(inherited and qualified),"Gram decision")
    return dict(passed=data["passed"], old_cases=len(old), new_cases=len(new),max_new_bound_fraction=maximum)


def verify_optimizer(data, arms, verify):
    groups=("mixed","strong")
    require(data["checkpoint_step"]==11 and set(data["panels"])==set(groups),"Checkpoint suite")
    rejects={(g,arm,key) for g in groups for arm in arms for key in ("arm","key")}
    require(set(map(tuple,data["negative_tests"]))==rejects and len(data["negative_tests"])==24,"Wrong negative tests")
    n=0
    for g,panel in data["panels"].items():
        require(list(panel["arms"])==arms and list(data["fresh_process_recovery"][g])==arms,"Optimizer roster")
        require(all(data["fresh_process_recovery"][g].values()),"Failed recovery")
        for run in panel["arms"].values():
            verify["run_trace"](run)
            n+=run["updates"]
    require(n==288 and data["passed"],"Wrong engineering decision")
    return dict(updates=n, exact_restart_cases=12, rejected_tests=24)


def verify_shadow(folder,sub,verify):
    shadow=read(folder/"shadow.json.gz")
    report=read(folder/"shadow-summary.json")
    require(digest(folder/"shadow.json.gz")==report["trace"],"Shadow evidence checksum")
    old=read(RES/"v194-step065a-d2-round3/weak-development.json")["families"]
    strong=read(RES/"v1961-first-parallel/d2/development.json.gz")["families"]["strong"]
    prior={x["episode_id"]:x for k in ("sparse_weak","mixed_weak") for x in old[k]}
    prior.update({x["episode_id"]:x for x in strong})
    require(len(shadow)==len(prior)==84,"Shadow denominator")
    stats={}
    for row in shadow:
        archived=prior.pop(row["episode_id"])
        require(row["panel"]==archived["paired_input_sha256"] and
                row["baseline"]==archived["arms"]["baseline"]["terminal_sha256"],"Opened fixture fingerprint")
        states={"step0","step12"}
        if row["family"]!="strong":
            states.add("step0_1.5x_weak")
        require({x["state"] for x in row["cases"]}==states and len(row["cases"])==len(states),
                "Shadow checkpoint states")
        for snapshot in row["cases"]:
            require(list(snapshot["arms"])==sub["arms"],"Shadow arm roster")
            base=snapshot["arms"]["baseline"]["after"]
            for name,item in snapshot["arms"].items():
                verify["guards"](item["trace"])
                after=item["after"]
                gain=24*(base["excess"]-after["excess"])/max(base["excess"],1e-12)
                ni=all(after[k]-base[k]<=max(.01*base[k],1e-4) for k in
                       ("undershoot","all_probe","weak_probe","full_tensor"))
                require(math.isclose(gain,item["gain"],rel_tol=1e-10,abs_tol=1e-13) and ni==item["ni"],
                        "Shadow gain or noninferiority")
                stats.setdefault((row["family"],snapshot["state"],name),[]).append((gain,ni))
    require(not prior and sum(map(len,stats.values()))==report["updates"]==1440 and report["safe"],
            "Incomplete shadow suite")
    eligible=set(sub["priority"])
    for r in report["summary"]:
        points=stats.pop((r["family"],r["state"],r["arm"]))
        m=median(x[0] for x in points)
        f=sum(g>0 for g,_ in points)/len(points)
        fail=sum(not ok for _,ok in points)
        passed=m>=.01 and f>=.5 and fail==0
        require(len(points)==r["n"] and math.isclose(m,r["median"],rel_tol=1e-10,abs_tol=1e-13)
                and f==r["positive_fraction"] and fail==r["ni_failures"] and passed==r["passed"],
                "Shadow summary")
        if r["family"]=="mixed_weak" and not passed:
            eligible.discard(r["arm"])
    require(not stats and set(report["eligible"])==eligible and report["passed"]==bool(eligible),"Shadow admission")
    return dict(eligible=list(report["eligible"]),fixtures=84, updates=1440)


def main(folder):
    sub=read(CFG/"d2/protocol.json")
    decision=read(folder/"decision.json")
    gram=verify_gram(folder)
    check=runpy.run_path(str(SRC/"verify-tdcii-v1961-d2-round6.py"))
    opt, shadows=None,None
    if (folder/"engineering.json").exists():
        opt=verify_optimizer(read(folder/"engineering.json"),sub["arms"],check)
    if (folder/"shadow-summary.json").exists():
        shadows=verify_shadow(folder,sub,check)
    require(not decision["development_opened"] or (gram["passed"] and opt and shadows and shadows["eligible"]),
            "Development gate")
    return dict(gram=gram,optimizer=opt,shadow=shadows)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory",type=Path)
    print(json.dumps(main(ap.parse_args().directory),indent=2,allow_nan=False))
