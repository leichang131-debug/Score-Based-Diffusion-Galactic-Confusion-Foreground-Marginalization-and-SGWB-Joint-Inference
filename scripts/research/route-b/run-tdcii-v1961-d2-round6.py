"""v1.9.6.1 synthetic qualification, guarded six-way screen, optional single confirmation."""
import argparse
import gzip
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
from time import process_time
from types import FunctionType

import numpy as np
import torch

from tdcii_v194_d2_r2_common import digest, read_json, write_json, require
from tdcii_v194_d2_r3_selection import comparison, planning_n
import tdcii_v1961_d2_gram as gram

SCRIPTS = Path("scripts/research/route-b")
ROOT = Path("results/research/route-b")
HERE = Path(__file__).resolve().parent
r5 = runpy.run_path(str(SCRIPTS/"run-tdcii-v196-d2-round5.py"))
fixture = runpy.run_path(str(SCRIPTS/"verify-tdcii-v194-d2-r4-feasible.py"))
bindings = runpy.run_path(str(HERE/"run-tdcii-v1961-d2-gram.py"))
PIN = bindings["PIN"]
ARMS = ("baseline","uniform","A","B","C","D")
METHOD = dict(zip(ARMS,ARMS[:2]+("stratified_one_sided","stratified_symmetric")*2,strict=True))
WEAK = ("sparse_weak","mixed_weak")
R3 = ROOT/"v194-step065a-d2-round3/weak-development.json"


def reuse(name, **scope):
    """R5 arithmetic, editor-local constants only. No alteration of historical modules."""
    fn = r5[name]
    return FunctionType(fn.__code__,{**fn.__globals__,**scope},name,fn.__defaults__,fn.__closure__)


update = reuse("update",METHOD=METHOD,CANDIDATES=ARMS[1:])
# No R5 feasible-bias arm in R6. Disable its position in the old initializer.
train = reuse("train",ARMS=(*ARMS[:4],None),update=update)


def match(src,p,cfg,panel,arms,has_weak):
    """Use the original symmetric head once; never rematch on hinge or at t=12."""
    masks = panel.masks
    weak = masks["weak"]
    g = panel.gram.numpy()
    require(weak.sum()==16 and np.array_equal(weak[:128],weak[128:]) and
            not np.any(g[np.ix_(weak,~weak)]),"Gram outside registered disjoint supports")
    q = panel.fit_q[METHOD["B"]].numpy()
    b = panel.truth[:6].reshape(6,256).numpy()
    require(np.array_equal(q,panel.fit_q[METHOD["A"]].numpy()),"Hinge rematched")
    raw = src["r4"]["fit_calibration"](
        src["r3"],src["engine"],panel,cfg,src["old"],src["r2"],
        ("baseline","uniform",METHOD["B"]),cfg["budget"]["original_caps"],has_weak)
    symmetric = raw.pop(METHOD["B"])
    for local, pair in ((False,"AB"),(True,"CD")):
        if not set(pair).intersection(arms):
            continue
        multipliers = np.zeros(256)
        rows = {}
        for block,mask in masks.items():
            x = symmetric["blocks"][block].copy()
            use_local = local and block=="weak"
            old,new,cap = gram.scales(q,b,mask,use_local)
            wanted = x["requested_scale"]
            gain = min(wanted,cap)
            multipliers[mask]=gain
            actual = (new if use_local else old)*gain
            require(actual<=.25,"Static cap")
            rows[block] = dict(x,scale=gain,maximum_scale=cap,cap_limited=wanted>cap,
                               initial_gradient_norm=gain*x["raw_gradient_norm"],
                               old_center_max=gain*old,local_max=gain*new,fit_scale_q_max=actual)
        result = dict(blocks=rows,scale=multipliers.tolist(),
                      reference_gradient_norm=symmetric["reference_gradient_norm"],
                      original_gradient_norm_by_block=symmetric["original_gradient_norm_by_block"])
        raw.update({arm:result for arm in pair if arm in arms})
    return raw


def check_gram(out,cfg):
    lock = read_json(out/"gram-lock.json")
    receipt = read_json(out/"gram.json")
    require(lock["protocol"]==PIN and receipt["lock"]==digest(out/"gram-lock.json")
            and lock["seed"]==[cfg["streams"][k] for k in ("root","gram")]
            and all(digest(HERE/file)==sha for file,sha in lock["code"].items())
            and receipt["passed"] and len(receipt["rows"])==816 and
            all(x["passed"] and x["bound"]<=x["tau"] for x in receipt["rows"]),"Invalid Gram receipt")
    return dict(protocol=PIN,runner=digest(__file__),gram=digest(out/"gram.json"),
                archive=digest(R3),streams=cfg["streams"])


def engineering(args,src,cfg):
    key = int(r5["rng"](cfg,"engineering").integers(0,2**63,dtype=np.int64))
    panel = r5["make_panel"](src,cfg,(.49,3e-7,.16),key)
    cal = match(src,None,cfg,panel,ARMS,True)
    def binding(arm):
        return dict(code=digest(__file__),lock=digest(args.out/"training-lock.json"),
                    arm=arm,key=key,panel=panel.fingerprint,calibration=cal[arm])
    if args.resume:
        replay,refused = {},[]
        for arm in ARMS:
            cp = args.resume/(arm+".pt")
            replay[arm] = train(src,cfg,panel,arm,cal[arm],binding(arm),cp,True)
            for change in ({"arm":"invalid"},{"key":key+1}):
                try:
                    train(src,cfg,panel,arm,cal[arm],dict(binding(arm),**change),cp,True)
                except ValueError as exc:
                    require(str(exc)=="Wrong round-five checkpoint binding","Unrelated rejection")
                    refused.append([arm,*change])
                else:
                    raise ValueError("Wrong binding was accepted")
        write_json(args.resume/"restored.json",dict(replay=replay,refused=refused))
        return
    with tempfile.TemporaryDirectory(prefix="tdcii-round6-") as tmp:
        path = Path(tmp)
        direct = {a:train(src,cfg,panel,a,cal[a],binding(a),path/(a+".pt")) for a in ARMS}
        subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),str(args.out),
                        "--resume",str(path)],check=True)
        receipt = read_json(path/"restored.json")
        identical = {a:direct[a]==receipt["replay"][a] for a in ARMS}
        ok = len(receipt["refused"])==12 and all(identical.values()) and all(
            x["guards_passed"] and x["updates"]==24 and x["initialization"] is None
            for x in direct.values())
    result = dict(engineering_seed=key,panel=panel.fingerprint,checkpoint_step=11,calibration=cal,
                  fresh_process_recovery=identical,negative_tests=receipt["refused"],runs=direct,passed=ok)
    write_json(args.out/"engineering.json",result)
    return result


def safe(d):
    return (d["max_adam_bound_overrun"]<=0 and d["reference_ok"]
            and d["gradient_norm"]<=1e12 and d["added_gradient_fraction"]<=.25)


def shadow_case(src,cfg,panel,initial,t,stress,scenario,cal):
    restore = fixture["restore"]
    rt = src["engine"],src["r3"]
    response = None
    if stress:
        seed = restore(scenario,initial)
        response = fixture["perturb_weak"](*rt,seed,panel,cfg,1.5)
        initial = fixture["checkpoint"](seed)
    def observe(state):
        return fixture["observables"](*rt,state,panel,cfg,panel.masks["weak"])
    before = observe(restore(scenario,initial))
    arms = {}
    for arm in ARMS:
        st = restore(scenario,initial)
        trace = update(src,cfg,panel,arm,cal[arm],(st.model,st.optimizer,st.ema),t)
        result = observe(st)
        baseline = arms["baseline"]["after"] if arm!="baseline" else result
        arms[arm] = dict(after=result,trace=trace,safe=safe(trace),
                         gain=24*fixture["relative_gain"](baseline,result),
                         ni=fixture["passes_other"](baseline,result,cfg["acceptance"]))
    return dict(state=f"step{t}"+("_1.5x_weak" if stress else ""),stress=response,
                state_sha256=fixture["shared_digest"](scenario,initial,src["r2"]),before=before,arms=arms)


def shadow_one(src,cfg,family,row):
    r3,r2,engine,prior = (src[k] for k in ("r3","r2","engine","old"))
    panel = fixture["archived_episode"](r3,r2,prior,cfg,family,row,{})
    scenario = lambda:r3["initialize"](engine,panel,cfg,prior,r2)
    original = fixture["State"](*scenario())
    cal = match(src,None,cfg,panel,ARMS,True)
    cases=[]
    for t in range(24):
        if t in (0,12):
            checkpoint = fixture["checkpoint"](original)
            for stress in ([False,True] if t==0 else [False]):
                cases.append(shadow_case(src,cfg,panel,checkpoint,t,stress,scenario,cal))
        result = fixture["guarded_step"](engine,r3,original,panel,cfg,t,"baseline",{})
        require(result["passed"],"Historical guard changed")
    fingerprint = r2["parameter_digest"](original.model,original.ema,original.optimizer)
    require(fingerprint==row["arms"]["baseline"]["terminal_sha256"],"Original baseline changed")
    return dict(family=family,cell=row["cell"],seed=row["episode_seed"],episode_id=row["episode_id"],
                panel=panel.fingerprint,baseline=fingerprint,
                calibration={a:{k:v for k,v in m.items() if k!="scale"} for a,m in cal.items()},cases=cases)


def compressed(path,data):
    with path.open("xb") as fp, gzip.GzipFile(fileobj=fp, mode="wb",mtime=0) as gz:
        gz.write(json.dumps(data,allow_nan=False,separators=(",",":")).encode())


def shadow(args,src,cfg):
    archive = read_json(R3)["families"]
    rows = [shadow_one(src,cfg,f,row) for f in WEAK for row in archive[f]]
    require(len(set(x["panel"] for x in rows))==72,"Missing or repeated fit fixture")
    all_safe = all(arm["safe"] for x in rows for case in x["cases"] for arm in case["arms"].values())
    summary = []
    for fam,expected in zip(WEAK,(24,48),strict=True):
        for state in cfg["gate"]["shadow_states"]:
            for a in ARMS:
                aa = [case["arms"][a] for x in rows if x["family"]==fam
                      for case in x["cases"] if case["state"]==state]
                require(len(aa)==expected,"Missing shadow")
                med = float(np.median([x["gain"] for x in aa]))
                frac = float(np.mean([x["gain"]>0 for x in aa]))
                ni = sum(not x["ni"] for x in aa)
                summary.append(dict(family=fam,state=state,arm=a,n=len(aa),median=med,
                                    positive_fraction=frac,ni_failures=ni,
                                    passed=med>=.01 and frac>=.5 and ni==0 and all_safe))
    choices = [a for a in cfg["gate"]["priority"] if all(
        x["passed"] for x in summary if x["family"]=="mixed_weak" and x["arm"]==a)]
    artifact = args.out/"shadow.json.gz"
    compressed(artifact,rows)
    report = dict(safe=all_safe,eligible=choices,summary=summary,fixtures=len(rows),
                  updates=len(rows)*3*6,trace=digest(artifact),passed=bool(choices) and all_safe)
    write_json(args.out/"shadow-summary.json",report)
    return report


def sensitivity(rows,arm):
    out=[]
    for f in WEAK:
        for cell in sorted({x["cell"] for x in rows[f]}):
            d = [.99*x["arms"]["baseline"]["excess"]-x["arms"][arm]["excess"]
                 for x in rows[f] if x["cell"]==cell]
            w=.5/(12 if f=="sparse_weak" else 24)
            out.append(dict(family=f,cell=cell,variance=w*w*float(np.var(d,ddof=1))/len(d),replica_d=d))
    total=sum(x["variance"] for x in out)
    for x in out:
        x["share"]=x["variance"]/total if total else None
    return out


def screening(args,src,cfg,eligible,keys):
    for file in (ROOT/"v194-step065a-d2-round3/weak-development.json",
                 ROOT/"v194-step065a-d2-round4/weak-development.json",
                 ROOT/"v196-first-parallel/d2-round5/development.json.gz"):
        data = json.loads(gzip.decompress(file.read_bytes())) if file.suffix==".gz" else read_json(file)
        keys.update(x["episode_seed"] for f in data["families"].values() for x in f)
    train_phase = reuse("train_phase",train=train,calibrations=match,STAMP=PIN,__file__=__file__)
    dev,keys = train_phase(args,src,None,cfg,"development",ARMS,2,keys)
    require(dev["updates"]==12960,"Altered budget")
    safe_dev = all(x["guards_passed"] for f in dev["families"].values() for row in f for x in row["arms"].values())
    tests={}
    selected=None
    for arm in cfg["gate"]["priority"]:
        test = comparison(dev["families"],cfg["acceptance"],arm)
        n = planning_n(cfg["acceptance"],test)
        tests[arm] = dict(measure=test,replicates=n,sensitivity=sensitivity(dev["families"],arm))
        if selected is None and arm in eligible and safe_dev and test["passed"] and n is not None:
            selected=arm
    lock=args.out/"selection.json"
    write_json(lock,dict(protocol=PIN,eligible=eligible,safe=safe_dev,tests=tests,locked=selected,
                         dev=digest(args.out/"development.json")))
    if selected is None:
        return dict(development_opened=True,locked=None,confirmation_opened=False)
    require(read_json(lock)["dev"]==digest(args.out/"development.json"),"Changed development")
    arms = ("baseline","uniform",selected)
    confirm,_=train_phase(args,src,None,cfg,"confirmation",arms,tests[selected]["replicates"],keys)
    test=comparison(confirm["families"],cfg["acceptance"],selected)
    return dict(development_opened=True,locked=selected,selection=digest(lock),
                confirmation_opened=True,confirmation=test)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--resume",type=Path)
    args=parser.parse_args()
    cfg=bindings["inputs"]()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    lock=check_gram(args.out,cfg)
    src=r5["sources"]()
    path=args.out/"training-lock.json"
    if args.resume:
        require(read_json(path)==lock,"Changed R6 binding")
        engineering(args,src,cfg)
        return
    write_json(path,lock)
    t0=process_time()
    eng=engineering(args,src,cfg)
    print("Engineering",eng["passed"],flush=True)
    decision=dict(protocol=PIN,held=cfg["held"],gram_passed=True,engineering_passed=eng["passed"],
                  development_opened=False,confirmation_opened=False,locked=None,d3_allowed=False,
                  training_lock=digest(path),engineering=digest(args.out/"engineering.json"),
                  python=sys.version.split()[0],torch=torch.__version__,numpy=np.__version__)
    if eng["passed"]:
        sh=shadow(args,src,cfg)
        decision.update(shadow_eligible=sh["eligible"],shadow_safe=sh["safe"],
                        shadow=digest(args.out/"shadow-summary.json"))
        print("Single-step eligible",sh["eligible"],flush=True)
        if sh["passed"]:
            decision.update(screening(args,src,cfg,sh["eligible"],{eng["engineering_seed"]}))
    decision["driver_cpu_seconds_excluding_child"]=process_time()-t0
    write_json(args.out/"decision.json",decision)


if __name__=="__main__":
    main()
