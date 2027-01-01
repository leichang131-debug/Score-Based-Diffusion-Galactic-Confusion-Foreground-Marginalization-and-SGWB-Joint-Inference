"""Run round seven using the admitted synthetic axes and original optimizer."""
from collections import Counter
from copy import deepcopy
import argparse
import json
import gzip
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import process_time

import numpy as np
import torch

from tdcii_v194_d2_r2_common import require, digest, read_json, write_json
from tdcii_v194_d2_r3_selection import comparison, planning_n
from tdcii_v1961_d2_r7_gram import certify, probe_kernel
from tdcii_v1961_d2_gram import scales


PIN="febbb5c871c2aa675f622a749461d3a0a963cabef26608afc2e5c14f7fc59398"
BASE=Path("scripts/research/route-b")
R6=runpy.run_path(str(BASE/"run-tdcii-v1961-d2-round6.py"))
R5=R6["r5"]
FIXTURE=R6["fixture"]
REUSE=R6["reuse"]
ARMS=("baseline","uniform","D","balanced","null","probe")
CANDIDATES=ARMS[2:]
METHOD={**{a:a for a in ARMS[:2]},**dict.fromkeys(CANDIDATES,"stratified_symmetric")}
R6_RES=Path("results/research/route-b/v1961-first-parallel/d2")


def losses(core, rules, masses, engine, model, panel, cfg, step, arm, weights):
    # The original runner receives only its original q-shaped vector.
    terms, parts, mass, ratio=core(engine,model,panel,cfg,step,METHOD[arm],weights[:256] if weights.ndim else weights)
    if arm in ARMS[:3]:
        return terms,parts,mass,ratio
    indices=panel.schedule[1][step]
    prediction,_,_=masses(engine,model,panel,indices,cfg["d2"])
    weak=panel.masks["weak"]
    r=(prediction@panel.gram-panel.truth[indices].flatten(1))[:,weak]
    phi=r.clamp_min(0.).square()+rules["weak_negative_factor"]*r.clamp_max(0.).square()
    q=panel.fit_q["stratified_symmetric"][indices][:,weak]*weights[:256][weak]
    weak_part=(q*phi).sum(1).mean()
    if arm=="probe":
        difference=(prediction-panel.r7_fit_masses[indices])@panel.r7_fit_probe.T
        weak_part=rules["probe_weak_axis_multiplier"]*weak_part+weights[256]*difference.square().sum(1).mean()
    return terms,(weak_part,*parts[1:]),mass,ratio


def make_ops(src, rules):
    from functools import partial
    core=src["r3"]["losses"]
    r7_losses=partial(losses,core,rules,src["r3"]["model_masses"])
    overlaid={**src,"r3":{**src["r3"],"losses":r7_losses}}
    # R5's exact FP64 optimizer implementation is reused and independently
    # checks each Adam/EMA update. Identity METHOD routes arm name to our loss.
    update=REUSE("update",METHOD={k:k for k in ARMS},CANDIDATES=ARMS[1:])
    train=REUSE("train",ARMS=("unused","unused","unused","unused",None),update=update)
    return r7_losses,overlaid,update,train


def bind_probe(src,cfg,rules,panel):
    k=probe_kernel(panel.axes.numpy(),panel.masks["weak"],rules["probe_angle_rad"])
    n=cfg["training"]["fit_centers_per_episode"]
    # Panel is an immutable namedtuple. Attach only to the local training view.
    from types import SimpleNamespace
    values={field:getattr(panel,field) for field in panel.__dataclass_fields__}
    values.update(r7_fit_probe=torch.as_tensor(k,dtype=torch.float64),
                  r7_fit_masses=torch.as_tensor(panel.mass[:n].copy(),dtype=torch.float64))
    return SimpleNamespace(**values)


def calibration(src,cfg,rules,panel,r7_loss):
    r3,engine=src["r3"],src["engine"]
    n=cfg["training"]["fit_centers_per_episode"]
    labels=panel.truth[:n].reshape(n,256).numpy()
    weak=panel.masks["weak"]
    b=labels[:,weak]
    is_signal=bool(np.count_nonzero(b))
    out=R6["match"](src,None,cfg,panel,("baseline","uniform","D"),is_signal)
    # The calibration shares the fixed geometry and exactly the first fit batch.
    model,_,_=r3["initialize"](engine,panel,cfg,src["old"],src["r2"])
    params=tuple(model.parameters())
    coherent_norm, grad=r3["norm"],r3["grad"]
    q=panel.fit_q["stratified_symmetric"].numpy()
    _,_,outer_cap=scales(q,labels,weak,True)
    max_side=max(1.,rules["weak_negative_factor"])
    # Positive L=1, negative L=2. Bound the largest sign coefficient.
    static_cap=np.nextafter(outer_cap/max_side,0.).item()
    pair_rows=panel.gram.numpy()[np.ix_(weak,weak)].sum(axis=1)
    h=float((b/pair_rows).sum(1).mean())
    check_truth=float(panel.r7_fit_masses[:,weak].sum(1).mean())
    require(abs(h-check_truth)<=1e-12*max(1e-12,check_truth),"H from pair labels lost fit-only identity")
    fit_support=float(np.linalg.norm(b))
    h_cut=rules["lowest_fit_H_cutoff"]
    source_radius=max(1e-9,1e-4*np.linalg.norm(labels))*cfg["gram"]["weak_relative_radius"]
    h_radius=float(np.linalg.norm(1/pair_rows)*source_radius)
    exact_null=not is_signal
    if not exact_null:
        require(fit_support>source_radius and abs(h-h_cut)>h_radius,"Amplitude policy unstable under source bound")
    ultraweak=is_signal and h<h_cut
    default=out["D"]["blocks"]["weak"]
    probe_full=np.maximum(np.sum(labels*labels,axis=1),1e-12)
    terms,_,_,_=r7_loss(engine,model,panel,cfg,0,"baseline",torch.zeros(256,dtype=torch.float64))
    coherent=sum(coherent_norm(grad(w*value,params)) for w,value in zip(cfg["training"]["train_weights"],terms,strict=True))
    weak_unscaled=np.zeros(256)
    weak_unscaled[weak]=1.
    _,effect,_,_=r7_loss(engine,model,panel,cfg,0,"balanced",torch.from_numpy(weak_unscaled))
    raw=coherent_norm(grad(effect[0],params))
    for arm in CANDIDATES[1:]:
        desired=max(default["reference_gradient_norm"],rules["boost_coherent_fraction"]*coherent) if ultraweak else default["reference_gradient_norm"]
        if exact_null and arm in ("null","probe"):
            desired=rules["null_coherent_fraction"]*coherent
        value=min(desired/raw,static_cap) if raw else 0.
        weight=np.array(out["D"]["scale"],copy=True)
        weight[weak]=value
        info=dict(out["D"]["blocks"])
        info["weak"]=dict(scale=value,requested_scale=desired/raw if raw else None,
            maximum_scale=static_cap,desired_gradient_norm=desired,raw_gradient_norm=raw,
            matched_gradient_norm=raw*value,cap_limited=bool(raw and value<desired/raw),
            static_fraction=float(max_side*value/outer_cap*.25) if outer_cap else 0.,
            fit_H=h,fit_H_radius=h_radius,fit_null=exact_null,enhanced=ultraweak)
        if arm=="probe":
            zero=torch.zeros(257,dtype=torch.float64)
            zero[-1]=1.
            _,pp,_,_=r7_loss(engine,model,panel,cfg,0,arm,zero)
            pgrad=coherent_norm(grad(pp[0],params))
            pcap=np.nextafter(rules["probe_static_budget"]/float(np.max(probe_full)),0.).item()
            wanted=rules["probe_coherent_fraction"]*coherent if is_signal else 0.
            pvalue=min(wanted/pgrad,pcap) if pgrad else 0.
            normalized=rules["probe_weak_axis_multiplier"]*info["weak"]["static_fraction"]+pvalue*float(probe_full.max())
            require(normalized<=.25,"R7 combined static coefficient limit")
            info["probe_fit"]=dict(scale=pvalue,cap=pcap,matched_gradient_norm=pvalue*pgrad,
                                   requested_gradient_norm=wanted,max_pair_static=normalized)
            weight=np.r_[weight,pvalue]
        out[arm]=dict(out["D"],scale=weight.tolist(),blocks=info)
    return out


def record_weights(src,cfg,rules,panel,ops):
    overlay=bind_probe(src,cfg,rules,panel)
    return overlay,calibration(src,cfg,rules,overlay,ops[0])


def safe(g):
    return R6["safe"](g)


def run_engineering(args, src, cfg, rules, ops, program, lock):
    _, overlay, _, train=ops
    key=int(R5["rng"](cfg,"engineering").integers(0,2**63,dtype=np.int64))
    replay={}
    bad=[]
    for cell in ((.49,3e-7,.16),(.2,0.,.04)):
        panel,cal=record_weights(src,cfg,rules,R5["make_panel"](src,cfg,cell,key),ops)
        group="mixed" if cell[1] else "strong"
        def binding(arm):
            return dict(lock=lock,arm=arm,key=key,panel=panel.fingerprint,calibration=cal[arm])
        if args.resume:
            fresh={}
            for arm in ARMS:
                bind=binding(arm)
                checkpoint=args.resume/f"{group}-{arm}.pt"
                fresh[arm]=train(overlay,cfg,panel,arm,cal[arm],bind,checkpoint,True)
                for name in ("arm","key"):
                    patch={name:f"wrong-{arm}" if name=="arm" else key+1}
                    try:
                        train(overlay,cfg,panel,arm,cal[arm],dict(bind,**patch),checkpoint,True)
                    except ValueError as exc:
                        require(str(exc)=="Wrong round-five checkpoint binding","Unrelated negative test")
                        bad.append([group,arm,name])
                    else:
                        raise ValueError("Wrong resume identity was accepted")
            replay[group]=fresh
    if args.resume:
        write_json(args.resume/"resumed.json",dict(replayed=replay,negative=bad))
        return
    panels={}
    with TemporaryDirectory(prefix="tdcii-r7-opt-") as td:
        scratch=Path(td)
        for cell in ((.49,3e-7,.16),(.2,0.,.04)):
            panel,cal=record_weights(src,cfg,rules,R5["make_panel"](src,cfg,cell,key),ops)
            group="mixed" if cell[1] else "strong"
            st=process_time()
            values={}
            costs={}
            for arm in ARMS:
                bound=dict(lock=lock,arm=arm,key=key,panel=panel.fingerprint,calibration=cal[arm])
                start=process_time()
                values[arm]=train(overlay,cfg,panel,arm,cal[arm],bound,scratch/f"{group}-{arm}.pt")
                costs[arm]=process_time()-start
            panels[group]=dict(key=key,panel=panel.fingerprint,arms=values,cal=cal,costs=costs,cpu_seconds=process_time()-st)
        cmd=[sys.executable,"-B",str(program),"--protocol",str(args.protocol),"--out",str(args.out),
             "--resume",str(scratch)]
        subprocess.run(cmd,check=True)
        resumed=read_json(scratch/"resumed.json")
        recovery={group:{arm:row["arms"][arm]==resumed["replayed"][group][arm] for arm in ARMS}
                  for group,row in panels.items()}
    passed=all(all(c.values()) for c in recovery.values()) and len(resumed["negative"])==24
    passed=passed and all(v["guards_passed"] and v["updates"]==24 and v["initialization"] is None
                          for panel in panels.values() for v in panel["arms"].values())
    result=dict(panels=panels,fresh_process_recovery=recovery,negative_tests=resumed["negative"],
                checkpoint_step=11,passed=passed)
    write_json(args.out/"engineering.json",result)
    return result


def shadow_case(src, cfg, panel, ops, calibration, scenario, initial, t, stress, family):
    _, overlaid, update, _=ops
    restore=FIXTURE["restore"]
    use=initial
    response=None
    if stress:
        state=restore(scenario,use)
        response=FIXTURE["perturb_weak"](src["engine"],src["r3"],state,panel,cfg,1.5)
        use=FIXTURE["checkpoint"](state)
    def view(state):
        return FIXTURE["observables"](src["engine"],src["r3"],state,panel,cfg,panel.masks["weak"])
    first=restore(scenario,use)
    before=view(first)
    arms={}
    for arm in ARMS:
        state=restore(scenario,use)
        g=update(overlaid,cfg,panel,arm,calibration[arm],(state.model,state.optimizer,state.ema),t)
        value=view(state)
        b=arms["baseline"]["after"] if arm!="baseline" else value
        rec=dict(after=value, trace=g, safe=safe(g), gain=24*FIXTURE["relative_gain"](b,value),
                 ni=FIXTURE["passes_other"](b,value,cfg["acceptance"]))
        if family=="strong":
            metric=src["r3"]["readout"](src["engine"],state.ema,panel,cfg)["strong_null_probe"]
            rec["null_readout_max"]=max(metric)
        arms[arm]=rec
    return dict(state=f"step{t}"+("_1.5x_weak" if stress else ""),stress=response,before=before,arms=arms,
                state_sha256=FIXTURE["shared_digest"](scenario,use,src["r2"]))


def open_shadow(args,src,cfg,rules,ops):
    weak=read_json(R6["R3"])["families"]
    strong=load_gz(R6_RES/"development.json.gz")["families"]["strong"]
    roster={f:weak[f] for f in R6["WEAK"]}
    roster["strong"]=strong
    rows=[]
    for family, cases in roster.items():
        for row in cases:
            panel=FIXTURE["archived_episode"](src["r3"],src["r2"],src["old"],cfg,family,row,{})
            panel,cal=record_weights(src,cfg,rules,panel,ops)
            scenario=lambda:src["r3"]["initialize"](src["engine"],panel,cfg,src["old"],src["r2"])
            first=FIXTURE["State"](*scenario())
            output=[]
            for step in range(24):
                if step in (0,12):
                    saved=FIXTURE["checkpoint"](first)
                    tests=(False,True) if step==0 and family!="strong" else (False,)
                    for stress in tests:
                        output.append(shadow_case(src,cfg,panel,ops,cal,scenario,saved,step,stress,family))
                g=FIXTURE["guarded_step"](src["engine"],src["r3"],first,panel,cfg,step,"baseline",{})
                require(g["passed"],"Historical guard changed")
            identity=src["r2"]["parameter_digest"](first.model,first.ema,first.optimizer)
            require(identity==row["arms"]["baseline"]["terminal_sha256"],"Archived baseline numeric drift")
            rows.append(dict(family=family,cell=row["cell"],seed=row["episode_seed"],episode_id=row["episode_id"],
                             panel=panel.fingerprint,baseline=identity,cases=output))
    require(len(rows)==84 and len({r["panel"] for r in rows})==84,"Wrong open shadow roster")
    all_safe=all(a["safe"] for row in rows for case in row["cases"] for a in case["arms"].values())
    summary=[]
    for family,count in (("sparse_weak",24),("mixed_weak",48),("strong",12)):
        states=cfg["gate"]["shadow_states"] if family!="strong" else ("step0","step12")
        for state in states:
            for arm in ARMS:
                items=[case["arms"][arm] for r in rows if r["family"]==family
                       for case in r["cases"] if case["state"]==state]
                require(len(items)==count,"Incomplete R7 shadow")
                median=float(np.median([x["gain"] for x in items]))
                fraction=float(np.mean([x["gain"]>0. for x in items]))
                failed=sum(not x["ni"] for x in items)
                summary.append(dict(family=family,state=state,arm=arm,n=count,median=median,
                    positive_fraction=fraction,ni_failures=failed,
                    passed=median>=.01 and fraction>=.5 and failed==0 and all_safe))
    eligible=[arm for arm in CANDIDATES if all(r["passed"] for r in summary
                                            if r["family"]=="mixed_weak" and r["arm"]==arm)]
    path=args.out/"shadow.json.gz"
    save_gz(path,rows)
    status=dict(safe=all_safe,eligible=eligible,passed=bool(eligible) and all_safe,fixtures=len(rows),
                updates=sum(len(row["cases"])*6 for row in rows),summary=summary,trace=digest(path))
    write_json(args.out/"shadow-summary.json",status)
    return status


def load_gz(path):
    with gzip.open(path,"rt") as f:
        return json.load(f)


def save_gz(path, data):
    R6["compressed"](path,data)


def train_screen(args,src,cfg,rules,ops,phase,arms,repeats,denied,lock):
    _, overlaid, _, train=ops
    roster={name:[] for name in R5["FAMILIES"]}
    fingerprints=set()
    used=set()
    all_start=process_time()
    for family,_,cell,replica,episode,key in R5["episode_keys"](cfg,phase,repeats):
        require(key not in denied and key not in used,"Duplicated episode seed")
        used.add(key)
        start=process_time()
        panel,cal=record_weights(src,cfg,rules,R5["make_panel"](src,cfg,cell,key),ops)
        require(panel.fingerprint not in fingerprints,"Duplicated panel")
        fingerprints.add(panel.fingerprint)
        cal_cpu=process_time()-start
        result={}
        costs={}
        for arm in arms:
            bound=dict(phase=phase,arm=arm,key=key,panel=panel.fingerprint,cal=cal[arm],lock=lock)
            start=process_time()
            result[arm]=train(overlaid,cfg,panel,arm,cal[arm],bound,None)
            costs[arm]=process_time()-start
        row=dict(episode_id=episode,cell="|".join(f"{x:.12g}" for x in cell),replica=replica,
                 episode_seed=key,paired_input_sha256=panel.fingerprint,
                 calibration={a:{k:v for k,v in cal[a].items() if k!="scale"} for a in arms},
                 arms=result,cpu_seconds_by_arm=costs,calibration_cpu_seconds=cal_cpu)
        roster[family].append(row)
    expected={name:count//2*repeats for name,count in zip(R5["FAMILIES"],(6,24,48,12),strict=True)}
    require({f:len(x) for f,x in roster.items()}==expected,"Altered development denominator")
    require(all(set(Counter(row["cell"] for row in rows).values())=={repeats} for rows in roster.values()),
            "Incomplete cells")
    updates=sum(a["updates"] for x in roster.values() for row in x for a in row["arms"].values())
    require(updates==sum(expected.values())*len(arms)*24,"Run budget changed")
    data=dict(phase=phase,protocol=PIN,stream_key=[cfg["streams"]["root"],cfg["streams"][phase]],
              protocol_sha256=PIN,arms=list(arms),repeats=repeats,families=roster,episode_counts=expected,
              cpu_seconds=process_time()-all_start,updates=updates)
    save_gz(args.out/f"{phase}.json.gz",data)
    return data,used


def read_inputs(args):
    require(digest(args.protocol)==PIN,"R7 subprotocol drift")
    spec=read_json(args.protocol)
    for file,pin in (spec["inputs_sha256"]|spec["parent_protocol"]).items():
        require(digest(file)==pin,"Pinned input drift "+file)
    cfg=R6["bindings"]["inputs"]()
    cfg=deepcopy(cfg)
    cfg["streams"]=spec["streams"]
    require(spec["arms"]==list(ARMS) and spec["priority"]==list(CANDIDATES),"Unregistered R7 arms")
    require(len(set(cfg["streams"].values()))==5,"Shared R7 random stream")
    return cfg,spec


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--resume",type=Path)
    args=parser.parse_args()
    cfg,spec=read_inputs(args)
    rules=spec["loss"]
    program=Path(__file__).resolve()
    args.out.mkdir(exist_ok=True,parents=True)
    binding=dict(parent=spec["parent_protocol"],protocol=PIN,runner=digest(program),
                 gram_module=digest(program.parent/"tdcii_v1961_d2_r7_gram.py"),streams=spec["streams"])
    path=args.out/"execution-lock.json"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.resume:
        require(read_json(path)==binding,"Altered checkpoint binding")
        src=R5["sources"]()
        run_engineering(args,src,cfg,rules,make_ops(src,rules),program,digest(path))
        return
    write_json(path,binding)
    t0=process_time()
    seed=[cfg["streams"]["root"],cfg["streams"]["gram"]]
    report=certify(cfg,rules,seed)
    report.update(protocol=PIN,seed=seed,cpu_seconds=process_time()-t0,binding=digest(path))
    write_json(args.out/"gram.json",report)
    print("Gram",report["passed"],report["maximum_probe_bound_over_tau"],flush=True)
    decision=dict(protocol=PIN,gram_passed=report["passed"],engineering_passed=False,
                  development_opened=False,confirmation_opened=False,locked=None,
                  candidate_independently_confirmed=False,d3_allowed=False,held=spec["held"],
                  files={},numpy=np.__version__,torch=torch.__version__,python=sys.version.split()[0])
    if report["passed"]:
        src=R5["sources"]()
        ops=make_ops(src,rules)
        eng=run_engineering(args,src,cfg,rules,ops,program,digest(path))
        print("Engineering Adam and restart",eng["passed"],flush=True)
        if eng["passed"]:
            sh=open_shadow(args,src,cfg,rules,ops)
            decision.update(shadow_eligible=sh["eligible"],shadow_safe=sh["safe"])
            decision["engineering_passed"]=sh["passed"]
            print("Shadow",sh["eligible"],flush=True)
            if sh["passed"]:
                denied={row["key"] for row in eng["panels"].values()}
                archived=[R6["R3"],R6["ROOT"]/"v194-step065a-d2-round4/weak-development.json",
                          R6["ROOT"]/"v196-first-parallel/d2-round5/development.json.gz",R6_RES/"development.json.gz"]
                for p in archived:
                    data=load_gz(p) if p.suffix==".gz" else read_json(p)
                    denied.update(row["episode_seed"] for rows in data["families"].values() for row in rows)
                dev,used=train_screen(args,src,cfg,rules,ops,"development",ARMS,2,denied,digest(path))
                require(dev["updates"]==spec["gates"]["updates"],"Changed total budget")
                decision["development_opened"]=True
                safe_dev=all(a["guards_passed"] for x in dev["families"].values() for r in x for a in r["arms"].values())
                measures={}
                choose=None
                for arm in CANDIDATES:
                    stats=comparison(dev["families"],cfg["acceptance"],arm)
                    n=planning_n(cfg["acceptance"],stats)
                    measures[arm]=dict(measure=stats,replicates=n,sensitivity=R6["sensitivity"](dev["families"],arm))
                    if choose is None and arm in sh["eligible"] and safe_dev and stats["passed"] and n is not None:
                        choose=arm
                lock=args.out/"selection.json"
                write_json(lock,dict(protocol=PIN,eligible=sh["eligible"],safe=safe_dev,tests=measures,
                                     locked=choose,dev=digest(args.out/"development.json.gz")))
                decision.update(locked=choose,development_updates=dev["updates"],confirmation_opened=False)
                if choose:
                    require(read_json(lock)["dev"]==digest(args.out/"development.json.gz"),"Changed locked development")
                    conf,_=train_screen(args,src,cfg,rules,ops,"confirmation",("baseline","uniform",choose),
                                        measures[choose]["replicates"],denied|used,digest(lock))
                    measure=comparison(conf["families"],cfg["acceptance"],choose)
                    write_json(args.out/"confirmation-assessment.json",measure)
                    decision.update(confirmation_opened=True,candidate_independently_confirmed=measure["passed"])
    decision.update(files={p.name:digest(p) for p in sorted(args.out.iterdir()) if p.is_file()},
                    cpu_seconds=process_time()-t0)
    write_json(args.out/"decision.json",decision)


if __name__=="__main__":
    main()

