"""Recompute the R6 decision from endpoint arrays and traces without running any model or RNG."""
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
from statistics import mean, median, variance

from scipy.stats import norm,t

PIN = "905cf460a6cf8ec5cd920cc14d4ec52f645999d1d64f7a0daa82cff99681b562"
ARMS = ("baseline","uniform","A","B","C","D")
WEAK = ("sparse_weak","mixed_weak")
FILES = Path(__file__).resolve().parent


def check(x):
    if not x:
        raise ValueError("R6 independent audit failed")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def same(x,y):
    check(math.isclose(x,y,abs_tol=1e-13,rel_tol=1e-10))


def get(p):
    if not p.exists():
        p = p.with_name(p.name+".gz")
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix==".gz" else p.read_bytes())


def guards(row):
    n=row["update"]
    a = lambda v,k: (1.-v)*v**k/(1.-v**n)
    lim=.008*math.sqrt(math.fsum(a(.9,k)**2/a(.999,k) for k in range(n)))
    check(row["max_abs_adam_step"]<=lim+1e-13 and row["max_adam_bound_overrun"]<=0.)
    check(row["reference_max_scaled_error"]<=256*2**-53 and row["reference_ok"])
    check(0.<=row["added_gradient_fraction"]<=.25 and 0.<=row["gradient_norm"]<=1e12)
    raw,h,clip = [row[k] for k in ("raw_aux_norm","coherent_norm","clip")]
    same(clip,min(1.,.25*h/raw) if raw else 1.)
    same(row["added_gradient_fraction"],raw*clip/h if h else 0.)


def run_trace(arm):
    rows=arm["guard_and_axis_block_trace"]
    check([x["update"] for x in rows]==list(range(1,25)))
    for r in rows:
        guards(r)
    check(arm["initialization"] is None and arm["guards_passed"])
    for name in ("excess","undershoot","weak_probe","tensor","probe","zero_trace","zero_probe","zero_tensor","strong_null_probe"):
        values=arm["endpoint_rows"][name]
        check(len(values)==4)
        same(arm[name],(max if name.startswith(("zero","strong")) else mean)(values))
    return max(x["added_gradient_fraction"] for x in rows)


def check_matching(cal,active=True):
    for a,b in (("A","B"),("C","D")):
        if a in cal and b in cal:
            check(cal[a]==cal[b])
        for arm in set(cal)&{a,b}:
            w=cal[arm]
            for block,x in w["blocks"].items():
                expected=w["original_gradient_norm_by_block"][block]
                if block=="weak":
                    expected=max(expected,.1*w["reference_gradient_norm"]) if active else 0.
                same(x["reference_gradient_norm"],expected)
                same(x["scale"],min(expected/x["raw_gradient_norm"] if x["raw_gradient_norm"] else 0.,
                                    x["maximum_scale"]))
                same(x["fit_scale_q_max"],x["local_max" if a=="C" and block=="weak" else "old_center_max"])
                check(x["fit_scale_q_max"]<=.25)


def audit_shadow(out):
    source=get(Path("results/research/route-b/v194-step065a-d2-round3/weak-development.json"))
    baseline={x["episode_id"]:x for k in WEAK for x in source["families"][k]}
    data=get(out/"shadow.json.gz")
    recorded=get(out/"shadow-summary.json")
    check(sha(out/"shadow.json.gz")==recorded["trace"] and len(data)==72)
    groups={}
    for x in data:
        ref=baseline.pop(x["episode_id"])
        check(ref["paired_input_sha256"]==x["panel"] and ref["arms"]["baseline"]["terminal_sha256"]==x["baseline"])
        check_matching(x["calibration"])
        check({k["state"] for k in x["cases"]}=={"step0","step12","step0_1.5x_weak"})
        for z in x["cases"]:
            check(tuple(z["arms"])==ARMS)
            base=z["arms"]["baseline"]["after"]
            for arm,row in z["arms"].items():
                guards(row["trace"])
                r=row["after"]
                d=24*(base["excess"]-r["excess"])/max(base["excess"],1e-12)
                ni=all(r[k]-base[k]<=max(.01*base[k],1e-4)
                       for k in ["undershoot","all_probe","weak_probe","full_tensor"])
                same(row["gain"],d)
                check(ni==row["ni"])
                groups.setdefault((x["family"],z["state"],arm),[]).append((d,ni))
    check(not baseline and len(groups)==36)
    eligible=set("ABCD")
    for row in recorded["summary"]:
        a=row["arm"]
        values=groups.pop((row["family"],row["state"],a))
        gains,passed=zip(*values)
        frac=mean(int(y>0) for y in gains)
        same(median(gains),row["median"])
        same(frac,row["positive_fraction"])
        ok=all(passed) and frac>=.5 and median(gains)>=.01
        check(ok==row["passed"])
        if row["family"]=="mixed_weak" and not ok:
            eligible.discard(a)
    check(not groups and eligible==set(recorded["eligible"]))
    return eligible


def interval(cells):
    # Each cell has its own number of units and fixed weight.
    mu=math.fsum(p*mean(xs) for p,xs in cells)
    v=[(p*p*variance(xs)/len(xs),len(xs)) for p,xs in cells]
    var=math.fsum(x for x,_ in v)
    if not var:
        return mu,mu,mu,var,None
    nu=var**2/math.fsum(x*x/(n-1) for x,n in v)
    width=t.isf(.05,nu)*math.sqrt(var)
    return mu,float(mu-width),float(mu+width),var,nu


def evaluate(families,arm,ref):
    pooled=[]
    weak={}
    failed=[]
    def assess(ok,key):
        if not ok:
            failed.append(key)
    for f,rows in families.items():
        points=[(x["arms"]["baseline"],x["arms"][arm]) for x in rows]
        if f=="exact_zero":
            for metric,cap,margin in zip(("zero_tensor","zero_trace","zero_probe"),
                                         (2e-6,3e-5,2e-6),(1e-9,1e-8,1e-9)):
                assess(all(max(a[metric],b[metric])<=cap and b[metric]-a[metric]<=max(margin,.01*a[metric])
                           for a,b in points),f+"/"+metric)
            continue
        for metric in (["tensor","probe","undershoot"] if f in WEAK else ["tensor","probe"]):
            x=mean(a[metric] for a,_ in points)
            assess(mean(b[metric] for _,b in points)-x<=max(x*.01,1e-4),f+"/"+metric)
        if f=="strong":
            assess(all(b["strong_null_probe"]-a["strong_null_probe"]<=max(a["strong_null_probe"]*.01,1e-9)
                       for a,b in points),"strong/null")
            continue
        a=mean(x["excess"] for x,_ in points)
        b=mean(y["excess"] for _,y in points)
        ratio=(a-b)/a if a>0. else None
        weak[f]=ratio
        same(ratio,ref["family"][f]["point_improvement"])
        assess(ratio is not None and ratio>=.01,f+"/point")
        cells={}
        for row,(x,y) in zip(rows,points):
            group=cells.setdefault(row["cell"],([],[]))
            group[0].append(.99*x["excess"]-y["excess"])
            group[1].append(y["weak_probe"]-x["weak_probe"])
        pooled.extend([(.5/len(cells),v[0]) for v in cells.values()])
        _,_,ub,_,_=interval([(1/len(cells),v[1]) for v in cells.values()])
        assess(ub<=max(1e-4,.01*mean(x["weak_probe"] for x,_ in points)),f+"/weak_probe")
    mu,lb,_,var,nu=interval(pooled)
    same(mu,ref["adjusted_primary"])
    same(lb,ref["one_sided_lower"])
    same(var,ref["variance"])
    assess(lb>=0,"pooled/lower")
    check(ref["passed"]==(not failed))
    delta=.005*sum(mean(x["arms"]["baseline"]["excess"] for x in families[f]) for f in WEAK)
    n=len(pooled[0][1])
    reps=next((r for r in (2,4,8,12,16) if delta>0 and
               (var==0 or norm.cdf(delta/math.sqrt(var*n/r)-t.isf(.05,r-1))>=.8)),None)
    return dict(point=weak,failed=failed,lower=lb,df=nu,power_repeats=reps,
                max_variance_share=max(w*w*variance(v)/n for w,v in pooled)/var if var else None,
                leave_one_replica_out=[math.fsum(w*mean(v[:i]+v[i+1:]) for w,v in pooled) for i in range(n)])


def audit(out):
    config=Path("configs/research/route-b/v1961-first-parallel/d2/protocol.json")
    check(sha(config)==PIN)
    c=get(config)
    for f,pin in c["inputs_sha256"].items():
        check(sha(Path(f))==pin)
    dec=get(out/"decision.json")
    gl=get(out/"gram-lock.json")
    lock=get(out/"training-lock.json")
    check(dec["protocol"]==PIN==gl["protocol"]==lock["protocol"] and dec["held"]==c["held"] and not dec["d3_allowed"])
    check(sha(out/"training-lock.json")==dec["training_lock"] and sha(out/"gram.json")==lock["gram"])
    check(sha(FILES/"run-tdcii-v1961-d2-round6.py")==lock["runner"])
    for filename,pin in gl["code"].items():
        check(sha(FILES/filename)==pin)
    gram=get(out/"gram.json")
    check(sha(out/"gram-lock.json")==gram["lock"] and len(gram["rows"])==816)
    ids=set()
    for row in gram["rows"]:
        ids.add(tuple(row[k] for k in ["case","mode","angle","sign","arm","policy"]))
        check(row["passed"] and row["kkt"]<=1e-10 and row["direct_error"]<=1e-10)
        tau=row["tau"]
        check(row["storage"]<=.01*tau and row["bias"]<=.01*tau and
              max(row["probe_change"],row["direct_change"],row["bound"])<=tau)
        angle=row["angle"]
        z=abs(math.cos(angle))**4
        L=min(1./z,1+2.5e11*z) if z else 1.
        same(row["L"],L)
        same(row["source_bound"]/tau,math.hypot(L*1e-5,.5*math.sqrt(1+.25*(1+z))))
        same(row["bound"]/tau,.01+(row["source_bound"]+row["storage"]+row["drift"])/tau)
    check(len(ids)==816)
    negative=gram["negative_controls"]
    check(not negative["historical"]["old_original_gate_passed"] and
          all(x["rejected"] for x in negative["r2"].values()) and
          all(negative[k]["rejected"] for k in ("coupled","incomplete","domain","radius")))
    check(any(x["box_switch"] for x in gram["rows"]) and any(x["hinge_switch"] for x in gram["rows"]))
    check(gram["cap_switch"][0]<gram["cap_switch"][1]<=.25)
    same(max(x["bound"]/x["tau"] for x in gram["rows"]),gram["certificate_ratio"])
    eng=get(out/"engineering.json")
    check(sha(out/"engineering.json")==dec["engineering"] and sha(out/"shadow-summary.json")==dec["shadow"])
    check(eng["checkpoint_step"]==11 and all(eng["fresh_process_recovery"].values()) and
          set(map(tuple,eng["negative_tests"]))=={(a,v) for a in ARMS for v in ("arm","key")})
    check_matching(eng["calibration"])
    for a in ARMS:
        run_trace(eng["runs"][a])
    eligible=audit_shadow(out)
    check(set(dec["shadow_eligible"])==eligible and dec["development_opened"]==bool(eligible))
    keys={eng["engineering_seed"]}
    panels={eng["panel"]}
    check(not (out/"confirmation.json").exists() and not (out/"confirmation.json.gz").exists()
          or dec["confirmation_opened"])
    summary=dict(engineering_steps=144,shadow_updates=1296,shadow_eligible=sorted(eligible),
                 gram_branches=len(ids),gram_bound_max=gram["certificate_ratio"])
    if eligible:
        for phase in ["development","confirmation"]:
            if phase=="confirmation" and not dec["confirmation_opened"]:
                break
            report=get(out/(phase+".json"))
            f=report["families"]
            screening=phase=="development"
            selection=get(out/"selection.json")
            arms=ARMS if screening else ("baseline","uniform",dec["locked"])
            rep=2 if screening else selection["tests"][dec["locked"]]["replicates"]
            check(report["seed_role"]==[c["streams"]["root"],c["streams"][phase]])
            check([len(f[k]) for k in ("exact_zero",*WEAK,"strong")]==[x*rep for x in (3,12,24,6)])
            max_ratio=0.
            for family,rows in f.items():
                for x in rows:
                    check(tuple(x["arms"])==arms and x["episode_seed"] not in keys and x["paired_input_sha256"] not in panels)
                    keys.add(x["episode_seed"])
                    panels.add(x["paired_input_sha256"])
                    check_matching(x["scale_and_budget"],family in WEAK)
                    for a in arms:
                        max_ratio=max(max_ratio,run_trace(x["arms"][a]))
            check(report["updates"]==45*rep*len(arms)*24)
            if screening:
                raw=out/"development.json"
                dev_hash=sha(raw) if raw.exists() else hashlib.sha256(gzip.decompress(
                    (out/"development.json.gz").read_bytes())).hexdigest()
                check(selection["dev"]==dev_hash and selection["protocol"]==PIN and selection["safe"])
                check(set(selection["eligible"])==eligible)
                tests={a:evaluate(f,a,selection["tests"][a]["measure"]) for a in "BADC"}
                def block(row,a):
                    return row["scale_and_budget"][a]["blocks"]["weak"]
                mixed=f["mixed_weak"]
                strong=f["strong"]
                summary["mechanism"]=dict(
                    old_mixed_cap_hits=sum(block(x,"B")["cap_limited"] for x in mixed),
                    new_mixed_cap_hits=sum(block(x,"D")["cap_limited"] for x in mixed),
                    mixed_weak_match_median={a:median(block(x,a)["initial_gradient_norm"]/
                        block(x,a)["reference_gradient_norm"] for x in mixed) for a in ("B","D")},
                    old_chart_max=max(block(x,"D")["old_center_max"] for x in mixed),
                    sparse_paired_identity=sum(all(x["arms"][a]["terminal_sha256"]==x["arms"][b]["terminal_sha256"]
                        for a,b in zip("AB","CD")) for x in f["sparse_weak"]),
                    strong_null_failures=[x["episode_id"] for x in strong if x["arms"]["D"]["strong_null_probe"]>
                        x["arms"]["baseline"]["strong_null_probe"]+max(1e-9,.01*x["arms"]["baseline"]["strong_null_probe"])])
                for arm,test in tests.items():
                    same(max(z["share"] for z in selection["tests"][arm]["sensitivity"]),test["max_variance_share"])
                check(all(x["power_repeats"]==selection["tests"][a]["replicates"] for a,x in tests.items()))
                choice=next((a for a,x in tests.items() if a in eligible and not x["failed"] and
                            x["power_repeats"] is not None),None)
                check(choice==selection["locked"]==dec["locked"] and bool(choice)==dec["confirmation_opened"])
            else:
                tests={dec["locked"]:evaluate(f,dec["locked"],dec["confirmation"])}
            summary[phase]=dict(tests=tests,updates=report["updates"],peak_fraction=max_ratio)
    summary.update(audit_passed=True,locked=dec["locked"],confirmation_opened=dec["confirmation_opened"],
                   d3_allowed=False,decision=sha(out/"decision.json"),verifier=sha(Path(__file__)))
    return summary


if __name__=="__main__":
    result=audit(Path(sys.argv[1]))
    text=json.dumps(result,indent=2,allow_nan=False)+"\n"
    if len(sys.argv)>2:
        with Path(sys.argv[2]).open("x") as fp:
            fp.write(text)
    print(text)
