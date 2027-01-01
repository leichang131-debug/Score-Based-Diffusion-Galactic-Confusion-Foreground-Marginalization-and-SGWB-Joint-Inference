"""Read-only check of the R8 synthetic trial denominator and original decision rule."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import runpy
from statistics import variance

from scipy.stats import norm, t

CFG = Path("configs/research/route-b/v1961-d2-round8")
SRC = Path(__file__).resolve().parent
RES = Path("results/research/route-b")
PARENT = "d652be805acac0dbaaca12a105bad3d846551fef0f102ba5e21fad3b054b06a2"


def ensure(test, message):
    if not test:
        raise ValueError(message)


def pin(path):
    with Path(path).open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def check_runs(path, sub, phase, replicas, arms, seen, fingerprints, *, read, units, run_trace):
    data = read(path)
    families = ("exact_zero", "sparse_weak", "mixed_weak", "strong")
    roster = data["families"]
    ensure(data["phase"] == phase and data["repeats"] == replicas and
           data["stream_key"] == [sub["streams"]["root"], sub["streams"][phase]] and
           data["arms"] == arms and set(roster) == set(families), "Wrong phase, seed, or arms")
    lines = [(f, r) for f in families for r in roster[f]]
    steps, discarded, peak = 0, 0, 0.
    for expected, (family, row) in zip(units(sub, phase, replicas), lines, strict=True):
        key = row["episode_seed"]
        seen_entry = family,row["episode_id"],row["cell"],row["replica"],key
        fingerprint = row["paired_input_sha256"]
        ensure(seen_entry == expected and key not in seen and fingerprint not in fingerprints,
               "Wrong episode or duplicated phase key")
        seen.add(key)
        fingerprints.add(fingerprint)
        ensure(list(row["arms"]) == arms, "Wrong arm order")
        for arm, result in row["arms"].items():
            cal = row["calibration"][arm]
            if "blocks" in cal:
                ensure(all(0. <= (c["static_fraction"] if "static_fraction" in c else c["fit_scale_q_max"]) <= 0.25
                           for c in cal["blocks"].values()),
                       "Static block budget")
            else:
                ensure(0. <= cal["fit_scale_q_max"] <= 0.25, "Static uniform budget")
            peak = max(peak, run_trace(result, arm))
            steps += result["updates"]
            discarded += sum(len(r["backtrack"]["trials"]) - (r["backtrack"]["selected"] == 0.)
                             for r in result["guard_and_axis_block_trace"] if "backtrack" in r)
    ensure(steps == len(lines)*24*len(arms) == data["updates"], "Wrong number of updates")
    return roster, steps, discarded, peak


def audit(folder):
    prior = runpy.run_path(str(SRC/"verify-tdcii-v1961-d2-r7-selection.py"))
    read = prior["read"]
    ensure(pin(CFG/"protocol.json") == PARENT, "Wrong parent protocol")
    main, sub = read(CFG/"protocol.json"), read(CFG/"d2/protocol.json")
    for f, sha in main["inputs_sha256"].items():
        ensure(pin(f) == sha, f"Archive changed {f}")
    decision = read(folder/"decision.json")
    ensure(decision["protocol"] == pin(CFG/"d2/protocol.json"), "Incorrect child protocol")
    ensure(decision["held"] == sub["held"] == main["restrictions"], "Scope")
    lock=read(folder/"execution-lock.json")
    ensure(lock["runner"]==pin(SRC/"run-tdcii-v1961-d2-round8.py") and
           lock["parent"]==PARENT and lock["protocol"]==decision["protocol"] and
           lock["streams"]==sub["streams"], "Incorrect execution lock")
    for name, sha in decision["files"].items():
        ensure(pin(folder/name) == sha, name)
    dev, conf = (folder/f"{s}.json.gz" for s in ("development","confirmation"))
    ensure(dev.is_file() == decision["development_opened"], "Development flag")
    ensure(conf.is_file() == decision["confirmation_opened"], "Confirmation flag")
    before = dict(protocol=decision["protocol"],development_updates=0,confirmation_updates=0,
                  locked=None,confirmation_passed=False)
    eng_verify=runpy.run_path(str(SRC/"verify-tdcii-v1961-d2-r8-engineering.py"))
    eng_result=eng_verify["audit"](folder)
    if not dev.exists():
        ensure(not conf.exists() and decision["locked"] is None, "Closed phase")
        return before
    arms, priority = sub["arms"], sub["priority"]
    ensure(len(arms)==6 and arms[:2]==["baseline","uniform"], "Wrong comparators")
    workflow=read(folder/"shadow-summary.json")
    eligible=workflow["eligible"]
    ensure(eligible and eligible==eng_result["eligible"] and workflow["passed"] and
           decision["engineering_passed"], "Opened without qualification")
    seen, fingerprints=prior["keys_used"]()
    for line in read(RES/"v1961-d2-round7/d2/development.json.gz")["families"].values():
        seen.update(x["episode_seed"] for x in line)
        fingerprints.update(x["paired_input_sha256"] for x in line)
    for panel in read(folder/"engineering.json")["panels"].values():
        if "key" in panel:
            seen.add(panel["key"])
        if "panel" in panel:
            fingerprints.add(panel["panel"])
    v = runpy.run_path(str(SRC/"verify-tdcii-v1961-d2-round6.py"))
    helpers = dict(units=prior["units"], read=read, run_trace=eng_verify["run_trace"])
    compare = runpy.run_path(str(SRC/"tdcii_v194_d2_r3_selection.py"))
    spec = main["acceptance"]
    rows,steps,discarded,peak = check_runs(dev,sub,"development",2,arms,seen,fingerprints,**helpers)
    ensure(steps==decision["development_updates"]==12960,"R8 budget")
    raw = read(folder/"selection.json")
    ensure(raw["dev"] == pin(dev) and raw["eligible"] == eligible and raw["safe"], "Selection inputs")
    ensure(set(priority) == set(raw["tests"]),"Selection arm roster")

    def judge(rows,arm,ref=None):
        scores = compare["comparison"](rows,spec,arm)
        audit_score = v["evaluate"](rows,arm,scores)
        repeats = compare["planning_n"](spec,scores)
        ensure(audit_score["power_repeats"] == repeats, "Power check")
        if ref:
            ensure(scores == ref["measure"] and repeats == ref["replicates"], "Independent selection mismatch")
        effect = (spec["planned_effect_fraction"] - spec["weak_improvement_min"])
        advantage = effect * scores["avg_weak_risk_baseline"]
        population_variance = scores["variance_times_replicates"]
        power = {str(n): (float(norm.cdf(advantage / (population_variance/n)**.5 -
                                         t.isf(spec["alpha"], n-1))) if population_variance
                          else float(advantage > 0))
                 for n in spec["confirmation_replicate_grid"]}
        ensure(next((int(n) for n, value in power.items() if advantage > 0 and
                     value >= spec["power_target"]), None) == repeats, "Power grid")
        contributions = {}
        for family in ("sparse_weak", "mixed_weak"):
            cells = {}
            for row in rows[family]:
                b, a = row["arms"]["baseline"]["excess"], row["arms"][arm]["excess"]
                cells.setdefault(row["cell"], []).append((1-spec["weak_improvement_min"])*b-a)
            for cell, values in cells.items():
                contributions[(family, cell)] = (.5/len(cells))**2*variance(values)/len(values)
        highest = max(contributions, key=contributions.get)
        return dict(audit_score, power=power,
                    largest_variance_cell=list(highest), statistical_gates_passed=scores["passed"])

    tests={arm:judge(rows,arm,raw["tests"][arm]) for arm in priority}
    passed=next((arm for arm in priority if arm in eligible and not tests[arm]["failed"]
                 and tests[arm]["power_repeats"] is not None),None)
    ensure(raw["locked"]==decision["locked"]==passed, "Selection order or gate violated")
    n_confirm=0
    record=None
    if conf.exists():
        ensure(passed is not None,"Unqualified confirmation")
        c,n_confirm,_,_=check_runs(conf,sub,"confirmation",tests[passed]["power_repeats"],
                                  ["baseline","uniform",passed],seen,fingerprints,**helpers)
        record=judge(c,passed)
    else:
        ensure(passed is None,"No required confirmation receipt")
    ensure(decision["candidate_independently_confirmed"] == bool(record and not record["failed"]),
           "Confirmation result")
    return dict(protocol=decision["protocol"],development_updates=steps,discarded_adam_trials=discarded,
                adam_trials=steps+discarded,max_gradient_fraction=peak,
                eligible=eligible,scores=tests,locked=passed,confirmation_updates=n_confirm,
                confirmation=record,confirmation_passed=bool(record and not record["failed"]))


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("directory",type=Path)
    print(json.dumps(audit(args.parse_args().directory),indent=2,allow_nan=False))
