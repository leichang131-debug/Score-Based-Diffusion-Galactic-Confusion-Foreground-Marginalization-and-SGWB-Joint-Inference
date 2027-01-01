"""Independently replay the strong-group failure and summarize R6 weak steps."""
import argparse
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import runpy
import statistics

import numpy as np
import torch

CFG = Path("configs/research/route-b/v1961-d2-round7/protocol.json")
SRC = Path("scripts/research/route-b")
PREV = Path("results/research/route-b/v1961-first-parallel/d2")
PIN = "af19d7342cdf602a26038b8224b670024c6e99a3c6e4121b6be5c1747629c1a7"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def summarize_weak(rows):
    out = {}
    for family in ("sparse_weak", "mixed_weak"):
        group = rows[family]
        if family == "sparse_weak":
            require(all(r["arms"][a]["terminal_sha256"] == r["arms"][b]["terminal_sha256"]
                        for r in group for a,b in (("A","C"),("B","D"))), "R6 sparse equality")
        out[family] = {}
        for amplitude in sorted({float(r["cell"].split("|")[1]) for r in group}):
            units = [r for r in group if float(r["cell"].split("|")[1])==amplitude]
            summaries = {}
            for arm in "CD":
                a = [r["arms"][arm] for r in units]
                b = [r["arms"]["baseline"] for r in units]
                delta = lambda key: statistics.mean(x[key]-y[key] for x,y in zip(a,b,strict=True))
                update = [x for r in a for x in r["guard_and_axis_block_trace"]]
                require(all(t["reference_ok"] and t["max_adam_bound_overrun"]<=0
                            and t["added_gradient_fraction"]<=.25 for t in update), "Guard failure")
                summaries[arm] = dict(
                    improvement=-delta("excess")/statistics.mean(r["excess"] for r in b),
                    low_bias_delta=delta("undershoot"), weak_probe_delta=delta("weak_probe"),
                    median_grad_fraction=statistics.median(t["axis_gradient_norm_by_block"][0]/t["coherent_norm"]
                                                         for t in update if t["coherent_norm"]>0),
                    clip_hits=sum(t["clip"]<1 for t in update), updates=len(update))
            out[family][str(amplitude)] = summaries
    return out


def point_parts(ema, features, offsets):
    hidden = torch.tanh(features@ema["hidden_in"]+ema["hidden_bias"])
    pi = torch.softmax(ema["output_bias"][:2]+hidden@ema["hidden_out"][:,:2], -1)
    return dict(hidden=hidden, weak_head=(ema["hidden_out"][:,offsets],ema["output_bias"][offsets]), group_probability=pi)


def decompose(base, proposed, eval_point):
    values = dict.fromkeys(base, 0.)
    for order in itertools.permutations(base):
        combo = base.copy()
        prev = eval_point(combo)
        for name in order:
            combo[name] = proposed[name]
            new = eval_point(combo)
            values[name] += (new-prev)/6
            prev = new
    a, b = eval_point(base), eval_point(proposed)
    require(abs(b-a-sum(values.values()))<1e-18,"Decomposition closure")
    return dict(baseline=a, candidate=b, components=values)


def replay_strong(rows, protocol):
    mod = runpy.run_path(str(SRC/"run-tdcii-v1961-d2-round6.py"))
    cfg = mod["bindings"]["inputs"]()
    src = mod["r5"]["sources"]()
    row, = [r for r in rows if r["episode_id"] == "strong-004-00"]
    require(len({row["arms"][a]["terminal_sha256"] for a in "ABCD"}) == 1, "Wrong strong fixture")
    cell = tuple(map(float,row["cell"].split("|")))
    panel = mod["r5"]["make_panel"](src,cfg,cell,row["episode_seed"])
    require(panel.fingerprint == row["paired_input_sha256"], "Wrong input")
    masks = panel.masks["weak"]
    require(not np.any(panel.weak_probes[:,~masks]), "Direct projection outside weak support")
    weak = np.flatnonzero(masks)
    offsets = torch.as_tensor(weak+2)
    k = int(np.argmax(row["arms"]["D"]["endpoint_rows"]["strong_null_probe"]))
    feats = panel.features[panel.readout.start+k]
    cal = mod["match"](src,None,cfg,panel,mod["ARMS"],False)
    states = {}
    trains = {}
    tolerance = dict(rtol=1e-12,atol=1e-18)
    for arm in ("baseline", "D"):
        m,opt,ema = src["r3"]["initialize"](src["engine"],panel,cfg,src["old"],src["r2"])
        states[arm] = [point_parts(ema,feats,offsets)]
        for t in range(24):
            trace = mod["update"](src,cfg,panel,arm,cal[arm],(m,opt,ema),t)
            require(trace==row["arms"][arm]["guard_and_axis_block_trace"][t], "Changed Adam/EMA trace")
            states[arm].append(point_parts(ema,feats,offsets))
        finger = src["r2"]["parameter_digest"](m,ema,opt)
        require(finger==row["arms"][arm]["terminal_sha256"], "Terminal changed")
        values = src["r3"]["readout"](src["engine"],ema,panel,cfg)
        np.testing.assert_allclose(values["strong_null_probe"],
                                   row["arms"][arm]["endpoint_rows"]["strong_null_probe"],**tolerance)
        trains[arm] = finger
    cap = np.nextafter(cfg["d2"]["delta_cap"],0.)
    lam = cfg["d2"]["lambda"]
    def mass(parts):
        w,b = parts["weak_head"]
        coeff = 2*lam*cap**4*parts["group_probability"][weak//128]
        return (coeff*torch.sigmoid(b+parts["hidden"]@w)).numpy()
    probes = panel.weak_probes[:,masks]
    index = int(np.argmax(probes@mass(states["D"][-1])))
    def evaluate(parts):
        return float(probes[index]@mass(parts))
    compare = [dict(step=t,**decompose(l,r,evaluate)) for t,(l,r) in
               enumerate(zip(states["baseline"],states["D"],strict=True))]
    b,c = (row["arms"][a]["strong_null_probe"] for a in ("baseline","D"))
    np.testing.assert_allclose(c,compare[-1]["candidate"],**tolerance)
    spec = protocol["acceptance"]
    margin = max(spec["strong_null_probe_relative_margin"]*b,spec["strong_null_probe_absolute_margin"])
    require(c-b>margin,"Null failure changed")
    return dict(episode=row["episode_id"],archived_updates_matching=48,terminal_hashes=trains,
                readout_index=k,probe_index=index,original_baseline_max=b,original_candidate_max=c,
                allowed_difference=margin,excess=c-b-margin,comparison=compare,
                note="Finite substitutions at fixed features averaged over all six orders. Describes readout contribution only.")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    require(digest(CFG)==PIN,"Changed freeze")
    p=json.loads(CFG.read_bytes())
    for path, expected in p["inputs_sha256"].items():
        require(digest(path)==expected,path)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with gzip.open(PREV/"development.json.gz","rb") as stream:
        rows=json.load(stream)["families"]
    report = dict(parent=PIN,scope="Archived R6 synthetic inputs only",
                  weak=summarize_weak(rows), strong=replay_strong(rows["strong"],p),restrictions=p["restrictions"])
    with args.out.open("x") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write("\n")


if __name__=="__main__":
    main()
