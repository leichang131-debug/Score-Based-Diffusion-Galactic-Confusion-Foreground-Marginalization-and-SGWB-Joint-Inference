"""Recount a fixed archive and compute conditional schedule envelopes. Stdlib only."""
import argparse
import csv
from datetime import datetime, timedelta
import hashlib
import json
import math
from pathlib import Path
from statistics import median

REP = 4 * (1024 + 3 * 12288)
BATCH = 4 * 12288

def envelope(targets, pairs, fits, t, throughput, outside, days, lock_date='2027-02-18'):
    if any(type(x) is not int or x < 0 for x in [targets,pairs,fits,days]) or not days or not fits:
        raise ValueError("Nonnegative integer counts and positive fit count and calendar window required")
    if any(not math.isfinite(x) or x <= 0 for x in (t,throughput)) or not math.isfinite(outside) or outside < 0:
        raise ValueError("Missing or invalid rate or overhead")
    s, p = targets * REP * t, pairs * fits * BATCH
    remaining = (days - outside) * 86400 - s
    need = p / remaining if remaining > 0 else None
    wall = outside + (s + p/throughput)/86400
    return dict(targets=targets, paired_jobs=pairs, single_batch_fits_per_job=fits,
                serial_seconds_per_proposal=t, aggregate_proposals_per_second=throughput,
                extra_days=outside, window_days=days, representative_proposals=targets*REP,
                parallel_proposals=p, required_aggregate_if_time_left=need, days=wall,
                slack_days=days-wall, lock_date=lock_date,
                latest_start_Beijing=(datetime.fromisoformat(lock_date)+timedelta(days=1)-
                timedelta(seconds=math.ceil(wall*86400))).isoformat())

def diagnostic(root):
    pins = {}
    def read(name):
        path = root/name
        raw = path.read_bytes()
        pins[name] = hashlib.sha256(raw).hexdigest()
        return raw.decode()
    result = 'results/research/route-b/'
    def load(name):
        return json.loads(read(result+name))
    cfg = json.loads(read('configs/research/route-b/v193-step0608/protocol.json'))
    tiers = {}
    for row in cfg["tiers"]:
        d = row["days"]*row["frequency_bins_per_day"]*6
        if d != row["real_dimension"] or 8*d*d != row["one_dense_fp64_matrix_bytes"]:
            raise ValueError("tier mismatch")
        tiers[row["id"]] = dict(real=d,complex=d//2,dense_GiB=8*d*d/2**30)
    timings = list(csv.DictReader(read(result+'v195-first-parallel/fp64/timings.csv').splitlines()))
    audit = load("v195-first-parallel/fp64/independent-audit.json")
    timing = {}
    for name in ('original_dense','fixed_hann_dense'):
        rows = [r for r in timings if r["method"]==name]
        if len(rows)!=30 or len({r['node'] for r in rows}) != 30:
            raise ValueError("duplicated or missing nodes")
        med = lambda *keys: median(sum(float(row[k]) for k in keys) for row in rows)
        total = med("assembly_seconds","component_seconds")
        a = audit['timings_and_likelihoods'][name]
        if abs(a['assembly_plus_component_median_seconds']-total)>1e-10:
            raise ValueError("timings disagree")
        curv = a['panels']['historical_G64']['original_reference_with_uncertainty']['combined_stencil_budget']['scaled_curvature_max']
        timing[name] = dict(seconds=total,assembly=med('assembly_seconds'),factor=med('factor_seconds'),
            ratio_of_medians=med('assembly_seconds')/total,algebra=a['native_algebra_max'],
            curvature=curv,within_curvature_limit=curv<=.01)
    c = load("v195-c6-1/verification.json")
    r4 = load("v194-step065a-d2-round4/closeout.json")
    ledger = load("v195-step065a-e-cost/cost-ledger.json")
    if c["c6_2a_ready"] or r4["D3"]["admitted"] or ledger["may_open_development_b"]:
        raise ValueError("Review the new releases before replaying this planning baseline")
    tail = []
    for a in ledger["sensitivity_proposals"]:
        n,r = a['centers_per_layer'],a['pairs_per_center']
        h = a['synthetic_cost_components_cpu_core_hours']['median']
        left = (48-h)*3600/(13*n) - r*.01*.343775
        if abs(left-a["fallback_sensitivity_only"][-1]["remaining_cpu_seconds_per_center"])>1e-8:
            raise ValueError("fallback sensitivity changed")
        tail.append(dict(centers=n,repeats=r,total=13*n*r,unpriced_allowance_cpu_seconds_per_center=left,
                         cluster_effective_pairs_if_icc_001=n*r/(1+.01*(r-1))))
    plans = {}
    for label, args in [
        ("legacy30", (30,450,8,.05,160,0,18)),
        ("review87_slow",(87,450,8,.05,160,5,23)),
        ("review87",(87,450,8,.05,240,5,23)),
        ("review87_more_pairs",(87,900,8,.05,240,5,23)),
        ("review87_slow_serial",(87,450,8,.10,160,5,23)),
        ("review_intermediate",(30,150,8,.05,240,2,8)),
        ("review_90",(57,300,8,.05,240,3,14)),
        ("more_controls",(87,450,13,.05,240,5,23)),
        ("two_seed_controls",(96,450,16,.05,240,5,23)),
        ("two_seed_90",(66,300,16,.05,240,3,14)),
        ("two_seed_90_1day_late",(66,300,16,.05,240,3,13)),
        ("balanced_laws",(114,450,22,.05,240,5,23))]:
        plans[label] = envelope(*args, lock_date="2027-02-03" if label=="review_intermediate" else "2027-02-18")
    d = tiers['d90-f946']['real']
    return dict(inputs=pins, scope="Historical measurements, arithmetic and stress scenarios only",
                tiers=tiers, upper_band_full_square_blocks_GiB={str(k):8*540**2*((k+1)*946-k*(k+1)//2)/2**30
                    for k in (1,4,8,16)}, axes256_GiB=8*d*256/2**30,
                cpu_4740=timing,white_relative=c['same_chart_candidate_vs_direct_white_relative_max'],
                tail_sensitivity=tail, per_representative=REP, per_primary_batch=BATCH, cases=plans,
                early_limits_without_overhead={"max_seconds_per_serial_proposal_for_22_in_4d":4*86400/(22*REP),
                                               "max_pairs_at_240_in_2d_if_16_fits":2*86400*240//(16*BATCH)},
                production={"Q_measured":None,"signed_pairs":None,"forecast_days":None,"authorized":False})

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path.cwd())
    a=parser.parse_args()
    print(json.dumps(diagnostic(a.root), indent=2,sort_keys=True,allow_nan=False))
