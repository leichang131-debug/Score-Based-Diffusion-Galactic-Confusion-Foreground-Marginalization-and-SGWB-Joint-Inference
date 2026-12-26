#!/usr/bin/env python3
"""Independently replay the public 06.0.5 solver decision."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import runpy

import numpy as np


PROTOCOL = Path("configs/research/route-b/v193-step0605/protocol.json")
RESULTS = Path("results/research/route-b/v193-step0605")
SCRIPTS = Path("scripts/research/route-b")
HISTORICAL = Path("results/research/route-b/p66-tdcii-lc54/known-answer.npz")


def digest(path):
    with Path(path).open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def check(ok,message):
    if not ok:
        raise ValueError(message)


def matches(recorded,computed):
    if isinstance(recorded,dict):
        return isinstance(computed,dict) and recorded.keys()==computed.keys() and all(
            matches(v,computed[k]) for k,v in recorded.items())
    if isinstance(recorded,list):
        return isinstance(computed,list) and len(recorded)==len(computed) and all(
            matches(a,b) for a,b in zip(recorded,computed,strict=True))
    if isinstance(recorded,float):
        return isinstance(computed,(float,int)) and np.isclose(recorded,computed,rtol=2e-8,atol=1e-10)
    return recorded==computed


def projected_replay(root, protocol, cfg):
    path = root/"projected"
    model = read(path/"projected-screen.json")
    source = SCRIPTS/"compare-tdcii-v193-step0605-projected.py"
    check(model["passed"] and model["protocol_sha256"]==digest(protocol)
          and model["source_sha256"]==digest(source)
          and model["candidate_archive_sha256"]==digest(path/"projected-screen.npz")
          and model["axis_archive_sha256"]==digest(path/"projected-bases.npz")
          and model["reference_archive_sha256"]==digest(cfg["reference_archive"])
          and not model["fitted_using_lc54"] and not model["independent_physical_confirmation_opened"],
          "Frozen basis artifact changed")
    phy = read(cfg["physical_cache_manifest"])["matrices"]
    check(model["anchor_sha256"]==phy[0]["sha256"],"Frozen projection used a different physical anchor")
    count = cfg["full_matrix"]["historical_G_observations"]
    with (np.load(path/"projected-screen.npz",allow_pickle=False) as f,
          np.load(HISTORICAL,allow_pickle=False) as hist,
          np.load(path/"projected-bases.npz",allow_pickle=False) as basis):
        data = {k:f[k] for k in f.files}
        expected = cfg["fixed_basis_comparator"]["evaluation_nodes"]
        np.testing.assert_array_equal(data["nodes"],expected)
        np.testing.assert_array_equal(data["theta"],hist["theta"][expected])
        np.testing.assert_array_equal(data["sequential_G"],np.arange(count))
        np.testing.assert_array_equal(data["inverse_permutation"],np.argsort(data["permutation"]))
        check(data["candidate"].shape == (len(expected),count)
              and len(model["candidates"])==len(expected)
              and len(basis.files)==2*len(model["basis"]),
              "Incomplete projected candidate or frozen axis ledger")
        for split in model["basis"]:
            key = "_".join(str(x) for x in split["positions"])
            for side, axis in zip(("u","v"),split["far_shape"],strict=True):
                vectors = basis[f"edge_{key}_{side}"]
                r = split["frozen_rank"]
                check(vectors.shape == (axis,r) and np.isfinite(vectors).all(),"Invalid frozen basis")
                np.testing.assert_allclose(vectors.T@vectors,np.eye(r),rtol=0,atol=1e-10)
        compare = runpy.run_path(str(source))
        reproduced, details = compare["delta_metrics"](data,hist,cfg)
        check(matches(model["density_budget"],reproduced),"Frozen projection budget changed")
        for key, rel in details.items():
            np.testing.assert_allclose(rel,data[key],rtol=2e-8,atol=1e-10,equal_nan=True)
        for row in model["candidates"]:
            if row["density_finite"]:
                check(all(n["exact_near_block_relative_residual"] <= 1e-13 for n in row["nodes"]),
                      "Exact near-strip guard failed")
    return model


def analytic_checks(root,protocol,cfg):
    package = root/"known-answer"
    small = read(package/"known-answer-60d.json")
    arrays = package/"known-answer-60d.npz"
    own = read(root/"interface-audit.json")
    check(small["passed"] and own["passed"] and small["protocol_sha256"]==own["protocol_sha256"]==digest(protocol)
          and small["archive_sha256"]==digest(arrays)
          and small["runner_sha256"]==digest(SCRIPTS/"audit-tdcii-v193-step0605-known-answer.py")
          and not small["independent_physical_confirmation_opened"] and not own["independent_physical_confirmation_opened"],
          "Exact interface or analytic fixture provenance")
    expected_rows = len(cfg["full_matrix"]["parameter_nodes"])
    expected_draws = cfg["full_matrix"]["historical_G_observations"]
    algebra = cfg["error_budget"]["algebra_relative_max"]
    with np.load(arrays,allow_pickle=False) as f:
        check(f["tree_logpdf"].shape==(expected_rows,expected_draws)
              and np.all(f["frequency_merges"]==4),"Incomplete 60D acceptance")
        gap = f["tree_logpdf"]-f["dense_logpdf"]
        archive_gap = f["tree_logpdf"]-f["archived_logpdf"]
        check(max(np.max(np.abs(gap)),np.max(np.ptp(gap,axis=0)),
                  np.max(np.abs(archive_gap))) <= 1e-7,"60D absolute and difference control")
        for key in small["physical_60d"]["relative_checks"]:
            check(np.max(f[key]) <= algebra,"60D action or factor check "+key)
    case = small["analytic_controls"]["rejected_controls"]
    check([x["reported_rho"] for x in case]==[1.,1.01],"Uncontractive couplings escaped")
    for name,m in own["checks"].items():
        metrics = m["relative_metrics"]
        check(max(metrics[k] for k in ("exact_relative_solve_balanced","exact_relative_solve_in_input_chart",
                                     "whitening_inverse_relative",
                                     "shared_quadratics_and_template_gram_relative")) <= algebra,
              "End-to-end interface "+name)
    return small,own


def verify(protocol,root):
    cfg = read(protocol)
    run = runpy.run_path(str(SCRIPTS/"verify-tdcii-v193-step0605-budget.py"))
    modes = ["full",*(f"rank{r}" for r in cfg["tree"]["rank_grid"])]
    script = SCRIPTS/"run-tdcii-v193-step0605-tree.py"
    for mode in modes:
        ledger,_ = run["load_run_receipt"](root/mode/"tree-results.npz")
        check(ledger["runner_sha256"]==digest(script),"Changed registered tree runner")
    independent, details = run["evaluate"](protocol,{m:root/m/"tree-results.npz" for m in modes})
    registered = read(root/"error-budget.json")
    check(registered.pop("details_sha256")==digest(root/"error-budget.npz")
          and matches(registered,independent),"Error-budget replay changed")
    with np.load(root/"error-budget.npz",allow_pickle=False) as f:
        check(set(f.files)==set(details),"Incomplete error-budget evidence")
        for name,v in details.items():
            np.testing.assert_allclose(v,f[name],rtol=2e-8,atol=1e-10,equal_nan=True)
    small,interface = analytic_checks(root,protocol,cfg)
    projected = projected_replay(root,protocol,cfg)
    exact = independent["phases"]["full"]
    ranks = independent["fixed_rank_targets_admitted"]
    return dict(
        stage=cfg["stage"],protocol_sha256=digest(protocol),
        passed=independent["exact_handoff_valid"] and small["passed"] and interface["passed"],
        exact_solver_handoff=independent["exact_handoff_valid"],
        fixed_rank_targets_admitted=ranks,
        fast_frozen_projection_qualified=projected["density_budget"]["certificate_meets_registered_metrics"]
        and projected["projection_certified_for_production"],
        registered_denominator=independent["shape"],
        exact_pair_and_derivative_budget=exact["empirical_finite_design"],
        exact_algebra=exact["solve_and_whiten"],
        exact_density=exact["absolute_checks"],
        published_projection_diagnostics=projected["density_budget"]["empirical"],
        derivative_reference_budget=independent["reference"],
        eligible_for_06_0_6=independent["exact_handoff_valid"] and small["passed"] and interface["passed"],
        admissible_handoff="06.0.6 engineering with exact 60D or accepted exact two-day 4740D Gaussian only",
        item_06_0_6_started=False,
        full_band_truncated_or_90_day_production_accepted=False,
        independent_physical_confirmation_opened=False,
        legacy_sampling=cfg["legacy_sampling"],
    )


def manifest(root):
    path = root/"SHA256SUMS"
    records = set()
    for row in path.read_text().splitlines():
        sha,name = row.split("  ",1)
        p = Path(name)
        check(not p.is_absolute() and ".." not in p.parts and name not in records
              and p.as_posix()==name and digest(root/p)==sha,"Changed archive "+name)
        records.add(name)
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p!=path}
    check(records==actual,"Incomplete published manifest")
    return len(records)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--protocol",type=Path,default=PROTOCOL)
    cli.add_argument("--results",type=Path,default=RESULTS)
    cli.add_argument("--manifest",action="store_true")
    args=cli.parse_args()
    decision=verify(args.protocol,args.results)
    if args.manifest:
        check(matches(read(args.results/"decision.json"),decision),"Published decision differs from replay")
        decision["manifest_files_verified"] = manifest(args.results)
    print(json.dumps(decision,indent=2,allow_nan=False))
