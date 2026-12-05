#!/usr/bin/env python3
"""Verify R4 archived kernel identity, restart results and physical admission."""

import argparse
import json
from pathlib import Path
import runpy
import tempfile

import numpy as np

R = runpy.run_path(str(Path(__file__).with_name("run-tdcii-p6-local-global.py")))
DIGEST, M = R["DIGEST"], R["M"]


def verify(root):
    plan, paths = R["inputs"]()
    receipt = M["read"](root/"physical/physical.json")
    oracle = M["read"](root/"oracle/oracle.json")
    proposal = root/"physical/proposal.json"
    with tempfile.TemporaryDirectory(prefix="tdcii-r4-freeze-") as tmp:
        reconstructed = Path(tmp)/"proposal.json"
        R["freeze"](plan,paths,reconstructed)
        if not DIGEST(reconstructed)==DIGEST(proposal)==receipt["proposal_sha256"]:
            raise ValueError("Frozen R4 proposal mismatch")
    target, identity = M["load_target"](plan["law"])
    if (any(identity[k]!=receipt[k] or identity[k]!=plan[k] for k in ("target_sha256","screen_sha256"))
            or receipt["protocol_sha256"]!=DIGEST(R["PROTOCOL"])):
        raise ValueError("R4 target, screen or protocol differs")
    p = M["Posterior"](target,M["read"](M["CONFIG"]))
    for case in oracle["cases"].values():
        files = list(case["archives"])
        for name in files:
            if DIGEST(root/"oracle"/name)!=case["archives"][name]:
                raise ValueError("Oracle archive changed")
        with np.load(root/"oracle"/files[0],allow_pickle=False) as a,np.load(root/"oracle"/files[1],allow_pickle=False) as b:
            assert R["replay"](a,b)==case["exact_checkpoint_fields"]
    gates = {}
    settings = plan["pilot"]
    for method,row in receipt["methods"].items():
        folder = root/"physical"/method
        stem = f"P-{method}"
        filename = f"{stem}.npz"
        pilot = folder/"pilot"/filename
        if DIGEST(pilot)!=row["pilot_chain_sha256"]:
            raise ValueError("Physical pilot chain changed")
        with np.load(folder/"continuous"/filename,allow_pickle=False) as a,np.load(folder/"resumed"/filename,allow_pickle=False) as b:
            assert R["replay"](a,b,("wall_seconds",))==row["exact_checkpoint_fields"]
        with np.load(pilot,allow_pickle=False) as a:
            draws,actions,local = (a[k] for k in ("draws","actions","local"))
            archive_identity = json.loads(a["identity"].item())
            assert archive_identity["proposal_sha256"] == DIGEST(proposal)
            for k in ("target_sha256","screen_sha256"):
                assert archive_identity[k] == identity[k]
            np.testing.assert_allclose(p.evaluate(a["z"]),a["value"],rtol=0,atol=1e-8)
            counts = json.loads(a["calls"].item())
        retained = slice(settings["warmup"],None)
        low = draws[:,:,9]<settings["tail_boundary"]
        exits = [int(np.flatnonzero(~trace)[0]+1) if not trace.all() else None for trace in low[:2]]
        crossings = np.count_nonzero(np.diff(low[:,retained],axis=1),axis=1)
        rates = {k:float(np.mean(actions[:,retained][v]==2))
                 for k,v in (("local",local[:,retained]),("global",~local[:,retained]))}
        assert exits==row["hold_exit_steps"] and crossings.tolist()==row["tail_crossings"]
        assert rates==row["retained_acceptance"] and counts==row["diagnostics"]["cost"]
        g = {
            "historical_hold_exit":all(x is not None and x<=settings["max_hold_exit_step"] for x in exits),
            "both_update_types_active":rates["local"]>=settings["min_local_acceptance"]
                                       and rates["global"]>=settings["min_global_acceptance"],
            "tail_crossings":bool(crossings.sum()>=settings["min_tail_crossings_total"]
                                  and crossings.min()>=settings["min_tail_crossings_per_chain"]),
            "no_numerical_failures":counts["fallback_failure"]==0 and counts["nonfinite_mesh"]==0,
        }
        assert g==row["gates"]
        gates[method]=all(g.values())
    assert all(gates.values())==receipt["passed"]
    assert all(all(c["gates"].values()) for c in oracle["cases"].values())==oracle["passed"]
    M["S"]["write"](root/"replay.json",{"status":"passed","r5_eligible":oracle["passed"] and receipt["passed"],
                "oracle_passed":oracle["passed"],"physical_passed_by_method":gates,
                "proposal_sha256":DIGEST(proposal),"target_sha256":identity["target_sha256"],
                "oracle_receipt_sha256":DIGEST(root/"oracle/oracle.json"),
                "physical_receipt_sha256":DIGEST(root/"physical/physical.json")})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts",type=Path,required=True)
    verify(parser.parse_args().artifacts)
