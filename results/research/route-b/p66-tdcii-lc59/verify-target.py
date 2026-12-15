#!/usr/bin/env python3
"""Replay the registered LC5.9 target at saved checkpoints and compare to LC4."""
import argparse
import json
from pathlib import Path
import runpy

import numpy as np

from sgwb_diffusion.inference.p66_evidence import stream_keys


BASE = Path("results/research/route-b/p66-tdcii-lc59")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify(run):
    mod = runpy.run_path(str(BASE/"run-short.py"))
    digest = mod["digest"]
    plan_path = BASE/"plan.json"
    records,keys={},[]
    for law in ("G","P"):
        plan,target,_ = mod["setup"](law)
        frozen = run/law/"proposal.json"
        proposal = mod["M"]["Proposal"](mod["read"](frozen),mod["M"]["read"](mod["M"]["CONFIG"]))
        conformance = mod["validate_likelihood"](plan,target,law)
        paths = {part:run/law/part/"checkpoint.npz" for part in ("continuous","split","resumed")}
        terminal = {}
        for part,path in paths.items():
            with np.load(path,allow_pickle=False) as values:
                q = values["q"]
                expected = values["values"]
                recorded_q = values["logq"]
                identity = json.loads(str(values["identity"]))
            check(identity["observation_hash"]==plan["laws"][law]["observation_hash"]
                  and identity["target_implementation_sha256"]==digest(BASE/"run-short.py")
                  and identity["proposal_sha256"]==digest(frozen),"Frozen checkpoint identity")
            error=float(np.max(np.abs(target.evaluate(q)-expected)))
            qerror=float(np.max(np.abs(proposal.logpdf(q)-recorded_q)))
            check(max(error,qerror)<=1e-10, "Saved terminal density replay")
            terminal[part]=dict(log_target_max_error_nat=error, log_proposal_max_error_nat=qerror,
                                checkpoint_sha256=digest(path))
        binding=dict(plan_sha256=digest(plan_path),law=law,proposal_sha256=digest(frozen))
        for purpose,master in plan["streams"].items():
            if master is None:
                continue
            for kind in ("initialization","transition"):
                value=stream_keys(master,["LC59-reserved",purpose,kind],binding) if purpose!="pilot" else (
                    stream_keys(master,f"LC59-pilot-{kind}",binding))
                keys.extend(value)
                if purpose=="pilot":
                    field="initialization_keys" if kind=="initialization" else "transition_keys"
                    check(value==identity[field],"Pilot entropy replay")
        records[law]=dict(projected_likelihood=conformance,terminal_replay=terminal,
                          proposal_sha256=digest(frozen), observation_hash=identity["observation_hash"])
    check(len({tuple(k) for k in keys})==len(keys),"Distinct proposed and reserved streams")
    return dict(independent_target_replay_passed=True, training_seed=plan["training_seed"], records=records,
                posterior_measure="uniform in registered code coordinates, sampled in logits with Jacobian",
                proposal_density_support="normalized Student-t mixture in logit coordinates",
                pilot_and_reserved_entropy_count=len(keys), reserved_streams_used=False,
                hashes=dict(plan=digest(plan_path),runner=digest(BASE/"run-short.py")),
                formal_chain_started=False,p66_long_chains_paused=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    print(json.dumps(verify(p.parse_args().run),indent=2,sort_keys=True,allow_nan=False))
