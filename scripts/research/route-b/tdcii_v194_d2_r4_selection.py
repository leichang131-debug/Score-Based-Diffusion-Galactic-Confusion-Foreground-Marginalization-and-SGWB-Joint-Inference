"""Round four development and conditional selection under the existing D2 risks."""

from __future__ import annotations

import argparse
from collections import Counter
import math
from pathlib import Path

from tdcii_v194_d2_r3_selection import FAMILIES, METRICS, comparison, denominators, planning_n
from tdcii_v194_d2_r4_common import (
    ARMS, FILES, PROTOCOL_SHA256, advance_record, digest, load_protocol, read_json, require,
    stream_key, validate_advance, write_json,
)


def validate_runner(protocol, advance, path, phase, arms, rep):
    data=read_json(path)
    require(data["protocol_sha256"]==PROTOCOL_SHA256
            and data["implementation_sha256"]==digest(Path(__file__).parent/FILES["runner"])
            and data["advance_sha256"]==digest(advance) and data["phase"]==phase
            and data["stream_key"]==stream_key(protocol,phase) and data["held"]==protocol["held"],
            "Foreign D2 round four runner receipt")
    trained=data["families"]
    require(set(trained)==set(FAMILIES),"Incomplete D2 four-family denominator")
    ids=set()
    for name, count in denominators(protocol["training"]).items():
        rows=trained[name]
        cells=Counter(row["cell"] for row in rows)
        require(len(cells)==count and set(cells.values())=={rep}
                and len({r["episode_id"] for r in rows})==len(rows), f"Changed fixed-cell replication for {name}")
        for row in rows:
            require(row["episode_seed"] not in ids and set(row["arms"])==set(arms),"Changed arm pairing or reused seed")
            ids.add(row["episode_seed"])
            for arm in row["arms"].values():
                require(isinstance(arm["guards_passed"],bool) and all(isinstance(arm[k],(int,float))
                        and math.isfinite(arm[k]) and arm[k]>=0 for k in METRICS),"Invalid matched risk")
    restore=data["recovery"]
    require(restore["exact_fresh_process"] is True and restore["checked_arms"]==list(arms)
            and restore["step"]==protocol["adam"]["interrupt_after"],"Exact recovery evidence is incomplete")
    return data


def selection_record(protocol, advance):
    advance=Path(advance)
    gate=validate_advance(advance,protocol)
    train=protocol["training"]
    path=advance.parent/"weak-development.json"
    data=validate_runner(protocol,advance,path,"development",train["arms"],train["development_replicates_per_cell"])
    require(data["selection_sha256"] is None,"Development already associated with a selection")
    screen=[]
    passing=[]
    for arm in ARMS:
        result=comparison(data["families"],protocol["acceptance"],arm)
        result["engineering_eligible"]=arm in gate["eligible_arms"]
        n=planning_n(protocol["acceptance"],result) if result["passed"] and result["engineering_eligible"] else None
        result["confirmation_replicates_if_eligible"]=n
        if n is not None:
            passing.append((arm,n))
        screen.append(result)
    arm, rep=passing[0] if passing else ("baseline",None)
    return {"schema":"tdcii-v194-d2-round4-selection-v1","protocol_sha256":PROTOCOL_SHA256,
            "advance_sha256":digest(advance),"development_sha256":digest(path),
            "candidate":{"arm":arm},"status":"candidate_locked" if passing else "baseline_only",
            "confirmation_allowed":bool(passing),"confirmation_replicates_per_cell":rep,
            "screen":screen,"held":protocol["held"]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,required=True)
    parser.add_argument("--advance",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    protocol=load_protocol(args.protocol)
    value=(selection_record(protocol,args.advance) if args.advance else advance_record(protocol,args.out.parent))
    write_json(args.out,value)


if __name__=="__main__":
    main()
