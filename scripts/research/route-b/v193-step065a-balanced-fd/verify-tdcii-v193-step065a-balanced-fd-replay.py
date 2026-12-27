#!/usr/bin/env python3
"""Cross-check native fixed-y alternative Cholesky against the original relative route."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as source:
        return file_digest(source,"sha256").hexdigest()


def require(condition,message):
    if not condition:
        raise ValueError(message)


def verify(protocol,relative,direct):
    cfg = read(protocol)
    original, updated = map(read,(relative,direct))
    limit = cfg["statistics"]["acceptance"]["fixed_y_two_step_max_nat_per_u"]
    for key in ("protocol_sha256","registry_sha256","stream","stream_root","tensor","scores","verify_fd",
                "draw_order","legacy_sampling","held_out_physical_confirmation_opened","key_policy"):
        require(original["custody"][key]==updated["custody"][key],f"Changed registered search {key}")
    for key in ("center","raw_GP_sha256","draw_blocks","independent_source_count","windows"):
        require(original[key]==updated[key],f"Changed shared input or non-derivative result {key}")
    require(updated["custody"]["protocol_sha256"]==digest(protocol) and
            updated["custody"]["fd_chart"]=="balanced_direct","Unknown alternate solver")
    witnesses = [path.parent / case["witness_file"] for path,case in ((relative,original),(direct,updated))]
    require(all(digest(path)==case["witness_sha256"] for path,case in
                zip(witnesses,(original,updated),strict=True)),"Mismatched witness files")
    known_directions = original["fixed_y"]
    comparison = {}
    max_fd = 0.
    shared = 0
    checked = set()
    with np.load(witnesses[0],allow_pickle=False) as old, np.load(witnesses[1],allow_pickle=False) as new:
        require(set(old)==set(new),"Missing same-observation witness arrays")
        for direction,new_rows in updated["fixed_y"].items():
            registered = known_directions[direction]
            require(registered["scheme"]==new_rows["scheme"] and
                    set(registered["windows"])==set(new_rows["windows"]),"Fixed-y stencil geometry changed")
            per_window={}
            for window,candidates in new_rows["windows"].items():
                require(set(candidates)==set(registered["windows"][window]),"Candidate denominator changed")
                errors = {}
                for name,stats in candidates.items():
                    stem=window+"__"+direction+"__"+name
                    raw=old[stem]
                    use=cfg["physical_runner"]["fd_observations_per_law"]
                    n0=old[stem+"__finite_difference"]
                    n1=new[stem+"__finite_difference"]
                    error = max(abs(n0-n1).ravel())
                    max_fd = max(max_fd,float(error))
                    require(error<=limit,"Exact alternative and relative FD derivative disagree beyond gate")
                    analytical = raw[:,:use].ravel()
                    fine = float(np.max(np.abs(analytical-n1[1])))
                    spread = float(np.max(np.abs(n1[0]-n1[1])))
                    np.testing.assert_allclose([stats["analytic_fine_max"],stats["coarse_fine_max"]],
                                               [fine,spread],rtol=0.,atol=1e-12)
                    require(stats["passed"]==(max(fine,spread)<=limit),"Changed registered derivative gate")
                    errors[name] = {"relative_vs_direct_abs_nat_per_u":float(error),
                                    "alternate_analytic_fine_nat_per_u":fine,"alternate_coarse_fine_nat_per_u":spread,
                                    "passed":stats["passed"]}
                    checked.add(stem+"__finite_difference")
                per_window[window]=errors
            comparison[direction]={"geometry":registered["scheme"],"alternate_method":new_rows["fd_chart"],
                                   "attempts":new_rows["fd_attempts"],"per_window":per_window}
        for key in set(old)-checked:
            require(np.array_equal(old[key],new[key]),f"Changed non-stencil witness {key}")
            shared += 1
    require(set(comparison)==set(known_directions),"Incomplete registered direction denominator")
    return {"protocol_sha256":digest(protocol),"implementation_sha256":digest(Path(__file__)),
            "center":updated["center"]["id"],"relative_receipt_sha256":digest(relative),
            "direct_receipt_sha256":digest(direct),"fixed_y_same_observation_sha256":updated["raw_GP_sha256"],
            "old_wall_seconds":original["wall_seconds"],"new_wall_seconds":updated["wall_seconds"],
            "shared_arrays_bit_identical":shared,"relative_vs_direct_fd_max_nat_per_u":max_fd,
            "unchanged_acceptance_limit_nat_per_u":limit,"fd_arrays_compared":len(checked),
            "directions":comparison,"direct_passed_original_gate":updated["fixed_y_passed"],
            "relative_passed_original_gate":original["fixed_y_passed"],"comparison_passed":True}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol",type=Path,default=Path("configs/research/route-b/v193-step065a/protocol.json"))
    ap.add_argument("--relative",type=Path,required=True)
    ap.add_argument("--direct",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    p=ap.parse_args()
    result=verify(p.protocol,p.relative,p.direct)
    with p.out.open("x") as file:
        json.dump(result,file,indent=2,allow_nan=False)
        file.write("\n")


if __name__=="__main__":
    main()
