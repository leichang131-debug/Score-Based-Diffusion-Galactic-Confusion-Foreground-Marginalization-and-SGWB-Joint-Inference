#!/usr/bin/env python3
"""Cross-check packed quartic coordinate sheets against the independent phase polynomial."""

import argparse
import json
from pathlib import Path
import runpy

import numpy as np

CODE = Path("scripts/research/route-b/replay-tdcii-v193-step065a-coordinate-sheet.py")
SHEET = runpy.run_path(str(CODE))
outward, digest, read, require, write = (SHEET[k] for k in ("outward", "digest", "read", "require", "write"))
METHOD = SHEET["METHOD"]
TINY, UNIT = SHEET["TINY"], SHEET["UNIT"]
mm = METHOD["matmul"]


def dot(left, right, radii):
    """Contraction with nonnegative operands and an entrywise uncertainty on right."""
    n = left.shape[1]
    mid = mm(left,right)
    rad = mm(left,radii)
    return mid, outward(rad+(2*n+16)*UNIT*(mid+rad)+(32*n)*TINY,2*n+24)


def run(args):
    actual = read(args.actual)
    sheet_path = args.sheet/"receipt.json"
    sheet = read(sheet_path)
    require(all(sheet[k] == actual[k] for k in ("center","bank","target","thresholds",*SHEET["FLAGS"]))
            and sheet["arrays_sha256"] == actual["arrays_sha256"]
            and sheet["coordinate_sheet_runner_sha256"] == digest(CODE)
            and all(actual["inputs_sha256"][k] == sheet["inputs_sha256"][k] for k in
                    ("protocol","chart","source","inverse","factor","dominance"))
            and sheet["source_count"] == actual["replay"]["sources"] == 218547
            and sheet["coefficient_batches"] == actual["replay"]["batches"] == 720
            and sheet["phase_rays"] == actual["replay"]["four_phase_rays"] == 4,
            "Source, phase, chart, frozen weights or solver changed")
    arrays={}
    for k in ("upper","norm","error"):
        path = args.sheet/f"{k}.npy"
        require(digest(path) == sheet["coordinate_files_sha256"][path.name], "Packed coordinate SHA mismatch")
        arrays[k] = np.load(path, mmap_mode="r", allow_pickle=False)
    for k in ("axes","masses"):
        path = args.chart/f"{k}.npy"
        require(digest(path) == sheet["arrays_sha256"][path.name], "Frozen model geometry changed")
        arrays[k] = np.load(path, allow_pickle=False)
    upper, norm, error, axes, masses = (arrays[k] for k in ("upper","norm","error","axes","masses"))
    n = 4740
    require(upper.shape == (n,n) and norm.shape == error.shape == (n,) and axes.shape == (256,n) and
            masses.shape == (6,256) and np.all(masses >= 0), "Malformed coordinate or model arrays")
    weights = axes**2
    steps = sheet["positive_dot_accumulation_operations"]
    hi_terms, hi_radii = [], []
    coord = np.arange(n)[None,:]
    for start in range(0,n,192):
        stop = min(n,start+192)
        sel = slice(start,stop)
        mask = np.arange(start,stop)[:,None] < coord
        tile = upper[sel]*mask
        rad = SHEET["entry_radius"](tile,norm[sel,None],norm[None,:],error[sel,None],error[None,:],steps,874188)*mask
        product, uncertainty = dot(weights,tile.T,rad.T)
        partial = product*weights[:,sel]
        err = outward((uncertainty+20*UNIT*(product+uncertainty))*weights[:,sel]+64*TINY,24)
        m, own = METHOD["tree_sum"](partial,1)
        hi_terms.append(m)
        hi_radii.append(outward(own+METHOD["sum_up"](err,1)+64*TINY))
    mixed, mix_rad = METHOD["balanced_merge"](hi_terms,hi_radii)
    mid = upper.diagonal()
    diagonal_radius = SHEET["entry_radius"](mid,norm,norm,error,error,steps,874188)
    diag, diag_rad = dot(weights**2,mid[:,None],diagonal_radius[:,None])
    diag_rad = outward(diag_rad[:,0]+32*UNIT*np.abs(diag[:,0])+64*TINY,24)
    diag = diag[:,0]
    result={}
    for index,(name,families) in enumerate(actual["endpoints"].items()):
        terms={}
        for family, value, radius in (("diagonal",diag,diag_rad),("mixed",mixed,mix_rad)):
            p, r = METHOD["positive_compensated_contraction"](masses[index], np.zeros(256),value,radius)
            a = families[family]
            q = a["q_lower"]
            point = -2*p
            difference = abs(point-a["signed_minus_2c"])
            bound = float(outward(2*r+a["contraction_arithmetic_radius"]+32*UNIT*difference+64*TINY,24))
            require(q > 0 and difference <= bound, f"Packed sheet and algebraic phase closure failed for {name}/{family}")
            terms[family] = {"gap_over_frozen_q": difference/q, "combined_arithmetic_upper_over_q":bound/q,
                             "passed":True}
        result[name]=terms
    return {"schema":"tdcii-v193-step065a-explicit-sheet-versus-polynomial-v1",
            "center":sheet["center"],"bank":sheet["bank"],"target":sheet["target"],
            "sheet_receipt_sha256":digest(sheet_path),"full_contraction_receipt_sha256":digest(args.actual),
            "implementation_sha256":digest(Path(__file__)),"diagonal":n,"strict_mixed":n*(n-1)//2,
            "coefficient_batches":720,"source_count":218547,"phase_rays":4,
            "recomputed_endpoints":len(result)*2,"passes":len(result)*2,"endpoints":result,
            "historical_source_error_certified":False,**{k:sheet[k] for k in SHEET["FLAGS"]}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("sheet","chart","actual","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    write(args.out,run(args))


if __name__=="__main__":
    main()
