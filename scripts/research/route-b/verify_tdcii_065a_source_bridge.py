"""Compare two regenerated source banks without certifying identity to old bytes."""

import argparse
from hashlib import file_digest,sha256
import json
import math
from pathlib import Path

import numpy as np


FROZEN = Path("results/research/route-b/v193-step063/source-bank.json")
KEYS = ("protocol_sha256","script_sha256","physical_parent_sha256","source_count",
        "source_ids_sha256","source_ids_file","phase_epoch_tcb_s","matrix_dimension","frequency_bins")
ROW_KEYS = ("columns","source_rows","source_ids")
QUADRATURES = ("cosine","sine")


def require(condition,message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle,"sha256").hexdigest()


def manifest_records(manifest,family):
    records=manifest[family]
    mapping={r["file"]:r for r in records}
    require(len(records)==len(mapping),f"Duplicate manifest paths in {family}")
    for name in mapping:
        path=Path(name)
        require(not path.is_absolute() and not {"..","."}.intersection(path.parts),f"Invalid bank artifact name {name}")
    return mapping


def match_identity(out,old):
    for key in KEYS:
        require(out[key]==old[key],f"Changed source catalogue or phase chart {key}")
    require(out["passed"] and old["passed"],"Unaccepted source construction")
    require(out["matrix_dimension"]==4740 and int(out["source_count"])==218547,"Incorrect full-band chart")


def row_sq(left,right):
    return np.einsum("ij,ij->i",left,left)+np.einsum("ij,ij->i",right,right)


def row_comparison(a,b):
    """Scale cosine and sine jointly to avoid fake relative error at phase nodes."""
    before=(a["cosine"],a["sine"])
    after=(b["cosine"],b["sine"])
    shape=before[0].shape
    require(len(shape)==2 and all(x.shape==shape and x.dtype==np.float64 and np.isfinite(x).all()
                                  for x in (*before,*after)),"Invalid real physical source quadrature")
    x,y=tuple(v-w for v,w in zip(before,after,strict=True))
    e=row_sq(x,y)
    n=np.maximum(row_sq(*before),row_sq(*after))
    if len(n):
        # Raw phase-independent norm magnitude. Zero rows need exact agreement;
        # never floor a nonzero source to a relative passing ratio.
        require(np.all((n!=0) | (e==0)),"A zero source gained a nonzero waveform")
        relative=np.sqrt(np.divide(e,n,out=np.zeros_like(e),where=n!=0))
        k=int(np.argmax(relative))
        return math.fsum(e),math.fsum(n),float(relative[k]),k,int((n==0).sum())
    return 0.,0.,0.,0,0


def relative_plane(a,b):
    require(a.shape==b.shape==(4740,4740) and a.dtype==b.dtype==np.float64,"Wrong foreground moment plane dimensions")
    error, reference = [],[]
    for start in range(0,len(a),160):
        x,y=a[start:start+160],b[start:start+160]
        require(np.isfinite(x).all() and np.isfinite(y).all(),"Nonfinite covariance plane")
        delta=x-y
        error.append(float(np.einsum("ij,ij->",delta,delta)))
        reference.append(max(float(np.einsum("ij,ij->",x,x)),float(np.einsum("ij,ij->",y,y))))
    q=math.fsum(reference)
    e=math.fsum(error)
    require(q>0 or e==0,"A zero moment plane changed")
    return math.sqrt(e/q) if q>0 else 0.


def main(a):
    raw=[read(x/"source-bank.json") for x in (a.left,a.right)]
    old=read(a.original)
    folders=(a.left,a.right)
    for manifest in raw:
        match_identity(manifest,old)
    id_arrays=[]
    for bank,manifest in zip(folders,raw,strict=True):
        keys=manifest["source_ids_file"]
        path=bank/keys["file"]
        require(digest(path)==keys["sha256"],"Changed regenerated source-ID bytes")
        rows=np.load(path,allow_pickle=False)
        require(rows.shape==(old["source_count"],) and rows.dtype.kind in "iu" and len(np.unique(rows))==len(rows),
                "Malformed source catalogue")
        require(sha256(np.ascontiguousarray(rows,dtype="<i8").tobytes()).hexdigest()==old["source_ids_sha256"],
                "Changed source table order")
        id_arrays.append(rows)
    require(np.array_equal(*id_arrays),"Generated source catalogues disagree")
    outputs={}
    source_visited=np.zeros(old["source_count"],dtype=bool)
    for family in ("coefficient_files","moments"):
        pin=manifest_records(old,family)
        maps=[manifest_records(x,family) for x in raw]
        require(set(maps[0])==set(maps[1])==set(pin),f"Missing or added files in {family}")
        outputs[family]=[]
        for name,ref in pin.items():
            left,right=[t[name] for t in maps]
            require(all({k:v for k,v in row.items() if k!="sha256"} ==
                        {k:v for k,v in ref.items() if k!="sha256"} for row in (left,right)),
                    f"Changed sample or band indices in {name}")
            files=[bank/name for bank in folders]
            hashes=[digest(path) for path in files]
            require(hashes==[left["sha256"],right["sha256"]],f"Manifest disagrees with regenerated bytes {name}")
            out={"file":name,"archived_sha256":ref["sha256"],"left_sha256":hashes[0],"right_sha256":hashes[1]}
            if family=="moments":
                x,y=(np.load(path,mmap_mode="r",allow_pickle=False) for path in files)
                p=relative_plane(x,y)
                out.update(relative_frobenius=p)
            else:
                with np.load(files[0],allow_pickle=False) as x, np.load(files[1],allow_pickle=False) as y:
                    require(all(np.array_equal(x[k],y[k]) for k in ROW_KEYS),f"Changed coefficient row/support {name}")
                    rows=x["source_rows"]; columns=x["columns"]
                    require(rows.shape==(ref["count"],) and rows.dtype.kind in "iu" and
                            len(np.unique(rows))==len(rows) and np.all(rows>=0) and np.all(rows<len(source_visited)) and
                            not np.any(source_visited[rows]) and np.array_equal(x["source_ids"],id_arrays[0][rows]),
                            f"Unexpected source or overlap in {name}")
                    require(columns.ndim==1 and columns.dtype.kind in "iu" and len(np.unique(columns))==len(columns) and
                            np.all(columns>=0) and np.all(columns<4740) and
                            x["cosine"].shape==(len(rows),len(columns)),f"Invalid coefficient shape {name}")
                    source_visited[rows]=True
                    e,n,worst,index,zero=row_comparison(x,y)
                    ratio=math.sqrt(e/n) if n>0 else 0.
                    out.update(relative_combined_cosine_sine_frobenius=ratio,worst_joint_row_relative=worst,
                               worst_catalogue_row=int(rows[index]),worst_source_id=int(id_arrays[0][rows[index]]),
                               zero_quadrature_rows=zero)
            outputs[family].append(out)
    require(source_visited.all(),"Incomplete decoded source rows")
    coeff, moment = (outputs[k] for k in ("coefficient_files","moments"))
    relative = {
        "max_batch_relative_frobenius":max(x["relative_combined_cosine_sine_frobenius"] for x in coeff),
        "max_source_joint_cosine_sine_row_relative":max(x["worst_joint_row_relative"] for x in coeff),
        "max_moment_plane_relative_frobenius":max(x["relative_frobenius"] for x in moment),
    }
    report={
        "archived_manifest_sha256":digest(a.original),
        "left_manifest_sha256":digest(a.left/"source-bank.json"),
        "right_manifest_sha256":digest(a.right/"source-bank.json"),
        "schema":"tdcii-065a-source-regeneration-bridge-development-v1",
        "scope":"Independently decoded numerical equivalence of two regenerations. Archived bytes checked by hash only.",
        "same_frozen_source_ids_chart_and_phase":True,
        "phase_free_row_denominator":"max of left/right joint cosine/sine L2 per source; exact required if both zero",
        "source_count":int(source_visited.sum()),
        "tolerance":a.tolerance,
        "tolerance_gate_for_rebuilt_pair_only":max(relative.values())<=a.tolerance,
        "exact_archived_byte_authority": {
            name:all(x[name+"_sha256"]==x["archived_sha256"] for family in outputs.values() for x in family)
            for name in ("left","right")
        },
        "mismatch_counts_vs_archive": {
            k:{name:sum(x[name+"_sha256"]!=x["archived_sha256"] for x in outputs[k]) for name in ("left","right")}
            for k in outputs
        },
        "bridge_error":relative,
        "moment_witness_source_bank":[x["moment_witness"] for x in (old,*raw)],
        "formal_or_frozen_inputs_substituted":False,
        "new_observation_draws":0,
        "artifacts":outputs,
        "verifier_sha256":digest(Path(__file__)),
    }
    a.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("left","right","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--original",type=Path,default=FROZEN)
    parser.add_argument("--tolerance",type=float,choices=(1e-10,),default=1e-10)
    main(parser.parse_args())
