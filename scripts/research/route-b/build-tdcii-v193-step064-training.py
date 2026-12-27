#!/usr/bin/env python3
"""Build shared physical observations and exact grouped-model tensor contractions."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import cho_solve, qr, svd

from tdcii_v193_step062_gaussian import DenseGaussian


PROTOCOL = Path("configs/research/route-b/v193-step064/protocol.json")
PARENT = Path("results/research/route-b/v193-step063")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text())


def file_sha(path):
    with Path(path).open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def array_sha(value,dtype="<f8"):
    return sha256(np.ascontiguousarray(value,dtype=dtype)).hexdigest()


def rng(*keys):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(keys)))


def windows(cfg):
    full = np.arange(4740).reshape(2,395,6)
    return {w["id"]:full[:,np.asarray(w["fft_bins"])-87].ravel() for w in cfg["windows"]}


def selected(cov, index):
    return cov if len(index)==len(cov) else cov[np.ix_(index,index)]


def authenticate(directory,dense,protocol,cfg):
    source = read(directory/"source-bank.json")
    covariance = read(dense/"covariance-bank.json")
    check(source["source_count"]==cfg["foreground"]["source_ids_count"]
          and source["source_ids_sha256"]==cfg["foreground"]["source_ids_sha256"]
          and covariance["protocol_sha256"]==file_sha(protocol)
          and covariance["foreground_moments_receipt_sha256"]==file_sha(directory/"source-bank.json"),
          "Source catalogue and dense bank do not use the same 06.4 freeze")
    for record in [*source["coefficient_files"],*source["moments"],source["source_ids_file"]]:
        check(file_sha(directory/record["file"])==record["sha256"],f"Source payload changed {record['file']}")
    check(len(covariance["nodes"])==len(cfg["centers"]),"Dense bank center count changed")
    for i,(node,center) in enumerate(zip(covariance["nodes"],cfg["centers"],strict=True)):
        check(node["index"]==i and node["theta"]==center["theta"]
              and file_sha(dense/node["file"])==node["sha256"],
              f"Dense bank center {i} changed")
    return source,covariance


def anchor_frames(cfg,dense,source,source_dir,bank):
    """Recover signed physical frames without reading fit/validation realizations."""
    index = windows(cfg)
    dimensions = {key:len(field) for key,field in index.items()}
    with np.load(PARENT/"tensor-witness.npz",allow_pickle=False) as archive:
        tops = {key:(archive[key+"__top_atom_rows"][0],archive[key+"__top_atom_phases"][0]) for key in index}
        check(np.array_equal(archive["theta"][0],cfg["centers"][0]["theta"]),
              "Historical source atoms were chosen in a different basis anchor")
    maps = {}
    raw = {}
    for key,(rows,_) in tops.items():
        local = np.full(4740,-1,dtype=int)
        local[index[key]] = np.arange(dimensions[key])
        maps[key] = local
        raw[key] = np.zeros((dimensions[key],len(rows)))
    weights = np.asarray(bank["nodes"][0]["foreground_band_weights"])
    angles = np.pi*.25*np.arange(4)
    for record in source["coefficient_files"]:
        with np.load(source_dir/record["file"],allow_pickle=False) as b:
            rows = b["source_rows"]
            match = {key:np.nonzero(np.isin(top,rows))[0] for key,(top,_) in tops.items()}
            if not any(x.size for x in match.values()):
                continue
            cols,c,s = (b[key] for key in ("columns","cosine","sine"))
            local = {row:j for j,row in enumerate(rows)}
            for key,positions in match.items():
                if not positions.size:
                    continue
                subset = maps[key][cols]>=0
                top,phase = tops[key]
                j = np.array([local[row] for row in top[positions]])
                angle = angles[phase[positions],None]
                signal = c[j][:,subset]*np.cos(angle)+s[j][:,subset]*np.sin(angle)
                raw[key][np.ix_(maps[key][cols[subset]],positions)] = np.sqrt(weights[record["band_index"]])*signal.T
    result = {}
    cov = np.load(dense/bank["nodes"][0]["file"],mmap_mode="r",allow_pickle=False)
    for key,index0 in index.items():
        rank = cfg["models"]["ranks"][key]
        atom = DenseGaussian.factor(selected(cov,index0)).whiten(raw[key])
        check(np.min(np.linalg.norm(atom,axis=0))>0,"A selected training basis atom was absent")
        frame,_,pivot = qr(atom,pivoting=True,mode="economic",check_finite=False)
        left,s,_ = svd(atom,full_matrices=False,check_finite=False)
        check(min(frame.shape[1],left.shape[1])>=rank,"Not enough deterministic basis vectors")
        axis = np.stack((frame[:,:rank].T,left[:,:rank].T))
        for group in axis:
            sign = np.sign(group[np.arange(rank),np.argmax(np.abs(group),axis=1)])
            group *= sign[:,None]
        union,values,_ = svd(axis.reshape(-1,len(index0)).T,full_matrices=False,check_finite=False)
        keep = values>1e-11*values[0]
        union = union[:,keep].T
        signs = np.sign(union[np.arange(len(union)),np.argmax(np.abs(union),axis=1)])
        union *= signs[:,None]
        overlap = axis @ union.T
        error = float(np.max(np.abs(axis@axis.transpose(0,2,1)-np.eye(rank))))
        repro = float(np.linalg.norm(overlap@union-axis)/np.linalg.norm(axis))
        limit = cfg["acceptance"]["orthogonality_relative_max"]
        check(max(error,repro)<=limit,"Model frame or union does not preserve within-group covariance")
        result[key]=(axis,union,overlap,{
            "axis_sha256":array_sha(axis),"union_sha256":array_sha(union),"active_union_dimension":len(union),
            "atom_policy":"Dominant historical 06.3 atoms with no fit or validation realization needed.",
            "selected_atom_row_sha256":array_sha(tops[key][0],"<i8"),
            "selected_atom_phase_sha256":array_sha(tops[key][1],"<i8"),
            "anchor_singular_values":s.tolist(),"anchor_qr_first_indices":pivot[:rank].tolist(),
            "orthogonality_max_abs":error,"union_reprojection_relative":repro,
        })
    return result


class WindowMoments:
    def __init__(self,cov,indices,axis):
        self.indices=indices
        self.model = DenseGaussian.factor(selected(cov,indices))
        self.size = len(indices)
        matrix = cho_solve((self.model.lower,True),np.eye(self.size),check_finite=False)
        self.precision = (matrix+matrix.T)*.5/self.model.scale[:,None]/self.model.scale[None,:]
        self.pull = self.model.whiten_adjoint(axis.reshape(-1,self.size).T)
        self.mapping = np.full(4740,-1,dtype=int)
        self.mapping[indices] = np.arange(self.size)
        self.target = np.zeros(len(self.pull.T))
        self.target_phase = np.zeros_like(self.target)
        self.double_trace = 0.
        self.double_trace_phase = 0.
        self.energy = 0.
        self.source_count = 0

    def update(self,cols,c,s):
        local = self.mapping[cols]
        keep = local>=0
        if not keep.any():
            return
        ii=local[keep]
        c = c[:,keep]
        s = s[:,keep]
        x,y = c@self.pull[ii],s@self.pull[ii]
        self.target += .375*((x*x+y*y)**2).sum(axis=0)
        self.target_phase += .25*(x**4+y**4+((x+y)**4+(x-y)**4)/4).sum(axis=0)
        p = self.precision[np.ix_(ii,ii)]
        pc,ps = c@p,s@p
        aa = np.einsum("ij,ij->i",c,pc)
        bb = np.einsum("ij,ij->i",s,ps)
        ab = np.einsum("ij,ij->i",c,ps)
        self.energy += .5*float(np.sum(aa+bb))
        self.double_trace += float(np.sum((3*(aa**2+bb**2)+2*aa*bb+4*ab**2)/8))
        self.double_trace_phase += .25*float(np.sum(aa**2+bb**2+((aa+bb)**2+4*ab**2)/2))
        self.source_count += len(c)


def make_draws(root,center,n_draw,n_sources):
    if center==0:
        return None
    common = np.column_stack([rng(root,center,i,1).standard_normal(4740) for i in range(n_draw)])
    matched = np.stack([rng(root,center,i,2).standard_normal((2,n_sources)) for i in range(n_draw)],axis=-1)
    phase = np.stack([rng(root,center,i,3).uniform(0.,2*np.pi,n_sources) for i in range(n_draw)],axis=-1)
    return common,matched/np.sqrt(2),np.cos(phase),np.sin(phase),array_sha(phase)


def center_bank(i,cfg,cov,ratios,source,source_dir,indices,frames,planes):
    controls = {key:WindowMoments(cov,idx,frames[key][0]) for key,idx in indices.items()}
    training = cfg["training"]
    draws = make_draws(training["data_root"],i,training["draws_per_center"],source["source_count"])
    fg = np.zeros(cov.shape)
    for ratio,plane in zip(ratios,planes,strict=True):
        fg += ratio*plane
    white_probe = np.sin(np.arange(4740*2,dtype=float).reshape(4740,2)+1.)
    response_probe = np.zeros_like(white_probe)
    visited = np.zeros(source["source_count"],dtype=bool)
    if draws:
        common,matched,cos_phase,sin_phase,_ = draws
        stationary_factor = DenseGaussian.factor(cov-fg)
        stationary = stationary_factor.unwhiten(common)
        stationary_relative_error = float(np.linalg.norm(stationary_factor.matvec(white_probe)-(cov-fg)@white_probe)
                                          /np.linalg.norm((cov-fg)@white_probe))
        gp = np.stack((stationary,stationary))
    else:
        gp,stationary_relative_error = np.empty((2,4740,0)),0.
    for record in source["coefficient_files"]:
        with np.load(source_dir/record["file"],allow_pickle=False) as w:
            col,rows,c,s = (w[k] for k in ("columns","source_rows","cosine","sine"))
        check(not visited[rows].any() and len(np.unique(rows))==len(rows),
              "Invalid source ID traversal in observations")
        visited[rows]=True
        scale = np.sqrt(ratios[record["band_index"]])
        c,s = c*scale,s*scale
        for moment in controls.values():
            moment.update(col,c,s)
        if draws:
            gp[0,col] += c.T@matched[0,rows]+s.T@matched[1,rows]
            gp[1,col] += c.T@cos_phase[rows]+s.T@sin_phase[rows]
        response_probe[col] += .5*(c.T@(c@white_probe[col])+s.T@(s@white_probe[col]))
    check(visited.all(),"Some frozen candidate source rows were not visited")
    fg_error = float(np.linalg.norm(response_probe-fg@white_probe)/np.linalg.norm(fg@white_probe))
    receipt = {"source_count":int(visited.sum()),"foreground_action_relative":fg_error,
               "stationary_action_relative":stationary_relative_error,"windows":{},
               "paired_raw_sha256":array_sha(gp),"phase_sha256":draws[-1] if draws else None}
    terms = {"raw_GP":gp.transpose(0,2,1)}
    gate = cfg["acceptance"]["moment_relative_max"]
    check(max(fg_error,stationary_relative_error)<=gate,"Raw simulator covariance decomposition does not close")
    for key,x in controls.items():
        axis,union,overlap,_ = frames[key]
        local_fg = fg if x.size==4740 else fg[np.ix_(x.indices,x.indices)]
        tr = np.einsum("ij,ij->",x.precision,local_fg)
        relative = float(np.linalg.norm(x.target-x.target_phase)/np.linalg.norm(x.target))
        trace_error = float(abs(x.energy-tr)/tr)
        h_error = float(abs(x.double_trace-x.double_trace_phase)/x.double_trace)
        check(max(relative,trace_error,h_error)<=gate,"All-source K4 or trace closure miss")
        native = np.stack([x.model.whiten(y[x.indices]) for y in gp],axis=0).transpose(0,2,1)
        active = native@union.T
        terms.update({f"{key}__{name}":value for name,value in {
            "active_GP":active,"native_GP":native,"H":np.array(x.double_trace),
            "b":x.target.reshape(axis.shape[:2]),"phase_b":x.target_phase.reshape(axis.shape[:2]),
        }.items()})
        receipt["windows"][key]={"H":x.double_trace,"H_phase":x.double_trace_phase,"trace":x.energy,"selected_sources":x.source_count,
                                  "fourth_direction_relative":relative,"white_energy_relative":trace_error,
                                  "double_trace_relative":h_error,"active_GP_sha256":array_sha(active)}
    return receipt,terms


def run(protocol,source_dir,dense,output):
    launched = perf_counter()
    cfg=read(protocol)
    source,bank=authenticate(source_dir,dense,protocol,cfg)
    check(cfg["centers"][0]["role"]=="basis_anchor","Unexpected frame construction stream")
    output.mkdir(parents=True,exist_ok=False)
    frames=anchor_frames(cfg,dense,source,source_dir,bank)
    np.savez_compressed(output/"frames.npz",**{
        key+"__"+name:value for key,(axis,union,overlap,_) in frames.items()
        for name,value in (("axis",axis),("union",union),("overlap",overlap))})
    indices=windows(cfg)
    planes=[np.load(source_dir/x["file"],mmap_mode="r",allow_pickle=False) for x in source["moments"]]
    records=[]
    for i,(center,node) in enumerate(zip(cfg["centers"],bank["nodes"],strict=True)):
        t=perf_counter()
        cov=np.load(dense/node["file"],mmap_mode="r",allow_pickle=False)
        receipt,values=center_bank(i,cfg,cov,np.asarray(node["foreground_band_weights"]),source,source_dir,indices,frames,planes)
        path=output/f"panel-{i:02d}.npz"
        np.savez_compressed(path,**values)
        records.append({**receipt,"id":center["id"],"role":center["role"],"index":i,"theta":center["theta"],
                        "file":path.name,"sha256":file_sha(path),"wall_seconds":perf_counter()-t})
        print(f"06.4 shared panel {i+1}/{len(cfg['centers'])} {center['id']}: {records[-1]['wall_seconds']:.1f}s",flush=True)
    payload={"protocol_sha256":file_sha(protocol),"runner_sha256":file_sha(Path(__file__)),
             "source_bank_sha256":file_sha(source_dir/"source-bank.json"),"dense_bank_sha256":file_sha(dense/"covariance-bank.json"),
             "source_count":source["source_count"],"source_ids_sha256":source["source_ids_sha256"],
             "observation_realizations_per_law":cfg["training"]["draws_per_center"]*(len(records)-1),
             "frame_sha256":file_sha(output/"frames.npz"),"frames":{key:x[3] for key,x in frames.items()},
             "centers":records,"panel_scope":"Common Gaussian non-foreground plus true source-by-source phase P or matched Gaussian G foreground. Project the same raw realization to all windows.",
             "data_seed_policy":"PCG64 SeedSequence([data_root,center,realization,component]); separate component streams 1 (stationary), 2 (matched source cosine/sine), 3 (source phase). Source draws are indexed by the frozen catalogue row. Basis anchor produces no realizations.",
             "wall_seconds":perf_counter()-launched,"passed":True}
    (output/"panel-receipt.json").write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol",type=Path,default=PROTOCOL)
    ap.add_argument("--dense-bank",type=Path,required=True)
    ap.add_argument("--source-bank",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    run(args.protocol,args.source_bank,args.dense_bank,args.out)


if __name__=="__main__":
    main()
