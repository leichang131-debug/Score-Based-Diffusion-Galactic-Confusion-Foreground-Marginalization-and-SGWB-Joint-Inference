"""Recompute all E1 intervals via original ascending weighted empirical CDF inequalities."""
import argparse
import ctypes as ct
import gzip
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
from fractions import Fraction as F
from time import process_time as cpu, perf_counter as wall
import numpy as np

THIS=Path(__file__).resolve()
CPP=THIS.with_name("verify_v1961_tail.cpp")
RUN=THIS.with_name("run-tdcii-v1961-tail.py")
spec=importlib.util.spec_from_file_location("driver",RUN)
drv=importlib.util.module_from_spec(spec)
spec.loader.exec_module(drv)
D=4194304
S=1024


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def read(p):
    return json.loads(p.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pack(path, data):
    with path.open("xb") as f:
        f.write(gzip.compress(json.dumps(data,separators=(",",":"),sort_keys=True,
                                        allow_nan=False).encode(),mtime=0))


def kernel(folder):
    target=folder/"certificate.so"
    subprocess.run(["c++","-std=c++17","-O3","-fPIC","-shared",str(CPP),"-o",str(target)],check=True)
    fn=ct.CDLL(str(target)).verify
    fn.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*4
    fn.restype=None
    return fn


def check_cdf(fn, vectors, limits, root, layer, data):
    # Integer inverse distributions. Counts above x are used instead of
    # evaluating nearly-complete probabilities in floating point.
    combined=np.column_stack([vectors,limits])
    unique, inverse=np.unique(combined,axis=0,return_inverse=True)
    check(unique.min()>=-1 and unique[:,:16].max() <= 64 and unique[:,:16].min()>=0
          and unique[:,16].max()<=S,"invalid profiles")
    c=np.ascontiguousarray(unique[:,:16],dtype=np.uint8)
    l=np.ascontiguousarray(unique[:,16],dtype=np.int16)
    result=np.zeros(len(l),dtype=np.int64)
    rng=np.random.default_rng([root,layer,0])
    hashes=[]
    for start in range(0,D,32768):
        w=rng.multinomial(16,[.0625]*16,size=32768)
        check(w.min()>=0 and w.max()<=16 and np.all(w.sum(1)==16),"weights")
        wu=w.astype("u1")
        hashes.append(sha(wu.tobytes()))
        wt=wu.T.copy()
        if start==0:
            check(np.array_equal((w[:128]@c.T<=l).sum(axis=0),test_reference(fn,wt[:,:128].copy(),c,l)),
                  "native validation versus numpy")
        fn(len(w),len(l),wt.ctypes.data,c.ctypes.data,l.ctypes.data,result.ctypes.data)
    check(rng.bit_generator.state==data["rng"] and hashes==data["weights"],"multinomial replay")
    return result[inverse.ravel()].reshape(-1,2),len(c)


def test_reference(fn,wt,c,l):
    y=np.zeros(len(c),dtype=np.int64)
    fn(128,len(c),wt.ctypes.data,c.ctypes.data,l.ctypes.data,y.ctypes.data)
    return y


def intervals(folder,k,fixture,old,design,history,fn,whole):
    t=cpu()
    path=folder/f"layer-{k:02d}.json"
    data=read(path)
    record=whole["records"][k]
    check(data["layer"]==record["layer"]==k and data["rows"]==D and record["prefix_4096_replayed"]
          and sha(drv.encode(data))==record["data_sha256"],"receipt")
    values=old.values_for_layer(fixture,k)
    check(sha(values.tobytes())==data["input"]==history["layers"][k]["reference_input_sha256"],"input")
    vectors,limits,positions,original=[],[],[],[]
    prec=np.zeros(3,dtype=np.int64)
    rank_p,rank_a=[old.interval_ranks(D,.05,n) for n in (3822,3744)]
    for wi,w in enumerate(design["windows"]):
        for li,law in enumerate(("G","P")):
            v=values[wi,li]
            for j in range(49):
                a,lev=divmod(j,2) if j<48 else (None,None)
                key, info=data["endpoints"][len(original)]
                check(key==[w,law,a,lev],"order or denominator")
                ct_bounds,z_bounds,events,centers=info
                if a is None:
                    threshold=design["thresholds_gaussian_absolute"]["0.99"]
                    event=np.min(v[:,:,:2],axis=2)>threshold
                    check(z_bounds is None,"joint event only")
                else:
                    level=design["probabilities"][lev]
                    draw=v[:,:,a]
                    event=draw>design["thresholds_gaussian_absolute"][str(level)]
                profile=event.sum(axis=1)
                check(len(ct_bounds)==2 and ct_bounds[0]<=ct_bounds[1] and int(profile.sum())==events
                      and np.count_nonzero(profile)==centers,"counts")
                original.append(profile.tolist())
                for x,r in zip(ct_bounds,rank_p):
                    check(type(x) is int and 0<=x<=S,"count range")
                    vectors.extend([profile,profile])
                    limits.extend([x-1,x])
                    positions.append(r)
                prec += np.array([events>=40,centers>=12,
                                  F(ct_bounds[1]-ct_bounds[0],2*S)<=F(1,200 if lev==0 else 2000)])
                if a is not None:
                    ascending=np.sort(draw,kind="stable",axis=1)
                    cut=S-math.ceil(S*F(str(level)))
                    check(len(z_bounds)==2 and z_bounds[0]<=z_bounds[1],"amplitude order")
                    for x,r in zip(z_bounds,rank_a):
                        check(x in draw and np.isfinite(x),"amplitude support")
                        # q_p < x iff weights on {v >= x} <= T-ceil(pT).
                        # q_p <= x iff weights on {v > x} <= T-ceil(pT).
                        vectors.extend([[64-np.searchsorted(row,x,side=side)
                                         for row in ascending] for side in ("left","right")])
                        limits.extend([cut,cut])
                        positions.append(r)
    check(original==data["events"] and len(data["endpoints"])==294 and len(positions)==1164,
          "event profiles")
    arr,tests=check_cdf(fn,vectors,limits,fixture["fixture"]["root"],k,data)
    check(np.all(arr[:,0]<positions) and np.all(arr[:,1]>=positions),"inverse CDF bracket")
    if k==0:
        first=history["full_depth_single_column"]
        check(first["probability_counts"]==data["endpoints"][0][1][0]
              and first["amplitude"]==data["endpoints"][0][1][1] and
              arr[2:4].ravel().tolist()==first["inverse_cdf_counts"],"full archived case")
    cert=dict(layer=k,digest=record["data_sha256"],empirical_rank_brackets=arr.tolist())
    return dict(layer=k,rank_brackets=len(arr),unique_tests=tests,verified_weights=D,
                component_passes=prec.tolist(),cpu_seconds=cpu()-t),data,cert


def fallback(approx,radius,key,full):
    # Conservative preflight for one absolute-amplitude column. The synthetic
    # fixture is already authoritative; use this when validating direct paths.
    check(np.isfinite(approx).all() and np.isfinite(radius).all() and np.min(radius)>=0,"invalid radius")
    lo,hi=np.nextafter(approx-radius,-np.inf),np.nextafter(approx+radius,np.inf)
    order=np.argsort(approx,kind="stable")
    borderline=any(np.any((lo<=t)&(hi>=t)) for t in (2.5758293035489004,3.2905267314919255))
    overlap=np.any(hi[order[:-1]]>=lo[order[1:]])
    if not (borderline or overlap):
        return approx,False
    check(full is not None,"no fallback")
    replay_key,exact=full(key)
    check(replay_key==key and exact.shape==approx.shape and np.all(lo<=exact)
          and np.all(exact<=hi),"fallback mismatch")
    return exact,True


def controls(folder,reg,old,fixture,design):
    failures=[]
    def reject(label,call,reason):
        try:
            call()
        except ValueError as exc:
            check(reason in str(exc),str(exc))
            failures.append(label)
        else:
            raise ValueError(label)
    fn=drv.kernel(folder)
    a=old.values_for_layer(fixture,0)
    raw=a.copy()
    partial=folder/"partial.npz"
    pin=read(folder/"checkpoint.json")["sha256"]
    q=drv.Replay(0,a,design,fn)
    q.restore(partial,pin)
    wrong=drv.Replay(1,a,design,fn)
    reject("wrong stream",lambda:wrong.restore(partial,pin),"stream")
    raw[0,0,0,0,0]+=0.1
    wrong=drv.Replay(0,raw,design,fn)
    reject("changed input",lambda:wrong.restore(partial,pin),"stream")
    reject("checkpoint digest",lambda:q.restore(partial,"0"*64),"damaged")
    reject("incomplete draws",q.endpoints,"incomplete")
    reject("overflow",lambda:q.advance(2**64,65536),"invalid draw count")
    reject("narrowing integer overflow",lambda:q.update(np.full((64,16),2**62,np.int64)),"invalid weights")
    reject("wrong row total",lambda:q.update(np.zeros((64,16),np.int64)),"invalid weights")
    q.hist[0]=q.hist[0][:-1]
    reject("missing endpoint",q.validate,"invalid histograms")
    q=drv.Replay(0,a,design,fn)
    bad=folder/"bad.npz"
    with np.load(partial,allow_pickle=False) as src:
        arrays={k:src[k] for k in src}
    arrays["counts"][0,0]+=1
    np.savez(bad,**arrays)
    reject("damaged count",lambda:q.restore(bad,drv.sha(bad)),"invalid histograms")
    ties=np.round(a,1)
    t=design["thresholds_gaussian_absolute"]["0.99"]
    ties[:,:,:,:,0]=t
    ties[:,:,:,:,1]=0.
    ties[:,:,0,:40,1]=4.
    ties[:,:,:,:,2]=0.
    ties[:,:,15,:,2]=1.
    # All draws choose centre 15 except for the late-prefix case choosing 0.
    weights=np.zeros((64,16),np.int64)
    weights[:32,0]=16
    weights[32:,-1]=16
    z=drv.Replay(0,ties,design,fn)
    z.update(weights)
    endpoints=z.endpoints(64)
    check(z.events[0].sum()==0 and z.events[2].sum()==40 and (z.events[2]>0).sum()==1,"strict threshold")
    from tdcii_v194_clustered_tail import precision_gate
    check(not precision_gate(0,0,0,.005) and not precision_gate(40,1,0,.005)
          and precision_gate(40,12,.005,.005) and not precision_gate(40,12,.0051,.005),"precision")
    check(endpoints[4][1][1]==[0.,1.] and old.interval_ranks(40,.05,1)==(1,39),"late prefix")
    for j,(key,entry) in enumerate(endpoints):
        name,law,axis,level=key
        if axis is None:
            check(entry[0]==[0,0],"joint ties")
            continue
        col=ties[list(design["windows"]).index(name),["G","P"].index(law),:,:,axis]
        level=design["probabilities"][level]
        exact=[np.repeat(col,weight,axis=0).ravel() for weight in (weights[0],weights[-1])]
        check(entry[1]==sorted(float(np.sort(v)[math.ceil(S*level)-1]) for v in exact)
              and entry[0]==sorted(int(np.sum(v>design["thresholds_gaussian_absolute"][str(level)]))
                                   for v in exact),"literal ties or zero weights")
    # Synthetic full observations and direct projection share a frozen key.
    key=("synthetic_control",0,1)
    for selector in ([1.,t,t+.1],[1.,1.+2e-15,2.]):
        obs=np.stack([selector,np.zeros(3)],axis=1)
        oracle=lambda k:(k,np.abs(obs@np.array([1.,0.])))
        direct,radius=obs[:,0]+1e-15,np.full(3,4e-15)
        output,used=fallback(direct,radius,key,oracle)
        check(used and np.array_equal(output,obs[:,0]),"fallback")
    reject("missing fallback",lambda:fallback(direct,radius,key,None),"no fallback")
    reject("wrong fallback key",lambda:fallback(direct,radius,key,lambda k:(None,obs[:,0])),"mismatch")
    reject("inconsistent fallback",lambda:fallback(direct,radius,key,lambda k:(k,direct+.1)),"mismatch")
    check(not fallback(np.array([1.,2.]),np.zeros(2),key,None)[1],"unnecessary fallback")
    return dict(rejected=failures,strict_threshold_events=0,concentrated_events=40,
                concentrated_centers=1,concentrated_rejected=True,tied_probability=294,
                tied_amplitude=288,integral_check=[1,39],fallback_threshold_and_order=True)


def main(folder,out):
    start=wall()
    reg,old,fixture,design,archive=drv.config()
    fn=kernel(folder)
    runs={p:read(folder/(p+".json")) for p in ("whole","checkpoint","resume","processes")}
    prior=runs["processes"]
    check((prior["implementation_sha256"],prior["kernel_sha256"])==(drv.sha(RUN),drv.sha(drv.CPP)),"kernel pin")
    full,part,resumed=[runs[k] for k in ("whole","checkpoint","resume")]
    check(len({x["pid"] for x in (full,part,resumed)})==3 and
          part["rows"]==1048576 and full["chunk"]==65536 and resumed["chunk"]==32768
          and full["records"][0]["data_sha256"]==resumed["records"][0]["data_sha256"]
          and len(full["records"])==13,"resume")
    tests=controls(folder,reg,old,fixture,design)
    rows,all_raw,cert=[],[],[]
    for k in range(13):
        receipt,data,brackets=intervals(folder,k,fixture,old,design,archive,fn,full)
        print(k,receipt,flush=True)
        rows.append(receipt)
        all_raw.append(data)
        cert.append(brackets)
    out.mkdir(exist_ok=False)
    pack(out/"endpoints.json.gz",all_raw)
    pack(out/"inverse-cdf.json.gz",cert)
    (out/"timings.json").write_text(json.dumps(dict(**runs,validation=rows),indent=2)+"\n")
    cpu_audit=cpu()+resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime+resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime
    total=prior["parent_cpu_seconds"]+prior["child_cpu_seconds"]+cpu_audit
    receipt=dict(schema="v1961-tail-engineering-v1",scope=reg["scope"],protocol_sha256=drv.PIN,
                 code={p.name:drv.sha(p) for p in (THIS,CPP,RUN,drv.CPP)},
                 outputs={p.name:drv.sha(p) for p in sorted(out.iterdir())},restrictions=reg["restrictions"],
                 passed=True,physical_certification=False,formal_sample_size_issued=False,
                 may_open_development_b=False,all_cost_upper_certified=False,physical_cost_cpu_s=None,
                 physical_power=None,synthetic_centers_per_layer=16,repeats=64,
                 draws_per_layer=D,layers=13,verified_weight_rows=sum(r["verified_weights"] for r in rows),
                 probability_intervals=3822,amplitude_intervals=3744,
                 expected_tail_counts=[D/(40*m) for m in (3822,3744)],
                 ranks_one_based=[old.interval_ranks(D,.05,m) for m in (3822,3744)],
                 bracket_checks=sum(r["rank_brackets"] for r in rows),disagreements=0,
                 restart_exact_first_layer=True,archived_prefix_matches=13,full_column_match=True,
                 synthetic_probability_component_passes=dict(zip(("events","centers","halfwidth"),
                    np.sum([r["component_passes"] for r in rows],axis=0).tolist())),
                 tests=tests,worker_wall_seconds=full["wall"],worker_cpu_seconds=full["process_cpu_seconds"],
                 audit_cpu_seconds=cpu_audit,audit_wall_seconds=wall()-start,total_cpu_seconds=total,
                 peak_process_rss=max(drv.rss(),full["peak_rss_bytes"],part["rss"],resumed["peak_rss_bytes"]),
                 audit_rss_bytes=drv.rss())
    (out/"decision.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
    print(receipt)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    main(args.folder,args.out)
