"""E1 synthetic whole-centre test. Run from repository root, in single-thread mode."""
import argparse
import ctypes as ct
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
from time import process_time as cpu, perf_counter as wall

import numpy as np

PIN = "4a48c43b168e1bd2f0aea33c05da7f9b5bed042002c6741ab8dd2da55db0222e"
HERE = Path(__file__).resolve().parent
SCRIPT = Path("scripts/research/route-b")
PROTOCOL = Path("configs/research/route-b/v1961-first-parallel/tail/protocol.json")
CPP = HERE / "tdcii_v1961_tail.cpp"
HISTORY = Path("results/research/route-b/v196-first-parallel/tail/tail-stream.json")
N, R, T, D = 16, 64, 1024, 4194304
CHUNK, SPLIT, ALT = 65536, 1048576, 32768
PH, AH = (294, 1025), (288, 1024)


def require(test, reason):
    if not test:
        raise ValueError(reason)


def digest(x):
    return hashlib.sha256(x).hexdigest()


def sha(path):
    return digest(Path(path).read_bytes())


def encode(data):
    return json.dumps(data, sort_keys=True, allow_nan=False).encode()


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def write(path, obj):
    with path.open("xb") as target:
        target.write(encode(obj)+b"\n")


def config():
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        require(os.environ.get(name) == "1", name)
    require(sha(PROTOCOL) == PIN, "protocol")
    reg = json.loads(PROTOCOL.read_bytes())
    for path, pin in reg["pinned"].items():
        require(sha(path) == pin, path)
    spec = importlib.util.spec_from_file_location("old", SCRIPT / "benchmark-tdcii-v195-e-full-tail-family.py")
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    fixture, design = old.load_protocol(Path.cwd(), Path("configs/research/route-b/v195-step065a-e-cost/protocol.json"))
    require(N*R == T and D == reg["gates"]["draws_per_layer"] and
            fixture["fixture"]["root"] == reg["inputs"]["root"] == 991950731 and
            reg["inputs"]["layers"] == design["layers"] and reg["inputs"]["windows"] == design["windows"]
            and reg["inputs"]["thresholds"] == design["thresholds_gaussian_absolute"], "configuration")
    return reg, old, fixture, design, json.loads(HISTORY.read_bytes())


def compile_kernel(folder):
    target = folder / "hist.so"
    subprocess.run(["c++", "-std=c++17", "-O3", "-shared", "-fPIC", str(CPP), "-o", str(target)], check=True)


def kernel(folder):
    fn = ct.CDLL(str(folder / "hist.so")).accumulate
    fn.argtypes = [ct.c_int] + [ct.c_void_p]*5
    fn.restype = ct.c_int
    return fn


class Replay:
    def __init__(self, layer, data, design, fn):
        require(type(layer) is int and 0 <= layer < 13 and data.shape == (3,2,N,R,24)
                and data.dtype == np.float64 and np.isfinite(data).all() and data.min() >= 0, "invalid input")
        self.fn = fn
        self.layer = layer
        self.rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([991950731,layer,0])))
        self.hist = [np.zeros(s, np.int64) for s in (PH, AH)]
        self.rows, self.transcript = 0, []
        self.input = digest(data.tobytes())
        self.identity = digest(encode([PIN, sha(__file__), sha(CPP), self.input, layer, np.__version__]))
        tables, profiles, self.keys = [], [], []
        for wi, window in enumerate(design["windows"]):
            for li, law in enumerate(design["laws"]):
                v = data[wi,li]
                thresholds = design["thresholds_gaussian_absolute"]
                for axis in range(24):
                    tables.append(v[...,axis].ravel())
                    for j, level in enumerate(("0.99","0.999")):
                        self.keys.append((window,law,axis,j))
                        profiles.append(np.sum(v[...,axis] > thresholds[level],axis=1))
                self.keys.append((window,law,None,None))
                profiles.append(np.sum((v[...,0]>thresholds["0.99"]) &
                                       (v[...,1]>thresholds["0.99"]), axis=1))
        self.events = np.stack(profiles).astype(np.uint8)
        table = np.array(tables)
        ids = np.argsort(-table, axis=1, kind="stable")
        self.order = np.ascontiguousarray(ids//R, dtype=np.uint8)
        self.sorted = np.take_along_axis(table, ids, axis=1)[:,::-1].copy()
        require(self.events.shape == (294,N) and self.events.max() <= R and self.order.shape == (144,T)
                and self.order.max() < N and T <= np.iinfo(np.uint16).max, "kernel domain")
        self.timing = dict(weight=0., integer_kernel=0., weight_check=0.)

    def update(self, w):
        t = cpu()
        require(len(w) > 0 and len(w) % 64 == 0 and len(w) <= CHUNK and self.rows + len(w) <= D,
                "invalid block or overflow")
        require(w.dtype == np.int64 and w.shape == (len(w),N) and w.min() >= 0 and w.max() <= N and
                np.all(w.sum(1)==N), "invalid weights")
        byte = np.ascontiguousarray(w,dtype=np.uint8)
        for i in range(0,len(w),ALT):
            self.transcript.append(digest(byte[i:i+ALT].tobytes()))
        wt = np.ascontiguousarray(byte.T)
        self.timing["weight_check"] += cpu()-t
        t = cpu()
        require(self.fn(len(w), *(x.ctypes.data for x in (wt, self.events, self.order, *self.hist)))==0, "hist")
        self.timing["integer_kernel"] += cpu()-t
        self.rows += len(w)

    def advance(self, stop, chunk):
        require(self.rows <= stop <= D and chunk in (CHUNK,ALT) and stop % 64 == 0, "invalid draw count")
        while self.rows < stop:
            t = cpu()
            w = self.rng.multinomial(N, np.full(N,1/N), size=min(stop-self.rows,chunk))
            self.timing["weight"] += cpu()-t
            self.update(w)

    def validate(self):
        require(len(self.hist)==2 and all(a.shape == shape and a.dtype == np.int64 and a.min()>=0
                and a.max() <= self.rows and np.all(a.sum(1)==self.rows)
                for a,shape in zip(self.hist,(PH,AH))), "invalid histograms")

    def metadata(self):
        return dict(identity=self.identity, rows=self.rows, histograms=[digest(a.tobytes()) for a in self.hist],
                    rng=self.rng.bit_generator.state, weights=self.transcript)

    def save(self, dst):
        self.validate()
        temp = dst.with_suffix(".partial")
        with temp.open("xb") as f:
            np.savez(f, counts=self.hist[0], ranks=self.hist[1], meta=np.frombuffer(encode(self.metadata()), np.uint8))
            f.flush()
            os.fsync(f.fileno())
        temp.replace(dst)
        return sha(dst)

    def restore(self, path, pin):
        require(sha(path)==pin,"damaged checkpoint")
        with np.load(path,allow_pickle=False) as q:
            meta = json.loads(q["meta"].tobytes())
            require(meta["identity"]==self.identity and meta["rows"]==SPLIT and len(meta["weights"])==SPLIT//ALT,
                    "stream or cursor mismatch")
            self.hist=[q["counts"],q["ranks"]]
        self.rows = SPLIT
        self.validate()
        self.transcript = meta["weights"]
        self.rng.bit_generator.state = meta["rng"]
        require(self.metadata()==meta, "state mismatch")

    def endpoints(self, depth=D):
        require(self.rows==depth, "incomplete draws")
        self.validate()
        positions = []
        for hist,m in zip(self.hist,(3822,3744)):
            # Exact integer ranks. Both ranks one based.
            den = 40*m
            ranks = ((depth+den-1)//den, depth-depth//den)
            positions.append(np.array([np.searchsorted(row,ranks) for row in hist.cumsum(1)]))
        result = []
        j = 0
        for i,key in enumerate(self.keys):
            amp = None
            if key[2] is not None:
                amp = self.sorted[j//2,positions[1][j]].tolist()
                j+=1
            c = self.events[i]
            result.append((key,[positions[0][i].tolist(),amp,int(c.sum()),int(np.count_nonzero(c))]))
        require(j==288 and len(result)==294, "missing columns")
        return result


def run(folder, mode):
    start, clk=cpu(), wall()
    reg,old,fix,design,archive=config()
    fn=kernel(folder)
    checkpoint=folder/"partial.npz"
    records=[]
    for layer in range(13 if mode=="whole" else 1):
        t=cpu()
        panel=old.values_for_layer(fix,layer)
        instance=Replay(layer,panel,design,fn)
        source=archive["layers"][layer]
        require(instance.input==source["reference_input_sha256"],"fixture hash")
        setup=cpu()-t
        if mode=="interrupt":
            instance.advance(SPLIT,CHUNK)
            pin=instance.save(checkpoint)
            write(folder/"checkpoint.json",dict(sha256=pin,rows=instance.rows,size=checkpoint.stat().st_size,
                                                cpu=cpu()-start,wall=wall()-clk,rss=rss(),pid=os.getpid()))
            os._exit(73)
        if mode=="resume":
            instance.restore(checkpoint,json.loads((folder/"checkpoint.json").read_bytes())["sha256"])
        if mode=="whole":
            prefix=Replay(layer,panel,design,fn)
            prefix.advance(4096,CHUNK)
            require(digest(encode(prefix.endpoints(4096)))==source["endpoint_sha256"],"4096 prefix")
        instance.advance(D,CHUNK if mode=="whole" else ALT)
        endpoints=instance.endpoints()
        if layer==0:
            single=archive["full_depth_single_column"]
            require(endpoints[0][1][:2]==[single["probability_counts"],single["amplitude"]],"archived axis")
        parts=instance.metadata()
        parts.update(layer=layer,input=instance.input,events=instance.events.tolist(),endpoints=endpoints)
        if mode=="whole":
            write(folder/f"layer-{layer:02d}.json",parts)
        else:
            other=json.loads((folder/f"layer-{layer:02d}.json").read_bytes())
            require(encode(parts)==encode(other),"restart differs")
        records.append(dict(layer=layer,setup_cpu_seconds=setup,timing=instance.timing,
                            data_sha256=digest(encode(parts)),prefix_4096_replayed=mode=="whole"))
        print(mode,layer,instance.timing,"elapsed",wall()-clk,flush=True)
    write(folder/(mode+".json"),dict(records=records,mode=mode,logical_rows=instance.rows,chunk=CHUNK if mode=="whole" else ALT,
                                     process_cpu_seconds=cpu()-start,wall=wall()-clk,peak_rss_bytes=rss(),pid=os.getpid(),
                                     protocol=PIN,numpy=np.__version__,platform=platform.platform(),compiler=subprocess.check_output(
                                         ["c++","--version"]).decode().splitlines()[0],
                                     array_bytes=dict(count_and_rank_histograms=sum(h.nbytes for h in instance.hist),
                                                      weights_int64=CHUNK*N*8,order=instance.order.nbytes,fixture=panel.nbytes,
                                                      ascending=instance.sorted.nbytes)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--mode",choices=["whole","interrupt","resume"])
    args=parser.parse_args()
    if args.mode:
        run(args.folder,args.mode)
        return
    args.folder.mkdir(exist_ok=False)
    t=wall()
    compile_kernel(args.folder)
    for mode in ("whole","interrupt","resume"):
        x=subprocess.run([sys.executable,"-B",__file__,str(args.folder),"--mode",mode])
        require(x.returncode==(73 if mode=="interrupt" else 0),mode)
    children=resource.getrusage(resource.RUSAGE_CHILDREN)
    write(args.folder/"processes.json",dict(included="compiler, whole, intentional exit 73, resume",
           implementation_sha256=sha(__file__),kernel_sha256=sha(CPP),wall=wall()-t,
           child_cpu_seconds=children.ru_utime+children.ru_stime,parent_cpu_seconds=cpu()))


if __name__=="__main__":
    main()
