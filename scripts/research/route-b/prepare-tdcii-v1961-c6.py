#!/usr/bin/env python3
"""Build the five development-only matrices and fixed damping controls. No chain I/O."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
from time import perf_counter as clock

import numpy as np
from tdcii_v193_step062_gaussian import DenseGaussian

CFG = Path("configs/research/route-b")
RES = Path("results/research/route-b")
SRC = Path("scripts/research/route-b")
ARCHIVE = RES / "v196-first-parallel/cache"
PIN = "2df8b659cc252fe1fa2e25f12e069ed101762271e4b491c9ed16a48de69fb3b6"


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def digest(p):
    with Path(p).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("protocol","bank","work","out"):
        ap.add_argument("--"+k, type=Path, required=True)
    a = ap.parse_args()
    check(digest(a.protocol)==PIN,"Altered child contract")
    p = json.loads(a.protocol.read_bytes())
    for path, sha in p["inputs_sha256"].items():
        check(digest(path)==sha, "Frozen input drift "+path)
    for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS"):
        check(os.getenv(k)=="1", k+" must be 1")
    a.work.mkdir(exist_ok=False)
    a.out.mkdir(exist_ok=False)
    impl = runpy.run_path(str(SRC/"run-tdcii-v196-c6-1-exact-cache.py"))
    ref = runpy.run_path(str(SRC/"audit-tdcii-v196-c6-1-algebra-refine.py"))
    ctx = impl["Context"](impl["PARENT"],a.bank)
    prev = json.loads((CFG/"v193-step062/protocol.json").read_bytes())
    hist = prev["inputs"]["historical_g"]
    g = ctx.module.field(ctx.module.checked(Path(hist["archive"]), hist["sha256"]),hist["key"])
    rhs = np.concatenate((g,ctx.physical.y),axis=0).T
    raw = [json.loads(q) for q in (ARCHIVE/"raw/nodes.jsonl").read_text().splitlines()]
    with np.load(RES/"v193-step062/solver-witness.npz",allow_pickle=False) as w:
        theta = w["theta"]
    check(rhs.shape==(4740,66) and np.array_equal(theta[:26],prev["panel"]["theta"]),"Changed panel")
    np.save(a.work/"rhs.npy",rhs,allow_pickle=False)
    identity = dict(protocol=PIN,runner=digest(__file__),bank=ctx.binding["bank"],
                    rhs=digest(a.work/"rhs.npy"),dot_known_answer=ref["known_answer"]())
    (a.out/"source.json").write_text(json.dumps(identity,indent=2,allow_nan=False)+"\n")
    for i in p["stress"]+p["curvature_order"]:
        start = clock()
        cov = ctx.physical.direct(theta[i])
        mid = clock()
        native = DenseGaussian.factor(cov)
        z0 = native.whiten(rhs)
        fingerprint = impl["stable_key"](z0)
        check(fingerprint==raw[i]["reference"]["white_sha256"],"Original chart drift at "+str(i))
        factor_start = clock()
        refined, radius = ref["refined_factor"](cov,p["tile_width"])
        elapsed = clock()-factor_start
        hashes = {}
        for key,var in (("cov",cov),("original",native.lower),("refined",refined.lower)):
            f = a.work/f"{key}-{i:02d}.npy"
            np.save(f,var,allow_pickle=False)
            hashes[f.name]=digest(f)
        data = dict(node=i,seconds=dict(direct=mid-start,cholesky_and_66_rhs=factor_start-mid,
            compensated_factor=elapsed),white_sha256=fingerprint,artifacts=hashes,
            enclosure_radius_max=radius,source_sha256=digest(a.out/"source.json"))
        (a.out/f"input-{i:02d}.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
        print(i,data["seconds"],flush=True)
        del native, refined, cov, var


if __name__=="__main__":
    main()
