"""Freeze and execute the dedicated R6 joint-scale certificate."""
from pathlib import Path
import sys
import time
import numpy as np

from tdcii_v194_d2_r2_common import digest, read_json, write_json, require
import tdcii_v1961_d2_gram as gram

CONFIG=Path("configs/research/route-b/v1961-first-parallel/d2/protocol.json")
PIN="905cf460a6cf8ec5cd920cc14d4ec52f645999d1d64f7a0daa82cff99681b562"


def inputs():
    require(digest(CONFIG)==PIN,"R6 protocol changed")
    cfg=read_json(CONFIG)
    for path,pin in cfg["inputs_sha256"].items():
        require(digest(path)==pin,"Changed R6 source "+path)
    return cfg


if __name__ == "__main__":
    cfg=inputs()
    out=Path(sys.argv[1])
    out.mkdir(exist_ok=True,parents=True)
    code={Path(x).name:digest(x) for x in (__file__,gram.__file__)}
    seed=[cfg["streams"]["root"],cfg["streams"]["gram"]]
    freeze=out/"gram-lock.json"
    write_json(freeze,dict(protocol=PIN,code=code,seed=seed))
    start=time.process_time()
    panel=gram.run(cfg,np.random.default_rng(np.random.SeedSequence(seed)))
    write_json(out/"gram.json",dict(lock=digest(freeze),cpu_seconds=time.process_time()-start,**panel))
    print({k:v for k,v in panel.items() if k not in ["rows","negative_controls"]})
