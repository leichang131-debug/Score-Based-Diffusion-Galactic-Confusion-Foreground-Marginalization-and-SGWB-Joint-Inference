"""Re-evaluate all four split-arithmetic certificates in the archived order."""
import concurrent.futures
import contextlib
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

BASE = Path("results/research/route-b/v196-first-parallel/capacity")
CFG = Path("configs/research/route-b/v1961-first-parallel/moments/protocol.json")
sys.path.insert(0, str(BASE))


def one(center):
    import reachability as r
    started, cpu = time.monotonic(), time.process_time()
    p = r.read(BASE/"protocol.json")
    assert r.digest(BASE/"protocol.json") == r.read(CFG)["pins"][str(BASE/"protocol.json")]
    for file, pin in p["sha256_pins"].items():
        assert r.digest(Path(file)) == pin
    rec = r.archive_centres(p)[center]
    root = Path(os.environ["BANK_ROOT"])
    bank = root/"primary"
    manifest = r.verified(bank/"source-bank.json", p["bank_manifest_sha256"])
    with contextlib.redirect_stdout(sys.stderr):
        out = r.labels(p, bank, root/"charts"/center/"A", root/"whitening"/center/"A/combined/inverse",
                       center, rec, manifest, True, True)
    keys = ("gram", "gram_radius", "trace", "trace_radius", "label", "arithmetic_radius",
            "whitening_radius", "independent_label", "independent_arithmetic_radius",
            "independent_whitening_radius", "passed")
    fp = BASE/(center+"-labels.npz")
    with r.verified(fp, r.read(CFG)["pins"][str(fp)], True) as a:
        assert set(keys)==set(a.files)
        for key, arr in zip(keys, out[:-1], strict=True):
            assert a[key].dtype == arr.dtype and a[key].shape == arr.shape
            assert a[key].tobytes() == arr.tobytes(), (center, key)
    anchor = r.read(BASE/"reachability.json")["controls"][center]["label_receipt"]
    assert out[-1] == anchor["projection_report"] and out[-2].all()
    return dict(center=center, label_count=len(out[-2]), npz_pin=r.digest(fp),
                identical_arrays=keys, projection_receipt_equal=True,
                wall_s=time.monotonic()-started, cpu_s=time.process_time()-cpu)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep assertions on")
    start = time.monotonic()
    assert hashlib.sha256((BASE/"reachability.py").read_bytes()).hexdigest() == "d0ca515eee999cf9396c4c41762eaa7a07b6923238be4affc043f2be50a4725d"
    assert hashlib.sha256(CFG.read_bytes()).hexdigest() == "e6cf95a2dc62f98ad21b11235e3fa7f9dee95e34dd3d9afe5ae32bfc35e364d1"
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as executor:
        details = list(executor.map(one, json.loads(CFG.read_bytes())["gates"]["centers"]))
    print(json.dumps(dict(controls=details, wall_s=time.monotonic()-start), indent=2))
