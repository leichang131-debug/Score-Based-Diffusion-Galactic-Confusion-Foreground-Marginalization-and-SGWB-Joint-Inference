import json
from pathlib import Path
import runpy
from time import perf_counter

import arviz
import jax
import numpy as np
import scipy
from scipy.special import logit

p = runpy.run_path("scripts/research/route-b/prepare-tdcii-p66.py")
evidence = Path("results/research/route-b/p66-tdcii")
target = evidence/"targets/G-B-linear.json"
checksum = p["digest"](target)
admission = json.loads((evidence/"admission.json").read_bytes())
if checksum != admission["receipt_sha256"]["G-B-linear"]:
    raise ValueError("G B-linear target checksum mismatch")
contract = json.loads(target.read_bytes())
evaluate = p["load_posterior"](target,evidence/"observation",expected_sha256=checksum)
lo, hi = np.asarray(contract["contract"]["prior"]["bounds_code"]).T
rows = {}
for name in ("center", "tail--2.95", "tail--2.995", "tail--2.5"):
    row = contract["probes"][name]
    q = logit((np.asarray(row["theta"])-lo)/(hi-lo))
    expected = row["log_likelihood"]-(np.logaddexp(0,q)+np.logaddexp(0,-q)).sum()
    start = perf_counter()
    actual = evaluate(q)
    first = perf_counter()-start
    start = perf_counter()
    repeat = evaluate(q)
    steady = perf_counter()-start
    err = abs(actual-expected)
    if repeat != actual or err > 1e-7:
        raise ValueError((name,err,repeat-actual))
    rows[name] = dict(error_nat=err, first_seconds=first, steady_seconds=steady)
print(json.dumps(dict(target_sha256=checksum,rows=rows,backend=jax.default_backend(),
    versions=dict(arviz=arviz.__version__,jax=jax.__version__,numpy=np.__version__,scipy=scipy.__version__))))
