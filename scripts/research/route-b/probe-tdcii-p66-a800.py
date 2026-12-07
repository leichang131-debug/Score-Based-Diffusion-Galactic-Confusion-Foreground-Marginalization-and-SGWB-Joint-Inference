import json
from pathlib import Path
import runpy
from time import perf_counter

import arviz
import jax
import numpy as np
import scipy
from scipy.special import logit

p = runpy.run_path('scripts/research/route-b/prepare-tdcii-p66.py')
ev = Path('results/research/route-b/p66-tdcii')
ad = json.loads((ev/'admission.json').read_bytes())
assert ad['generation_sha256'] == p['digest'](ev/'observation/generation.json')
_, plan, _, _ = p['registry']()
bounds = np.asarray(plan['prior']['bounds_code'])
rows = {}
for key, checksum in ad['receipt_sha256'].items():
    if key.endswith('-seed2'):
        continue
    receipt = ev/'targets'/f'{key}.json'
    f = p['load_posterior'](receipt, ev/'observation', expected_sha256=checksum)
    ref = json.loads(receipt.read_bytes())['probes']
    names = [k for k in ref if k=='center' or (k.startswith('tail-') and '2.95' in k)]
    measured = {}
    for name in names:
        point = ref[name]
        q = logit((np.array(point['theta']) - bounds[:,0])/np.diff(bounds,axis=1)[:,0])
        expected = point['log_likelihood'] - (np.logaddexp(0,q) + np.logaddexp(0,-q)).sum()
        begin = perf_counter()
        actual = f(q)
        initialized_seconds = perf_counter()-begin
        begin = perf_counter()
        repeat = f(q)
        steady_seconds = perf_counter()-begin
        assert actual == repeat
        absolute_error = abs(actual-expected)
        assert absolute_error <= 1e-7, (key, name, absolute_error)
        measured[name] = dict(absolute_error_nat=absolute_error, initialized_seconds=initialized_seconds,
                              steady_seconds=steady_seconds)
    rows[key] = measured
    print(key, measured, flush=True)
report = dict(backend=jax.default_backend(), numpy=np.__version__, scipy=scipy.__version__,
              arviz=arviz.__version__, jax=jax.__version__, probes=rows,
              commit=Path('repository-commit.txt').read_text().strip())
Path('a800-probe.json').write_text(json.dumps(report, indent=2)+'\n')
