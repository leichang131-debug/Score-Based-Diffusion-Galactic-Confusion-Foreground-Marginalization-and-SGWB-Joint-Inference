from pathlib import Path
from tempfile import TemporaryDirectory
import runpy, shutil, subprocess, sys, numpy as np, scipy, mpmath
p=Path('configs/research/route-b/v193-step065a/formal-executor.json')
a=runpy.run_path('scripts/research/route-b/audit-tdcii-v193-step065a-formal.py')
plan,jobs,h=a['verify_registration'](p)
print('plan',h,'registrations',len(jobs),flush=True)
print('platform',sys.version, np.__version__,scipy.__version__,mpmath.__version__,flush=True)
print('compiler',subprocess.check_output([shutil.which('clang'),'--version'],text=True).splitlines()[0],flush=True)
k=runpy.run_path('scripts/research/route-b/run-tdcii-v193-step065a-formal-center.py')
proof=k['module']('verify-tdcii-v193-step065a-canonical-cells-tight.py')
with TemporaryDirectory() as t:
    lib,_=proof['CORE']['PART']['native_engine'](Path('scripts/research/route-b/tdcii_cov_eft.c'),Path(t)/'cov.dylib')
    print('coordinate-known',proof['known_answer'](lib),flush=True)
m=k['module']('audit-tdcii-v193-step065a-endpoint-cholesky.py')
history,_,_=m['REF']['history'](3)
names,axes,probes,masses,q=m['build_model'](np.asarray(history['center']['theta']),history)
print('model',axes.shape,probes.shape,masses.shape,q.shape,flush=True)
