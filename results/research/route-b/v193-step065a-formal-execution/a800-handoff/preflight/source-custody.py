from datetime import datetime, timezone
from pathlib import Path
import json, runpy,sys
bank=Path(sys.argv[1])
out=Path(sys.argv[2])
e=runpy.run_path('scripts/research/route-b/run-tdcii-v193-step065a-development-executor.py')
p=Path('configs/research/route-b/v193-step065a/formal-executor.json')
spec,_=e['registered'](p,bank,full_custody=True)
custody=e['read'](e['BASE']/'bank-custody.json')
with out.open('x') as handle:
    json.dump({"schema":"tdcii-v193-step065a-a800-frozen-bank-custody-v1",
       "utc":datetime.now(timezone.utc).isoformat(),"qualified":True,
       "plan_sha256":e['digest'](p),"bank_manifest_sha256":spec['bank_manifest_sha256'],
       "file_count":len(custody['artifacts']),"bytes":sum((bank/row['file']).stat().st_size for row in custody['artifacts']),
       "canonical_custody_sha256":e['digest'](e['BASE']/'bank-custody.json'),**e['HOLD']},handle,indent=2)
    handle.write('\n')
