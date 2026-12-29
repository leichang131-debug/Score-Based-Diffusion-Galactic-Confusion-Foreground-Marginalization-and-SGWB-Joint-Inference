from datetime import datetime, timezone
from pathlib import Path
import json, runpy, sys
root, lane=Path(sys.argv[1]),int(sys.argv[2])
path=Path('configs/research/route-b/v193-step065a/formal-executor.json')
a=runpy.run_path('scripts/research/route-b/audit-tdcii-v193-step065a-formal.py')
e=runpy.run_path('scripts/research/route-b/run-tdcii-v193-step065a-development-executor.py')
plan,jobs,h=a['verify_registration'](path)
e['registered'](path,root/'primary',full_custody=True)
worker=root/'production'/f'worker-{lane}'
roster=plan['production_lanes'][lane]
pilot=a['verify_pilot'](Path('results/research/route-b/v193-step065a-formal-execution/control-checkpoint/pilot'),
                       plan,h,jobs,allow_compact=True)
reg=a['verify_run_registration'](worker,plan,h,'production',roster)
assert reg['resume_evidence_sha256']==pilot['receipt_sha256']
assert reg['uses_verified_control_cache']
centers=sorted(p.name for p in worker.iterdir() if p.is_dir())
assert centers==roster[:len(centers)]
summaries={}
for center in centers:
    out=a['read_center'](worker,plan,h,center,jobs[center],allow_prefix=True)
    summaries[center]={
        'completed':out['completed'],'passed':out['scientific_passed'],
        'stage_checkpoint_sha256':out['stage_checkpoint_sha256'],
        'validated_artifact_count':out['validated_artifact_count']}
a['audit_invocations'](worker,'production')
from hashlib import file_digest
import numpy as np
from types import SimpleNamespace
k=runpy.run_path('scripts/research/route-b/run-tdcii-v193-step065a-formal-center.py')
for center in plan['archived_controls']:
    if center not in roster: continue
    args=SimpleNamespace(center=center,bank=root/'primary',plan=path,reference_sheets=root/'reference-sheets')
    parent,*_,identity=k['statements'](args)
    cached=root/'control-runtime'/'charts'/center/'A'
    sheet,_=k['sheet_for_control'](args,parent)
    assert sheet.shape==(4740,4740)
    inverse=root/'control-runtime'/'whitening'/center/'A'/'combined'/'inverse'
    objects={n:k['read'](cached/n) for n in ('chart/chart.json','factor/receipt.json','dominance.json')}
    assert objects['chart/chart.json']['bank_manifest_sha256']==plan['bank_manifest_sha256']
    for f,pin in objects['chart/chart.json']['array_sha256'].items():
        assert k['digest'](cached/'chart'/(f+'.npy'))==pin
    factor=objects['factor/receipt.json']
    assert factor['chart_receipt_sha256']==k['digest'](cached/'chart/chart.json')
    inv=k['read'](inverse/'receipt.json')
    assert inv['factor_sha256']==k['digest'](cached/'factor/receipt.json')
    for f,pin in inv['outputs'].items():
        assert k['digest'](inverse/f)==pin
    for f,pin in factor['original_inverse_outputs'].items():
        assert k['digest'](cached/'factor'/f)==pin
    for target,info in factor['targets'].items():
        for f,pin in info['outputs'].items():
            assert k['digest'](cached/'factor'/target/f)==pin
report={'schema':'tdcii-v193-step065a-a800-handoff-qualification-v1','plan_sha256':h,
        'time_utc':datetime.now(timezone.utc).isoformat(),'lane':lane,'qualified_centers':summaries,
        'canonical_source_rehashed':True,'pilot_compact_verified':True,
        'source_bank_sha256':plan['bank_manifest_sha256'],'registration_sha256':a['digest'](worker/'run-registration.json'),
        'invocations_sha256':a['digest'](worker/'invocations.jsonl'),'timings_sha256':a['digest'](worker/'timings.jsonl'),
        'roster':roster,**a['HOLDS']}
dest=root/f'handoff-worker-{lane}.json'
if dest.exists():
    dest=root/f'handoff-worker-{lane}-{datetime.now(timezone.utc).strftime("%H%M%S")}.json'
with dest.open('x') as stream:
    json.dump(report,stream,indent=2)
    stream.write('\n')
print('full-frozen-input-and-resume PASS',lane,len(centers),flush=True)
