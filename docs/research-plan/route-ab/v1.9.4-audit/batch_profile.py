"""Workload estimates only. Input is a directory of frozen development reference files."""
from pathlib import Path
import csv, json, hashlib, sys
import numpy as np
root=Path(sys.argv[1])
bank=(root/'source-bank.json').read_bytes()
assert hashlib.sha256(bank).hexdigest()=='c4c37e068e7d71152124826eda1a8143839d5d484c542a2bdc6107423bd98607'
reg=json.loads(bank)
out=[]
for j,item in enumerate(reversed(reg['coefficient_files']),1):
    path=root/item["file"]
    assert hashlib.sha256(path.read_bytes()).hexdigest()==item["sha256"]
    with np.load(path,allow_pickle=False) as z:
        n=4740-int(z['columns'].min())
        assert len(z['source_rows'])==item['count']
    k=4*item['count']
    out.append(dict(order=j,batch=path.name,n=n,k=k,n2k=n*n*k))
assert len(out)==720 and sum(r['k'] for r in out)==4*218547
total=sum(r['n2k'] for r in out)
def share(rows):return sum(r['n2k'] for r in rows)/total
print('Batches',len(out),'n^2 k proxy',total)
for k in [448,1000,2048]:print('k>=',k,share([r for r in out if r['k']>=k]))
print('first 360',share(out[:360]),'last 90',share(out[-90:]))
with (Path(sys.argv[2])/'batch_profile.csv').open('x') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]))
    w.writeheader();w.writerows(out)
