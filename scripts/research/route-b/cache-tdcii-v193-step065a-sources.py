#!/usr/bin/env python3
"""Build a lossless, local, memory-mapped cache of the accepted source bank."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-bank",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    source=args.source_bank/"source-bank.json"
    accepted=Path("results/research/route-b/v193-step063/source-bank.json")
    signature=digest(source)
    if signature!=digest(accepted):
        raise ValueError("Unaccepted source bank")
    bank=json.loads(source.read_text())
    args.out.mkdir(parents=True,exist_ok=False)
    cache=[]
    for row in bank["coefficient_files"]:
        path=args.source_bank/row["file"]
        if digest(path)!=row["sha256"]:
            raise ValueError(f"Changed source coefficient file {path}")
        prefix=Path(row["file"]).stem
        items={}
        with np.load(path,allow_pickle=False) as src:
            for name in ("columns","source_rows","source_ids","cosine","sine"):
                target=args.out/f"{prefix}-{name}.npy"
                np.save(target,src[name],allow_pickle=False)
                items[name]={"file":target.name,"sha256":digest(target)}
        cache.append(items)
    manifest={"source_bank_sha256":signature,"builder_sha256":digest(__file__),"units":cache}
    (args.out/"cache.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
