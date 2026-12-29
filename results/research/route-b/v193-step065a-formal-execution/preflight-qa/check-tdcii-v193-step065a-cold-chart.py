#!/usr/bin/env python3
"""Exercise cold chart signature, custody and factor assembly on a synthetic case."""

import argparse
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    loaded=runpy.run_path(str(args.kernel))
    kernel=loaded["chart_stage"].__globals__
    engines=kernel["module"]("build-tdcii-v193-step065a-triangle-forward-repaired-chart.py")
    core=engines["CORE"]
    chart_globals=engines["chart"].__globals__
    assert chart_globals["CORE"] is core
    n=8
    kernel["N"]=n
    core["DIM"]=n
    parent=loaded["read"](loaded["REFERENCE"])
    frozen=loaded["read"](loaded["RECORDS"]/"inventory-52-preflight.json")
    job=frozen["jobs"][0]
    history=loaded["read"](Path("results/research/route-b/v193-step065a/development-a/center-000.json"))
    assert history["center"]["theta_sha256"]==job["theta_sha256"]==core["array_pin"](history["center"]["theta"])
    assert history["raw_GP_sha256"]==job["raw_pair_sha256"]
    archive=Path("results/research/route-b/v193-step065a/development-a")
    assert loaded["digest"](archive/"center-000.json")==job["archived_receipt_sha256"]
    assert loaded["digest"](archive/"center-000.npz")==job["archived_witness_sha256"]
    # Only immutable archive metadata and hashes above. All numerical work below
    # is synthetic and does not evaluate center-000 or build any true covariance.
    swapped={"center":{"id":"a-000","theta":history["center"]["theta"]}}
    core["REF"]["history"] = lambda ordinal: (swapped,None,None)
    models=parent["models"]
    core["build_model"] = lambda theta, past: (
        models, np.full((256,n),.25),np.full((24,n),.125),np.full((6,256),.375),np.full((6,4),.5))
    stationary=np.diag(np.arange(8)+2.)+np.full((8,8),.03125)
    core["OLD"]["centered_stationary"] = lambda theta, bank: (stationary,np.arange(1,8)*.125)
    module=kernel["module"]
    kernel["module"] = lambda name: engines if name=="build-tdcii-v193-step065a-triangle-forward-repaired-chart.py" \
        else module(name)
    with TemporaryDirectory(prefix="tdcii-065a-cold-fixture-") as path:
        root=Path(path)
        output,bank=root/"out",root/"source"
        output.mkdir()
        (bank/"fine").mkdir(parents=True)
        fine,bands={"bands":[]},{"moments":[]}
        for i in range(7):
            gram=np.outer(np.arange(1,9),np.arange(1,9))*(2.**(-14-i))
            arr=np.stack((gram,np.zeros_like(gram),np.zeros_like(gram)))
            raw,bundle=bank/f"raw-{i}.npy",bank/"fine"/f"band-{i:02d}.npy"
            np.save(raw,gram)
            np.save(bundle,arr)
            fine["bands"].append({"bundle_sha256":loaded["digest"](bundle),
                                  "stored_plane_sha256":loaded["digest"](raw)})
            bands["moments"].append({"file":raw.name})
        identity={"center":"a-000","bank":"A","source_bank_sha256":"fixture-bank",
                  "fine_gram_sha256":"fixture-gram", "formal_plan_sha256":"fixture-plan",**loaded["FLAGS"]}
        loaded["chart_stage"](SimpleNamespace(center="a-000",out=output,bank=bank,control_runtime=None),
                              parent,bands,fine,job,identity)
        science=loaded["read"](output/"science.json")
        assert science["passed"] and science["observed_dimensions"]==n
        assert science["observed_band_count"]==7 and science["stationary_positive"]
        assert set(science["inverse_array_sha256"])=={"inverse-hi.npy","inverse-lo.npy"}
    proof={"scope":"cold chart API synthetic fixture with archived identity verification",
           "kernel_sha256":loaded["digest"](args.kernel),
           "archived_center_metadata_sha256":job["archived_receipt_sha256"],
           "archived_pair_file_sha256":job["archived_witness_sha256"],
           "synthetic_dimension":n,"gram_bands":7,"factor_upper":science["factor_upper"],
           "inverse_defect_upper":science["inverse_defect_upper"],"physical_center_started":False,"passed":True}
    with args.out.open("x") as f:
        json.dump(proof,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
