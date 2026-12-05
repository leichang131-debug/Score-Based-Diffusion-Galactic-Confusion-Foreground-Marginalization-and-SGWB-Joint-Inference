#!/usr/bin/env python3
"""Exercise the serialized R2 proposal through both physical samplers."""

import argparse
import json
from pathlib import Path
import runpy
import tempfile

import numpy as np


R = runpy.run_path(str(Path(__file__).with_name("run-tdcii-p6-mixing.py")))


def verify(root):
    proposal=root/"proposal.json"
    fit=R["read"](proposal)
    digest=R["S"]["digest"](proposal)
    acceptance=R["read"](root/"acceptance.json")
    if acceptance["status"]!="passed" or acceptance["proposal_sha256"]!=digest:
        raise ValueError("R2 artifact does not match its acceptance receipt")
    config=R["read"](R["CONFIG"])
    checks={}
    with tempfile.TemporaryDirectory(prefix="tdcii-r2-smoke-") as scratch:
        s=Path(scratch)
        t, ident=R["load_target"]("P")
        for method in ("direct_mh","delayed_acceptance_mh"):
            for name, split in (("whole",False),("split",True)):
                directory=s/method/name
                directory.mkdir(parents=True)
                p=R["Posterior"](t,config)
                R["sample"]("P",method,p,fit,config,ident,directory,False,5 if split else 12,
                            None,proposal,fixed_budget=16)
                if split:
                    p=R["Posterior"](t,config)
                    R["sample"]("P",method,p,fit,config,ident,directory,True,12,None,proposal,
                                fixed_budget=16)
            stem=f"P-{method}"
            folder=s/method
            whole, split=[folder/name/f"{stem}.npz" for name in ("whole","split")]
            with np.load(whole,allow_pickle=False) as a, np.load(split,allow_pickle=False) as b:
                fields=[k for k in a.files if k != "wall_seconds"]
                for k in fields:
                    np.testing.assert_array_equal(a[k],b[k])
                identity=json.loads(b["identity"].item())
                assert identity["target_sha256"] == fit["tail_mixture"]["target_sha256"]
                np.testing.assert_allclose(R["Proposal"](fit,config).logpdf(b["z"]), b["q_logpdf"],
                                           rtol=0.,atol=1e-12)
                assert b["draws"].shape==(4,12,10)
                checks[method]={"exact_fields":fields,"starts":R["read"](split.with_name(f"{stem}-run.json"))["starts"],
                                "actions":b["actions"].tolist(),"calls":json.loads(b["calls"].item())}
        t, ident=R["load_target"]("G")
        p=R["Posterior"](t,config)
        try:
            R["sample"]("G","direct_mh",p,fit,config,ident,s,False,1,None,proposal)
        except ValueError as error:
            assert "different numerical target" in str(error)
            rejection=str(error)
        else:
            raise AssertionError("P proposal attached to G")
    R["S"]["write"](root/"sampler-smoke.json",{"status":"passed","proposal_sha256":digest,
        "first_leg":5,"transitions_per_chain":12,"wrong_law_rejected":rejection,"methods":checks})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    verify(parser.parse_args().artifacts)
