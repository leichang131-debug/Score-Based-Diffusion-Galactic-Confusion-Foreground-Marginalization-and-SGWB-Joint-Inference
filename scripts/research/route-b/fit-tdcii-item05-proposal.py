"""Fit one development proposal per registered Item 04 observation."""
import argparse
import json
from pathlib import Path
import sys

from tdcii_item05_target import Target
from tdcii_item05_proposal import fit

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("law",choices=("G","P"))
p.add_argument("--out",type=Path,required=True)
p.add_argument("--rows",type=int,default=4096)
a=p.parse_args()
cfg04=json.loads(Path("configs/research/route-b/tdcii-v191-step04.json").read_text())
cfg=dict(prior_bounds=cfg04["prior_bounds"],
         observation_path="results/research/route-b/v191-step04-confirmation/probe-physical.npz",
         observation_center=0,seed=2612692931)
target=Target(cfg,a.law)
methods=2612695010+int(a.law=="P")
proposal=fit(target.value_grad,target.bounds,target.truth,methods,value_only=target.values,importance_rows=a.rows)
proposal.update(law=a.law,observation_sha256=target.observation_sha256,full_likelihood_calls=target.calls,training_seed=cfg["seed"])
with a.out.open("x") as file:
    json.dump(proposal,file,indent=2,allow_nan=False)
    file.write("\n")
print(a.law,proposal["elapsed_seconds"],proposal["development_validation"],proposal["start_evidence"],flush=True)
