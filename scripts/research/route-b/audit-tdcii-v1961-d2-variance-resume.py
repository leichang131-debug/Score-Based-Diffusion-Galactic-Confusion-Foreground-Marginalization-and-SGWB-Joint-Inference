"""Independently regenerate two recorded high-leverage synthetic episode rows."""
import argparse
import gzip
import json
from pathlib import Path
import runpy
from copy import deepcopy

import torch

from tdcii_v194_d2_r2_common import digest, read_json, require

HERE = Path(__file__).resolve().parent
SCRIPTS = Path("scripts/research/route-b")


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--protocol", type=Path, required=True)
    args.add_argument("--raw", type=Path, required=True)
    flags = args.parse_args()
    pilot = runpy.run_path(str(HERE / "run-tdcii-v1961-d2-variance-pilot.py"))
    verify = runpy.run_path(str(HERE / "verify-tdcii-v1961-d2-variance.py"))
    plan, _ = verify["verify_protocol"](flags.protocol)
    r8 = runpy.run_path(str(SCRIPTS / "run-tdcii-v1961-d2-round8.py"))
    cfg = deepcopy(r8["R6"]["bindings"]["inputs"]())
    r8_spec = read_json(plan["original_d2_protocol"])
    prior = read_json(r8["PRIOR"])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    ops = r8["Operations"](r8["R5"]["sources"](), cfg, prior["loss"], r8_spec)
    with gzip.open(flags.raw, "rt") as f:
        raw = json.load(f)
    require(raw["protocol_sha256"] == digest(flags.protocol), "Wrong raw protocol")
    require(raw["runner_sha256"] == digest(HERE / "run-tdcii-v1961-d2-variance-pilot.py"),
            "Raw executor changed")
    pairs = []
    for family, requirements in plan["roster"]["overrides"].items():
        cell, n = next(iter(requirements.items()))
        for index in (0, n - 1):
            archived, = [r for r in raw["families"][family]
                         if r["cell"] == cell and r["replica"] == index]
            values = tuple(map(float, cell.split("|")))
            panel, cal = ops.prepare(r8["R5"]["make_panel"](ops.src, cfg, values, archived["episode_seed"]))
            require(panel.fingerprint == archived["paired_input_sha256"], "Archived pair changed")
            require(pilot["label_probes"](panel) == archived["label_probes"], "Label evidence changed")
            arms = {}
            for arm in plan["arms"]:
                result = r8["train"](ops, panel, arm, cal, {})
                require(result == archived["arms"][arm], f"Raw training replay differs: {family}/{index}/{arm}")
                arms[arm] = result["terminal_sha256"]
            pairs.append(dict(family=family, cell=cell, episode_id=archived["episode_id"],
                              paired_input_sha256=panel.fingerprint, terminals=arms, passed=True))
    print(json.dumps(dict(protocol_sha256=digest(flags.protocol), raw_sha256=digest(flags.raw),
                          exact_arm_replays=sum(len(v["terminals"]) for v in pairs), replays=pairs,
                          additional_independent_units=0, confirmation_opened=False), indent=2))


if __name__ == "__main__":
    main()
