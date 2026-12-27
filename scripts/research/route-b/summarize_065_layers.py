"""Produce a compact per-layer physical ledger from independent replay."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def flatten(summary):
    audit = summary["statistical_moment_result"]
    registered = audit["status_by_stratum"]
    full_key = "f395-0"
    for layer, entry in registered.items():
        moment = entry["windows"].get(full_key)
        collected = summary.get("pointwise_layers", {})
        center_ids = sorted(x for x in collected if collected[x] == layer)
        leverage = summary["pointwise_model_diagnostics"]
        physical, deficits = [], [[],[]]
        for cid in center_ids:
            arm_results = leverage[cid][full_key]
            physical.append(arm_results[audit["candidates"][0]]["physical_H"])
            for n, seed in enumerate(audit["candidates"]):
                deficits[n].append(arm_results[seed]["H_relative_deficit"])
        fd = summary["fixed_y_diagnostics"].get(entry.get("first_center_id"))
        row = {
            "layer": layer,
            "centers": entry["observed_centers"],
            "physical_H_min": min(physical,default=None),
            "physical_H_max": max(physical,default=None),
            "FD_max_nat_per_u": None if fd is None else fd["maximum_observed_difference_nat_per_u"],
            "FD_case_count": 0 if fd is None else fd["audited_rows"],
            "FD_failed_count": None if fd is None else len(fd["failed_or_missing_cases"]),
            "passes_original_four": None if moment is None else moment["original_pass"],
            "passes_expanded_eight": None if moment is None else moment["expanded_pass"],
        }
        for i, values in enumerate(deficits):
            prefix = f"seed{i+1}_"
            row[prefix+"H_relative_deficit_min"] = min(values,default=None)
            row[prefix+"H_relative_deficit_max"] = max(values,default=None)
            row[prefix+"H_relative_deficit_mean"] = float(np.mean(values)) if values else None
            for metric in ("diagonal", "mixed", "projection", "tensor"):
                j = ("diagonal", "mixed", "projection", "tensor").index(metric)
                row[prefix+metric+"_mean"] = None if moment is None else moment["means_by_seed"][i][j]
                row[prefix+metric+"_upper"] = None if moment is None else moment["expanded"]["upper"][i][j]
                if j < 2:
                    row[prefix+metric+"_original_upper"] = None if moment is None else moment["original"]["upper"][i][j]
        yield row


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--audit",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    rows=list(flatten(json.loads(args.audit.read_bytes())))
    with args.output.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
