#!/usr/bin/env python3
"""Independently reduce localized whitening receipts and recheck custody."""

import argparse
from hashlib import file_digest
import json
from math import isfinite
from pathlib import Path


CENTERS = ("a-010", "a-012", "a-013", "a-040")
METHODS = ("factor_only", "combined")
FAMILIES = ("full", "direction", "diagonal", "mixed")
ALLOCATION = 2e-11


def require(test, reason):
    if not test:
        raise ValueError(reason)


def load(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def validate(receipt, path, freeze, reg_hash, known, hypotheses, variant):
    name = receipt.get("center")
    prefix = str(path)
    schema = {"direct":"tdcii-v193-step065a-local-construction-whitening-v1",
              "moments":"tdcii-v193-step065a-moment-whitening-v1"}[variant]
    require(receipt.get("schema") == schema
            and receipt["protocol_sha256"] == freeze["protocol_sha256"]
            and receipt["runner_sha256"] == freeze["runner_sha256"]
            and receipt["registration_sha256"] == reg_hash
            and receipt["native"]["c_source_sha256"] == freeze["native_sha256"],
            prefix + " receipt inputs changed")
    if variant == "moments":
        require(receipt["direct_source_sha256"] == freeze["direct_source_sha256"],
                prefix + " direct runner dependency changed")
    require(receipt["pair"] == "spatial-replacement" and receipt["pair"] == freeze["pair"]
            and not receipt["full_absolute_forward_budget_certified"]
            and not receipt["eligible_to_start_52"] and not receipt["formal_52_started"]
            and not receipt["original_sha256_gate_passed"] and not receipt["new_observation_draws"]
            and not receipt["held_out_physical_confirmation_opened"]
            and receipt["legacy_sampling"] == {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True}
            and receipt["sealed_streams"] == ["development_b", "confirmation_a", "confirmation_b"],
            prefix + " scientific scope changed")
    require(receipt["sources_each"] == 218547 and receipt["coefficient_batches_each"] == 720
            and receipt["phase_rays_each_source"] == 4 and receipt["endpoint_hypotheses"] == 6
            and tuple(receipt["endpoint_families"]) == FAMILIES and receipt["original_whitening_allocation"] == ALLOCATION
            and receipt["original_total_relative_gate"] == 1e-10 and receipt["known_answer"] == known,
            prefix + " denominator, margin or synthetic answers changed")
    require(len(receipt["represented_weights"]) == 7
            and all(w >= 0 and isfinite(w) for w in receipt["represented_weights"])
            and 0 < receipt["wall_seconds"] < float("inf"),
            prefix + " weights or timing invalid")
    out = []
    for bank_label in "AB":
        bank = receipt["banks"][bank_label]
        require(bank["bank_manifest_sha256"] == freeze["bank_manifest_sha256"][bank_label]
                and bank["gram_receipt_sha256"] == freeze["gram_receipt_sha256"][bank_label]
                and 0 <= bank["represented_inverse_residual_frobenius"] < 1,
                prefix + " bank inputs or inverse enclosure invalid")
        for method in METHODS:
            matrix = bank["matrix_enclosures"][method]
            require(0 <= matrix["certified_congruence_frobenius"] < 1
                    and all(x >= 0 and isfinite(x) for x in matrix.values()),
                    prefix + " matrix enclosure invalid")
            group = bank["local_endpoint_enclosures"][method]
            if variant == "direct":
                require(0 <= group["maximum_per_source_whitening_coordinate_absolute_upper"] < float("inf"),
                        prefix + " source enclosure invalid")
            else:
                spectral = bank["source_second_moment_enclosure"]
                require(all(0 <= bound < float("inf") for bound in spectral.values()),
                        prefix + " Gram enclosure invalid")
            endpoints = group["endpoints"]
            require(set(endpoints) == hypotheses, prefix + " method/seed roster changed")
            for hypothesis, values in endpoints.items():
                require(set(values) == set(FAMILIES), prefix + " endpoint roster changed")
                for family, data in values.items():
                    bound = data["conditional_whitening_upper_over_q_lower"]
                    require(0 < data["positive_q_lower"] < float("inf") and 0 <= bound < float("inf")
                            and data["whitening_allocation_passed"] == (bound <= ALLOCATION),
                            prefix + " invalid whitened upper bound")
                    out.append((name, bank_label, method, hypothesis, family, bound))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("direct", "moments"), default="direct")
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--known-answer", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("receipts", type=Path, nargs=4)
    args = parser.parse_args()
    freeze = load(args.registration)
    known = load(args.known_answer)
    require(digest(args.runner) == freeze["runner_sha256"] == known["runner_sha256"]
            and digest(args.known_answer) == freeze["known_answer_sha256"]
            and known["native"]["c_source_sha256"] == freeze["native_sha256"]
            and (known["known_answer"]["passed"] if args.variant == "direct" else
                 all(known["known_answer"][kind]["passed"] for kind in ("direct_checks", "second_moment_checks"))),
            "Runner or known-answer enrollment changed")
    protocol = load(Path("configs/research/route-b/v193-step065a/protocol.json"))
    hypotheses = {f"{arm}-{seed}" for arm in protocol["method_arms"] for seed in protocol["seeds"]}
    input_receipts = {load(path)["center"]: path for path in args.receipts}
    require(set(input_receipts) == set(CENTERS), "Incorrect or duplicate registered center")
    rows = []
    elapsed = {}
    for center, path in sorted(input_receipts.items()):
        receipt = load(path)
        elapsed[center] = receipt["wall_seconds"]
        rows.extend(validate(receipt, path, freeze, digest(args.registration), known["known_answer"], hypotheses, args.variant))
    expected = len(CENTERS)*2*len(METHODS)*len(hypotheses)*len(FAMILIES)
    require(len(rows) == expected == 384, "Wrong number of endpoint checks")
    fields = ("center", "bank", "target", "hypothesis", "family", "upper_over_q_lower")

    def summarize(slab):
        return {"checks":len(slab),"passing":sum(row[-1] <= ALLOCATION for row in slab),
                "worst":dict(zip(fields,max(slab,key=lambda row:row[-1]),strict=True))}

    report_schema = {"direct":"tdcii-v193-step065a-spatial-local-whitening-independent-summary-v1",
                     "moments":"tdcii-v193-step065a-spatial-moment-whitening-independent-summary-v1"}
    report = {"schema":report_schema[args.variant],
              "verification":"Independent receipt accounting of frozen denominators and all original per-endpoint margins. Multiprecision known answers cover the implementation. This reducer has not rerun the physical source calculations.",
              "registration_sha256":digest(args.registration),
              "runner_sha256":digest(args.runner),
              "input_receipt_sha256":{key:digest(value) for key,value in sorted(input_receipts.items())},
              "wall_seconds_by_center":elapsed,
              "original_whitening_allocation":ALLOCATION,
              "by_target":{method:summarize([row for row in rows if row[2] == method]) for method in METHODS},
              "by_center":{center:{method:summarize([row for row in rows if row[0] == center and row[2] == method])
                                   for method in METHODS} for center in CENTERS},
              "by_family":{family:{method:summarize([row for row in rows if row[4] == family and row[2] == method])
                                   for method in METHODS} for family in FAMILIES},
              "all_endpoints":summarize(rows),
              "full_absolute_forward_budget_certified":False,
              "original_sha256_gate_passed":False,
              "eligible_to_start_52":False,
              "formal_52_started":False}
    with args.out.open("x") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
