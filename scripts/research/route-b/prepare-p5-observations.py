#!/usr/bin/env python3
"""Build split-isolated P5 observations with the verified four-day generator."""

import argparse
import importlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/research/route-a")]
from sgwb_diffusion.data.route_b_dataset import SPLITS, load_member, read_manifest, sha256
from sgwb_diffusion.data.route_b_features import pack_xyz
from sgwb_diffusion.data.route_b_whitening import fit_whitening
from sgwb_diffusion.physics.parameters import ParameterContract


def write(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-quadratures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--locked-count", type=int)
    args = parser.parse_args()
    config_path = ROOT / "configs/research/route-b/p5-preflight.json"
    config = json.loads(config_path.read_text())
    contract_path = ROOT / config["handoff"]
    if sha256(contract_path) != config["handoff_sha256"]:
        raise ValueError("P3.8 handoff changed")
    contract = json.loads(contract_path.read_text())
    parameter_spec = contract["inputs"]["parameters"]
    param_path = ROOT / parameter_spec["path"]
    if sha256(param_path) != parameter_spec["sha256"]:
        raise ValueError("Parameter contract changed")
    params = ParameterContract.load(param_path)
    if args.smoke:
        if args.locked_count is not None:
            parser.error("--locked-count applies only to the registered pilot")
        counts = config["interface_smoke"]["counts"]
        first = config["interface_smoke"]["first_index"]
    else:
        if args.locked_count is None or args.locked_count < 1:
            parser.error("Register a positive --locked-count for the physical pilot")
        counts = {**config["planned_physical_counts"], "locked_test": args.locked_count}
        if any(count >= config["interface_smoke"]["first_index"] for count in counts.values()):
            parser.error("Pilot and smoke observation IDs must remain disjoint")
        first = 0

    generator = importlib.import_module("run-p3-6-injections")
    handoff, source, _, cal, quadrature_hash = generator.prepare(args.source_quadratures)
    names = ("response", "acc_transfer", "oms_transfer")
    roots = generator.spectral_roots({name: handoff[name] for name in names})
    namespaces = contract["evaluation"]["fresh_realization_seed_namespaces"]
    lower, upper = np.asarray(params.prior_bounds).T
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    for name in ("observations", "labels", "evaluation_only"):
        (out / name).mkdir()
    manifest_file = out / "manifest.json"
    manifest = {
        "schema_version": 1, "status": "planned", "scope": "interface_smoke" if args.smoke else "four_day_pilot",
        "generator": "P3.6 coherent foreground and Gaussian frequency-domain non-Galactic components",
        "source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "generator_sha256": sha256(Path(generator.__file__)), "source_quadratures_sha256": quadrature_hash,
        "input_contracts": contract["inputs"], "config_sha256": sha256(config_path),
        "parameter_names": params.names, "prior_bounds_code": params.prior_bounds,
        "draw": "independent uniform draws in ten code-coordinate priors",
        "seed_namespaces": namespaces, "frequency_hz": handoff["frequency_hz"].tolist(),
        "days_one_based": handoff["days_one_based"].tolist(),
        "original_retained_bin_indices": handoff["original_retained_bin_indices"].tolist(),
        "likelihood_factor": float(handoff["likelihood_factor"]),
        "observations": [],
    }
    for split in SPLITS:
        for index in range(first, first + counts[split]):
            identity = f"{split}-{index:06d}"
            row = {"id": identity, "split": split, "index": index, "archive": f"observations/{identity}.npz",
                   "streams": {label: [namespaces[split], 1, index, stream] for stream, label
                               in enumerate(("theta", *generator.COMPONENTS))}}
            manifest["observations"].append(row)
    write(manifest_file, manifest)
    read_manifest(manifest_file)
    evaluator_index = {}
    for row in manifest["observations"]:
        split, index = row["split"], row["index"]
        seed = namespaces[split]
        theta = generator.rng_for(seed, 1, index, 0).uniform(lower, upper)
        pair = generator.draw_observation(theta, seed, 1, index, handoff, source, roots, cal)
        np.savez_compressed(out / row["archive"], **{name: pack_xyz(pair[name]) for name in ("P", "G_matched")})
        row["sha256"] = sha256(out / row["archive"])
        labels = "evaluation_only" if split == "locked_test" else "labels"
        label = f"{labels}/{row['id']}.json"
        write(out / label, {"theta_code": theta.tolist()})
        if split == "locked_test":
            evaluator_index[row["id"]] = {"path": label, "sha256": sha256(out / label)}
        else:
            row.update(label=label, label_sha256=sha256(out / label))
    manifest["status"] = "generated"
    write(manifest_file, manifest)
    write(out / "evaluation_only/index.json", evaluator_index)
    train = [row for row in read_manifest(manifest_file)["observations"] if row["split"] == "train"]
    training_hashes = {row["id"]: row["sha256"] for row in train}
    whitening = {}
    for mode in ("shared", "frequency", "day_frequency"):
        transform = fit_whitening((load_member(manifest_file, row) for row in train),
                                  mode, config["whitening_shrinkage"])
        path = out / f"whitening-{mode}.npz"
        transform.save(path)
        whitening[mode] = {"name": path.name, "sha256": sha256(path), "log_abs_det": transform.log_abs_det}
    write(out / "verification.json", {
        "status": "pass_p5_observations_and_training_only_whitening", "scope": manifest["scope"],
        "counts": counts, "manifest_sha256": sha256(manifest_file), "training_member_hashes": training_hashes,
        "whitening": whitening,
    })


if __name__ == "__main__":
    main()
