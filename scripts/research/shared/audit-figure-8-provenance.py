#!/usr/bin/env python3
"""Cross-check the Figure 8 production and author archives for Route A P1.1."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import tarfile

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
UPSTREAM = ROOT / "external/taiji-sgwb-time-domain"
RESULTS = ROOT / "results/taiji-sgwb-time-domain"
FORMAL = RESULTS / "formal-sampling"
ARCHIVES = FORMAL / "archives"
CASES = {
    "fit_079": ("logs/fd-campaign.json", "check/likelihood_verification.json",
                "launch-fd.sh", "fd-campaign.py", "build-fd-equal"),
    "fit_081": ("logs/fit_081-campaign.json", "td-check/fit_081/likelihood_verification.json",
                "launch-td.sh", "fit-081-production.py", "build-td-equal"),
    "fit_083": ("logs/fit_083-campaign.json", "td-check/fit_083/likelihood_verification.json",
                "launch-td.sh", "fit-083-production.py", "build-td-unequal"),
}
INPUT_FIELDS = ("frequency", "parameters_true", "data/obs_csd_star", "tables/response",
                "tables/acc_transfer", "tables/oms_transfer")


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def load_json(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_input(path, expected_hash, record):
    if not path.is_file():
        return {"status": "absent_from_checked_storage"}
    actual = digest(path)
    if actual != expected_hash:
        return {"status": "sha256_differs_from_production", "sha256": actual,
                "size_bytes": path.stat().st_size}
    with h5py.File(path) as source:
        shapes = {}
        for name in INPUT_FIELDS:
            field = source[name]
            sample = field[tuple(0 for _ in field.shape)]
            require(np.isfinite(sample).all(), f"Nonfinite probe: {path}:{name}")
            shapes[name] = list(field.shape)
    require(shapes["data/obs_csd_star"] == record["observations_shape"],
            f"Observation shape mismatch: {path}")
    return {"status": "sha256_and_hdf5_probe_verified", "size_bytes": path.stat().st_size,
            "sha256": actual, "dataset_shapes": shapes}


def audit(bundle_root):
    checksums = {}
    for line in (ARCHIVES / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split()
        require(digest(ARCHIVES / name) == expected, f"Archive SHA-256 mismatch: {name}")
        checksums[name] = expected

    with (FORMAL / "runtime.csv").open(newline="") as file:
        runtime = {row["case"]: row for row in csv.DictReader(file)}
    fresh = load_json(FORMAL / "posterior-figures/provenance.json")
    replay = load_json(RESULTS / "reference-replay/figure-8-provenance.json")
    paper = {row["full_fit"]: row for row in replay["configurations"]}
    records = {row["id"]: row for row in
               load_json(UPSTREAM / "reference/inference_manifest.json")["fits"]}
    figure = next(row for row in load_json(UPSTREAM / "reference/figure_code_map.json")
                  if row["figure"] == "8")
    for name, expected in fresh["outputs"].items():
        require(digest(FORMAL / "posterior-figures" / name) == expected, f"Plot hash: {name}")
    require(digest(RESULTS / "reference-replay" / replay["figure"]["file"])
            == replay["figure"]["sha256"], "Author-replay plot hash mismatch")

    settings = {"nlive": 1000, "dlogz": 0.1, "walks": 64}
    report = {"upstream_commit": fresh["upstream"], "archive_sha256": checksums,
              "paper_figure_8": figure, "fresh_sampler_settings": settings,
              "fresh_sampler_seed": 20261017, "cases": {}}

    with tarfile.open(ARCHIVES / "evidence.tar.gz") as evidence:
        for fit, (campaign, check, preparation, launcher, build) in CASES.items():
            archived = json.load(evidence.extractfile(campaign))
            validation = json.load(evidence.extractfile(check))["checks"][0]
            row, record, author = runtime[fit], records[fit], paper[fit]
            command = (archived["production"] if fit == "fit_079" else archived)["command"]
            result = archived["production_result"] if fit == "fit_079" else archived["result"]
            source = Path(command[command.index("--bundle") + 1])
            relative_bundle = source.relative_to(next(p for p in source.parents if p.name == UPSTREAM.name))
            relative_bundle = relative_bundle.as_posix()
            attrs = record["source_attributes"]
            require(relative_bundle == attrs["pe_source_bundle"], f"{fit}: bundle path mismatch")
            require(archived["case"] == validation["id"] == fit
                    and archived["status"] == row["status"] == "complete"
                    and archived["sampler_seed"] == report["fresh_sampler_seed"]
                    and all(record["sampler"][key] == value for key, value in settings.items()),
                    f"{fit}: campaign or sampler settings mismatch")
            require(archived["input_sha256"] == row["input_bundle_sha256"]
                    and validation["pass"] and validation["observations_shape"] == record["observations_shape"]
                    and validation["absolute_error"] == float(row["truth_loglike_abs_error"]),
                    f"{fit}: historical validation mismatch")
            require(author["full_input"] == record["posterior"], f"{fit}: author path mismatch")
            author_path = UPSTREAM / record["posterior"]
            require(digest(author_path) == author["full_sha256"], f"{fit}: author hash mismatch")
            require(build in evidence.extractfile(preparation).read().decode(), f"{fit}: build command missing")
            require(evidence.getmember(launcher).size > 0, f"{fit}: missing launcher")
            with h5py.File(author_path, "r") as h5:
                require(list(h5["pe/trace"].shape) == author["posterior_shape"],
                        f"{fit}: author posterior shape mismatch")
            prefix = f"production/{fit}/"
            with tarfile.open(ARCHIVES / f"{fit}.tar.gz") as archive:
                members = (f"{fit}_result.json", f"{fit}_dynesty.pickle", f"{fit}_resume.pickle")
                for name in members:
                    require(archive.getmember(prefix + name).size > 0, f"{fit}: empty {name}")
                posterior = archive.extractfile(prefix + "posterior.h5").read()
            plotted = fresh["posterior_inputs"][fit]
            require(plotted["file"] == prefix + "posterior.h5"
                    and hashlib.sha256(posterior).hexdigest() == plotted["sha256"],
                    f"{fit}: plotted posterior does not match archive")
            with h5py.File(io.BytesIO(posterior), "r") as h5:
                trace = h5["pe/trace"][:]
                require(trace.shape == (int(row["posterior_samples"]), record["dimensions"])
                        and len(trace) == plotted["samples"] and np.isfinite(trace).all()
                        and h5.attrs["source_fit"] == fit, f"{fit}: invalid posterior")
                require(all(h5["pe"].attrs[key] == value for key, value in settings.items())
                        and h5["pe"].attrs["seed"] == report["fresh_sampler_seed"],
                        f"{fit}: stored sampler settings mismatch")
                for key in ("frequency", "tables"):
                    link = h5.get(key, getlink=True)
                    require(isinstance(link, h5py.ExternalLink)
                            and link.filename == row["input_bundle_link_target"],
                            f"{fit}: unexpected input link for {key}")
            require(int(row["likelihood_calls"]) == result["likelihood_calls"],
                    f"{fit}: inconsistent likelihood counts")

            report["cases"][fit] = {
                "configuration": row["configuration"],
                "generation": {"driver": "scripts/astro/ch33_sw10_fullxyz_20260531.py",
                               "command": build, "seed": attrs["seed"], "data": attrs["source_data_path"],
                               "response_noise_table": attrs["source_table_path"],
                               "orbit_type": attrs["orbit_type"],
                               "table_segment_independent": attrs["table_segment_independent"]},
                "observation": {key: attrs[key] for key in ("channels", "segments", "fsample", "f_min",
                                                           "f_max", "notch_center_mode", "notch_half_width_hz")},
                "production_input": {"path_under_upstream": relative_bundle,
                                     "recorded_sha256": archived["input_sha256"],
                                     "historical_check": validation,
                                     "storage_check": verify_input(bundle_root / relative_bundle,
                                                                   archived["input_sha256"], record)},
                "evidence_archive_members": [campaign, check, preparation, launcher],
                "fresh_posterior": {"archive": f"{fit}.tar.gz", "members": list(members),
                                    "sha256": plotted["sha256"], "shape": list(trace.shape),
                                    "likelihood_calls": result["likelihood_calls"]},
                "author_posterior": {"path_under_upstream": record["posterior"],
                                     "sha256": author["full_sha256"], "shape": author["posterior_shape"]},
            }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, default=UPSTREAM,
                        help="Root with the production data/ tree")
    args = parser.parse_args()
    print(json.dumps(audit(args.bundle_root), indent=2))


if __name__ == "__main__":
    main()
