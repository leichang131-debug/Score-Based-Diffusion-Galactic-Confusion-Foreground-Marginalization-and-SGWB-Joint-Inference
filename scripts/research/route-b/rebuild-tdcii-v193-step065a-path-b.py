#!/usr/bin/env python3
"""Reconstruct only the registered missing 06.3 quadrature batches.

Use the independent sequential-retardation equal-arm renderer, a QR solve on
the original half-period envelope basis, and a finite-window bin-unit Fourier
sum independent of the canonical grid-factorized Hann implementation.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import runpy
import subprocess
import sys
from time import perf_counter

import numpy as np

from Triangle.Constants import C
from sgwb_diffusion.physics.tdcii_cw_response import EqualArmCW
from sgwb_diffusion.physics.tdcii_detector import xyz2_p_strings
from sgwb_diffusion.likelihoods.tdcii_null_basis import XYZ_BASIS


SCRIPTS = Path("scripts/research/route-b")
OUTCOMES = Path("results/research/route-b")
PROTOCOL = Path("configs/research/route-b/v193-step065a/rebuilt-equivalence.json")
PARENT_CONTEXT = SCRIPTS / "build-tdcii-v193-step0604-physical.py"
BANK = OUTCOMES / "v193-step063/source-bank.json"
INVENTORY = OUTCOMES / "v193-step065a-numerical-repair/source-recovery/recovery-inventory.json"
RENDERER = Path("src/sgwb_diffusion/physics/tdcii_cw_response.py")
FIT_PROBE_ROWS_PER_BATCH = 4
METHOD = "EqualArmCW sequential retardation + full-rank complex QR + bin-unit centered sinc Hann projection"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def harmonic_operator(sample_count, harmonics):
    normalized = np.arange(sample_count) / sample_count
    design = np.exp(1j * np.pi * normalized[:, None] * harmonics)
    q, r = np.linalg.qr(design, mode="reduced")
    return np.linalg.solve(r, q.conj().T).T


def finite_sum(bin_offset, count):
    """S_N(r)=sum_n exp(2π i r n/N); r has units of Fourier bins."""
    radius = 1 - 1 / count
    return count * (np.sinc(bin_offset) / np.sinc(bin_offset / count)) * np.exp(
        1j * np.pi * radius * bin_offset
    )


def hann_sum(bin_offset, count):
    window_step = count / (count - 1)
    return (
        0.50 * finite_sum(bin_offset, count)
        - 0.25 * finite_sum(bin_offset + window_step, count)
        - 0.25 * finite_sum(bin_offset - window_step, count)
    )


def project_fitted_quadratures(fit, source_bin, bins, harmonics, count):
    """Project the positive and negative branches of the real windowed response."""
    window_on_grid = hann_sum(-bins, count)
    offset = source_bin[:, None] + harmonics[None, :] / 2
    pos = np.zeros((len(offset), len(bins), fit.shape[0]), dtype=np.complex128)
    neg = np.zeros_like(pos)
    for col, frequencies in enumerate(offset.T):
        positive = hann_sum(frequencies[:, None] - bins[None, :], count)
        negative = hann_sum(-frequencies[:, None] - bins[None, :], count)
        unsubtracted_mean = finite_sum(frequencies, count) / count
        positive -= unsubtracted_mean[:, None] * window_on_grid
        negative -= unsubtracted_mean.conj()[:, None] * window_on_grid
        values = fit[:, :, col].T
        pos += positive[..., None] * values[:, None, :]
        neg += negative[..., None] * values.conj()[:, None, :]
    return pos + neg, 1j * (pos - neg)


def fft_quadratures(fit, source_bin, bins, harmonics, count):
    """Literal full-window control independent of either Fourier-kernel routine."""
    time = np.arange(count) / count
    envelope = fit @ np.exp(1j * np.pi * harmonics[:, None] * time)
    phase = np.exp(2j * np.pi * source_bin[:, None] * time)
    wave = (envelope * phase[None, :, :]).transpose(1, 2, 0)
    # The fit is for half of the analytic waveform. Taking both branches
    # recovers the same amplitude as 2*Re, with sine in the +pi/2 convention.
    c = 2 * wave.real
    s = -2 * wave.imag
    mask = np.hanning(count)[None, :, None]
    c = np.fft.rfft((c - c.mean(axis=1, keepdims=True)) * mask, axis=1)
    s = np.fft.rfft((s - s.mean(axis=1, keepdims=True)) * mask, axis=1)
    return c[:, bins], s[:, bins]


def joint_error(left, right):
    diffs = sum(np.sum(np.abs(x - y) ** 2, axis=(1, 2)) for x, y in zip(left, right))
    lengths = sum(np.sum(np.abs(y) ** 2, axis=(1, 2)) for y in right)
    require(np.all((lengths != 0) | (diffs == 0)), "literal FFT zero-row disagreement")
    return np.sqrt(np.divide(diffs, lengths, out=np.zeros_like(diffs), where=lengths != 0))


def pack(wave):
    remapped = wave @ XYZ_BASIS.T
    return np.concatenate((remapped.real, -remapped.imag), axis=-1).reshape(len(wave), -1)


def require_protocol():
    document = read(PROTOCOL)
    for path, sha in document["pinned_files"].items():
        require(digest(Path(path)) == sha, f"changed preregistration input {path}")
    commit_path = PROTOCOL.as_posix()
    freeze = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", commit_path], text=True
    ).strip()
    require(
        subprocess.check_output(["git", "show", f"{freeze}:{commit_path}"])
        == PROTOCOL.read_bytes(),
        "protocol must be committed before numerical measurement",
    )
    require(document["new_observation_draws"] == 0, "reconstruction cannot draw observations")
    require(not document["held_out_physical_confirmation_opened"], "confirmation is sealed")
    return document, freeze


def write_json(path, out):
    with path.open("x") as stream:
        json.dump(out, stream, indent=2, allow_nan=False)
        stream.write("\n")


def produce(args):
    now = perf_counter()
    protocol, freeze = require_protocol()
    archive = read(BANK)
    missing = set(read(INVENTORY)["missing_files"])
    wanted = [x for x in archive["coefficient_files"] if x["file"] in missing]
    require(len(wanted) == protocol["freeze_inputs"]["reconstructed_batches"] == 114,
            "complete registered batch denominator required")
    for item in wanted:
        require(item["file"].startswith("coefficients/") and
                Path(item["file"]).parent == Path("coefficients"),
                "unexpected coefficient layout")

    env_keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
    receipt = {
        "schema": "tdcii-v193-step065a-rebuilt-coefficients-path-b-v1",
        "producer": METHOD,
        "code_sha256": digest(Path(__file__)),
        "renderer_sha256": digest(RENDERER),
        "context_code_sha256": digest(PARENT_CONTEXT),
        "protocol_sha256": digest(PROTOCOL),
        "protocol_freeze_commit": freeze,
        "source_bank_archive_manifest_sha256": digest(BANK),
        "source_ids_sha256": archive["source_ids_sha256"],
        "phase_epoch_tcb_s": archive["phase_epoch_tcb_s"],
        "requested_batches": [x["file"] for x in wanted],
        "environment": {"python": sys.version, "numpy": np.__version__, "platform": platform.platform(),
                        "threads": {key: os.environ.get(key) for key in env_keys}},
        "no_cross_path_coefficients_read_by_producer": True,
        "new_observation_draws": 0,
        "legacy_sampling": protocol["legacy_sampling"],
        "sealed_streams": protocol["sealed_streams"],
    }
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "coefficients").mkdir()
    write_json(args.out / "producer-registration.json", receipt)

    context, old, kernel, size, bins, _, ids, _, _ = runpy.run_path(str(PARENT_CONTEXT))[
        "layout_setup"
    ]()
    _, _, layout, _, driver, orbit, _, rows, _, engine, _, _, _ = context
    require(size == protocol["freeze_inputs"]["dimension"], "coordinate dimension mismatch")
    require(len(ids) == protocol["freeze_inputs"]["original_source_total"], "source count mismatch")
    require(hashlib.sha256(np.ascontiguousarray(ids, dtype="<i8")).hexdigest()
            == archive["source_ids_sha256"], "source ordering mismatch")
    np.testing.assert_array_equal(bins, np.asarray(archive["frequency_bins"]))
    require(np.all(rows[:, 5] == 0), "nonzero source phase")
    count = layout["raw_samples_per_segment"]
    nfft = layout["fft_samples"]
    duration = nfft * layout["cadence_s"]
    crop = (count - nfft) // 2
    sample_count = engine["envelope_samples"]
    harmonics = np.arange(-engine["half_period_harmonics"], engine["half_period_harmonics"] + 1)
    nodes = np.arange(sample_count) / sample_count
    starts = driver.time_tcb_s[np.arange(2) * count + crop]
    paths = xyz2_p_strings()
    evaluators = [EqualArmCW(orbit, paths, start + duration * nodes, C) for start in starts]
    fit_matrix = harmonic_operator(sample_count, harmonics)
    carrier_centres = np.rint(rows[:, 1] * duration).astype(int)
    band_labels = np.searchsorted(kernel["band_edges_hz"], rows[:, 1], side="right") - 1
    bands = np.searchsorted(kernel["populated_band_indices"], band_labels)
    np.testing.assert_array_equal(kernel["populated_band_indices"][bands], band_labels)
    columns = np.arange(size).reshape(2, len(bins), 6)
    wanted_paths = {record["file"]: record for record in wanted}
    archived_paths = archive["coefficient_files"]
    evidence = []
    all_seen = np.zeros(len(rows), dtype=np.uint8)
    batch_idx = 0
    for carrier, selected, group in old["STAGE01"]["batches"](
        rows, carrier_centres, band_labels, engine["batch_size"], False,
    ):
        keep = np.flatnonzero(np.abs(bins - carrier) <= engine["radius_bins"])
        if not len(keep):
            continue
        filename = f"coefficients/batch-{batch_idx:04d}.npz"
        this_band = int(bands[selected[0]])
        original = archived_paths[batch_idx]
        require(original["file"] == filename and original["count"] == len(group) and
                original["band_index"] == this_band and np.all(bands[selected] == this_band),
                f"historical traversal mismatch for {filename}")
        all_seen[selected] += 1
        batch_idx += 1
        if filename not in wanted_paths:
            continue

        source_bin = group[:, 1] * duration
        picked = np.unique(np.linspace(0, len(group) - 1, FIT_PROBE_ROWS_PER_BATCH, dtype=int))
        co_all, si_all, fft_error = [], [], []
        for day, (start, evaluator) in enumerate(zip(starts, evaluators, strict=True)):
            evaluated = evaluator.envelope(group).transpose(2, 0, 1)
            evaluated *= (0.5 * np.exp(2j * np.pi * group[:, 1] * start))[None, :, None]
            coefficients = evaluated @ fit_matrix
            result = project_fitted_quadratures(coefficients, source_bin, bins[keep], harmonics, nfft)
            control = fft_quadratures(coefficients[:, picked], source_bin[picked], bins[keep],
                                      harmonics, nfft)
            compared = joint_error(tuple(x[picked] for x in result), control)
            require(np.isfinite(compared).all(), "nonfinite literal FFT reference error")
            fft_error.append(float(compared.max()))
            co_all.append(result[0])
            si_all.append(result[1])

        co = pack(np.stack(co_all, axis=1))
        si = pack(np.stack(si_all, axis=1))
        require(np.isfinite(co).all() and np.isfinite(si).all(), "nonfinite output")
        path = args.out / filename
        np.savez(path, columns=columns[:, keep].ravel(), source_rows=selected,
                 source_ids=ids[selected], cosine=co, sine=si)
        evidence.append({
            "file": filename, "count": len(selected), "band_index": this_band,
            "sha256": digest(path),
            "literal_fft_probe_source_ids": ids[selected[picked]].tolist(),
            "literal_fft_probe_max_joint_relative_by_day": fft_error,
        })
        if len(evidence) % 10 == 0:
            print(f"{len(evidence)}/{len(wanted)} coefficient batches", flush=True)
    require(batch_idx == len(archived_paths) == 720 and np.all(all_seen == 1), "historical coverage")
    require(len(evidence) == len(wanted), "missing requested batch files")
    receipt.update({
        "coefficient_files": evidence,
        "normalization": "half of analytic waveform at each fit node, unscaled FFT",
        "quadrature_conventions": "C-order [day, bin, Re(U@XYZ), -Im(U@XYZ)]",
        "least_squares_basis_condition_2": float(np.linalg.cond(
            np.exp(1j * np.pi * nodes[:, None] * harmonics)
        )),
        "sample_count": sample_count,
        "fft_samples": nfft,
        "harmonics": harmonics.tolist(),
        "total_source_ids": len(ids),
        "batch_count": len(evidence),
        "missing_source_rows_reconstructed": sum(x["count"] for x in evidence),
        "largest_additive_vs_nested_light_time_s": max(x.additive_nested_gap_s for x in evaluators),
        "literal_fft_probe_max_joint_relative": max(v for x in evidence for v in
                                                     x["literal_fft_probe_max_joint_relative_by_day"]),
        "elapsed_seconds": perf_counter() - now,
        "producer_registration_sha256": digest(args.out / "producer-registration.json"),
    })
    write_json(args.out / "coefficient-rebuild.json", receipt)
    print(f"Complete path B: {len(evidence)} batches", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    produce(parser.parse_args())


if __name__ == "__main__":
    main()
