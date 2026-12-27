#!/usr/bin/env python3
"""Replay D4740 with the exact 06.0.4 Hann archive on a different BLAS."""

import argparse
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from sgwb_diffusion.likelihoods.tdcii_fixed_prewhitening import (
    FixedWindowPrewhitening,
    _Block,
    _fingerprint,
)
from sgwb_diffusion.likelihoods.tdcii_frequency_gaussian import FrequencyGaussianLayout


PARENT = import_module("benchmark-tdcii-v193-step0608-physical")
WINDOW_PLAN = PARENT.CONFIG / "v193-step0604/protocol.json"
SOURCE = Path(__file__).resolve()


def archived_layout(plan, window_plan):
    """Reconstruct the archived byte identity and original packing."""
    geometry = plan["layout"]
    nfft, days = geometry["fft_samples"], geometry["days"]
    first, last = geometry["full_fft_bin_inclusive"]
    bins = np.arange(first, last + 1, dtype=np.int64)
    archive = plan["window_archive"]
    digest = PARENT.digest(archive)
    window_limit = window_plan["acceptance"]["relative_roundtrip_max"]
    PARENT.require(digest == plan["pinned_sha256"][archive], "Frozen Hann archive changed")
    with np.load(archive, allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays["bins"], bins)
        PARENT.require(int(arrays["fft_samples"]) == nfft, "Hann archive FFT grid differs")
        factors = []
        errors = {}
        for name in ("cosine", "sine"):
            lower = arrays[f"{name}_lower"]
            gram = arrays[f"{name}_gram"]
            PARENT.require(all(value.shape == (len(bins), len(bins))
                               and value.dtype == np.dtype("<f8") and np.isfinite(value).all()
                               for value in (lower, gram))
                           and np.all(lower.diagonal() > 0) and not np.any(np.triu(lower, 1)),
                           f"Invalid archived {name} Hann lower factor")
            errors[name] = float(np.linalg.norm(lower @ lower.T - gram) / np.linalg.norm(gram))
            PARENT.require(errors[name] <= window_limit, f"Archived {name} factor fails Hann Gram check")
            factors.append(lower)
        expected_fingerprint = arrays["fingerprint"].item()

    packing = np.arange(days * len(bins) * 6).reshape(days, len(bins), 2, 3)
    blocks = [_Block(packing[day, :, part, channel], lower, day, part, channel)
              for day in range(days) for part, lower in enumerate(factors) for channel in range(3)]
    valid = np.ones(nfft, dtype=np.bool_)
    design = _fingerprint(np.full(days, nfft, dtype=np.int64), *([valid] * days))
    transform = FixedWindowPrewhitening(tuple(bins.copy() for _ in range(days)), blocks, "window_only", design)
    density_key = PARENT.OBS_FULL.with_suffix(".json")
    PARENT.require(PARENT.digest(density_key) == plan["pinned_sha256"][density_key.as_posix()],
                   "Frozen density-conservation receipt changed")
    reference = PARENT.read(density_key)["modes"]["window_only"]["full"]
    PARENT.require(transform.fingerprint == expected_fingerprint == reference["transform_sha256"],
                   "Reconstructed frozen Hann fingerprint differs from 06.0.4")
    jacobian_drift = abs(transform.logabsdet - reference["transform_logabsdet"])
    PARENT.require(jacobian_drift <= 1e-10, "Reconstructed fixed-window Jacobian differs from 06.0.4")

    permutation = packing.transpose(1, 0, 2, 3).ravel()
    inverse = np.argsort(permutation)
    permutation.setflags(write=False)
    inverse.setflags(write=False)
    layout = FrequencyGaussianLayout(transform, permutation, inverse, 6 * days)
    probe = np.sin(np.arange(transform.dimension, dtype=np.float64))
    error = float(np.linalg.norm(layout.from_frequency(layout.to_frequency(probe)) - probe)
                  / np.linalg.norm(probe))
    PARENT.require(error <= window_limit, "Archived fixed-window action fails round-trip")
    receipt = {"archive": archive, "archive_sha256": digest, "transform_fingerprint": transform.fingerprint,
               "window_logabsdet": transform.logabsdet, "archived_jacobian_abs_error_nat": jacobian_drift,
               "replayed_gram_relative_error": errors, "packed_roundtrip_relative_error": error,
               "window_replay_gate": window_limit, "archived_jacobian_gate_nat": 1e-10,
               "portable_runner_source_sha256": PARENT.digest(SOURCE)}
    return layout, (nfft, days, bins), receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PARENT.PROTOCOL)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--verify-window-only", action="store_true")
    args = parser.parse_args()

    config = PARENT.protocol(args.protocol)
    full = PARENT.read(PARENT.FULL_PLAN)
    PARENT.verify_layout_plan(full)
    window = PARENT.read(WINDOW_PLAN)
    layout, registered, custody = archived_layout(full, window)
    args.out.mkdir(parents=True, exist_ok=False)
    nfft, days, bins = registered
    try:
        rebuilt = FrequencyGaussianLayout.from_window(nfft, days, bins)
    except (ValueError, np.linalg.LinAlgError) as exc:
        custody["unfrozen_rebuild_exception"] = str(exc)
    else:
        custody["unfrozen_rebuild_jacobian_abs_error_nat"] = abs(rebuilt.window.logabsdet - layout.window.logabsdet)
        custody["unfrozen_rebuild_transform_fingerprint"] = rebuilt.window.fingerprint
    PARENT.write(args.out / "frozen-window.json", custody)
    if args.verify_window_only:
        return

    def load_registered(fft_samples, day_count, frequency_bins):
        PARENT.require((fft_samples, day_count) == (nfft, days) and np.array_equal(frequency_bins, bins),
                       "Request is outside the frozen 4,740D Hann window")
        return layout

    options = SimpleNamespace(protocol=args.protocol, out=args.out, target="D4740", law=None,
                              full_reference="rebuild", covariance_cache=None, smoke=args.smoke)
    with patch.object(FrequencyGaussianLayout, "from_window", new=staticmethod(load_registered)):
        result = PARENT.run(options, config)
    result["frozen_window_custody_sha256"] = PARENT.digest(args.out / "frozen-window.json")
    result["frozen_window_runner_source_sha256"] = custody["portable_runner_source_sha256"]
    PARENT.write(args.out / "physical-calls.json", result)
    if result["result_status"] == "resource_or_precondition_blocked":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
