"""Construct shared TDC II time windows and retained rFFT indices."""

import numpy as np


def tdcii_window(contract, name, nominal_arm_m, speed_of_light_m_s):
    """Build absolute sample indices and the corresponding frequency selection."""
    td = contract["td"]
    window = contract["presets"][name]
    step = td["cadence_s"]
    start = window.get("start_tcb_s", td["regular_start_tcb_s"])
    count = window.get("raw_samples_per_segment", td["seconds_per_day"] // step)
    crop = td["crop_samples_each_end"]
    segments = window["segments"]
    nfft = count - 2 * crop
    if start < 0 or start % step or crop < 0 or nfft < 4 or segments < 1:
        raise ValueError("Expected a TCB-aligned preset with positive retained length")
    if td["segment_overlap_samples"] != 0:
        raise ValueError("This TDC II contract requires contiguous nonoverlapping raw segments")
    raw_starts = start // step + np.arange(segments, dtype=np.int64) * count
    retained_starts = raw_starts + crop
    grid = np.fft.rfftfreq(nfft, d=step)
    lower, upper = window["band_hz"]
    if not (0 < lower < upper < 0.5 / step):
        raise ValueError("Expected a nonempty band below Nyquist")
    mask = (grid >= lower) & (grid <= upper)
    options = td["frequency_mask"]
    if options["exclude_dc"]:
        mask[0] = False
    if options["exclude_nyquist"] and nfft % 2 == 0:
        mask[-1] = False
    half_width = options["notch_half_width_hz_inclusive"]
    spacing = speed_of_light_m_s / (4 * nominal_arm_m)
    centers = np.arange(1, int(np.floor((upper + half_width) / spacing)) + 1) * spacing
    for center in centers:
        mask &= (grid < center - half_width) | (grid > center + half_width)
    bins = np.flatnonzero(mask)
    if not bins.size:
        raise ValueError("Frequency selection removed all FFT bins")
    return {
        "cadence_s": step, "raw_samples_per_segment": count, "fft_samples": nfft,
        "raw_start_indices": raw_starts, "retained_start_indices": retained_starts,
        "frequency_grid_hz": grid, "frequency_mask": mask, "rfft_bin_indices": bins,
        "notch_centers_intersecting_band_hz": centers[centers + half_width >= lower],
    }
