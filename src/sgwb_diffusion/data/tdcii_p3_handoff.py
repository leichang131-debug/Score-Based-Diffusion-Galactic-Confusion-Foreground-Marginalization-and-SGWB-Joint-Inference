"""Select controlled P3 observations and construct the full-XYZ data interface."""

import numpy as np

from .route_b_features import pack_xyz


def load_controlled_case(path, point, realization_id, law):
    """Read an explicit (point, realization, law) from the frozen P3 fixture."""
    with np.load(path, allow_pickle=False) as data:
        selected = []
        for field, label in (("points", point), ("realization_ids", realization_id), ("laws", law)):
            matches = np.flatnonzero(data[field] == label)
            if len(matches) != 1:
                raise ValueError(f"Unregistered P3 fixture selection: {field}={label}")
            selected.append(matches.item())
        index, realization, model = selected
        fft = data["controlled_fft_xyz"][index, realization, model]
        if fft.ndim != 3 or fft.shape[-1] != 3 or not np.isfinite(fft).all():
            raise ValueError("Invalid controlled XYZ FFT")
        result = {
            "frequency": data["frequency"], "time_tcb_s": data["time_tcb_s"],
            "parameters_true": data["theta"][index], "parameter_names": data["parameter_names"],
            "fft_psd_factor": data["fft_psd_factor"].item(), "data/fft_xyz": fft,
            "data/obs_csd_star": fft.conj()[..., :, None] * fft[..., None, :],
            "data/packed_xyz": pack_xyz(fft),
            "reference/foreground_csd_star_at_truth": data["foreground_csd_star_at_truth"][index],
        }
        result.update({f"tables/{name}": data[f"table_{name}"]
                       for name in ("response", "acc_transfer", "oms_transfer")})
    return result
