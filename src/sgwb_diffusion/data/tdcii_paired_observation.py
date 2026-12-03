"""Read one newly generated controlled TDC II realization by pair ID and law."""

from hashlib import file_digest

import numpy as np

from .route_b_features import pack_xyz


def load_tdcii_paired_observation(path, realization_id, law, *, expected_sha256):
    """Return one G/P member in the shared raw-FFT and packed layouts."""
    if law not in ("G", "P"):
        raise ValueError("Expected a TDC II foreground law G or P")
    with open(path, "rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected_sha256:
            raise ValueError("TDC II paired observation SHA-256 mismatch")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as data:
            if data["schema_version"].item() != 1 or data["realization_id"].item() != realization_id:
                raise ValueError("Unregistered TDC II paired observation ID or schema")
            axes = {name: data[name] for name in ("frequency", "time_tcb_s", "parameter_names")}
            theta = data["theta"]
            fft = data[f"{law}_fft_xyz"]
            identity = {name: data[name].item() for name in
                        ("fft_psd_factor", "geometry", "preset", "source_rows_sha256", "cache_sha256",
                         "reference_fixture_sha256", "matrix_sha256", "seed_namespace", "role")}
    if (axes["frequency"].ndim != 1 or axes["time_tcb_s"].ndim != 2
            or axes["parameter_names"].shape != (10,) or theta.shape != (10,)
            or fft.dtype != np.complex128
            or fft.shape != (len(axes["time_tcb_s"]), len(axes["frequency"]), 3)
            or not all(np.isfinite(x).all() for x in (fft, theta, axes["frequency"], axes["time_tcb_s"]))
            or not np.isfinite(identity["fft_psd_factor"]) or identity["fft_psd_factor"] <= 0):
        raise ValueError("Invalid parameter or FFT arrays in the TDC II paired observation")
    return {**axes, **identity, "realization_id": realization_id, "law": law, "parameters_true": theta,
            "data/fft_xyz": fft, "data/packed_xyz": pack_xyz(fft),
            "data/obs_csd_star": fft.conj()[..., :, None] * fft[..., None, :]}
