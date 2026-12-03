"""Read one newly generated controlled TDC II realization by pair ID and law."""

from hashlib import file_digest

import numpy as np

from .route_b_features import pack_xyz

LAWS = ("G", "P")
SHARED_COMPONENTS = ("ACC", "OMS", "AST", "SW")
CLOSURE_TOLERANCE = 1e-12


def _validate_pair(data, shape):
    shared = data["shared_component_fft_xyz"]
    total = np.stack([data[f"{law}_fft_xyz"] for law in LAWS])
    foreground = np.stack([data[f"foreground_{law}_fft_xyz"] for law in LAWS])
    if (tuple(data["shared_component_names"]) != SHARED_COMPONENTS
            or shared.shape != (len(SHARED_COMPONENTS), *shape)
            or total.shape != (len(LAWS), *shape) or foreground.shape != total.shape
            or any(array.dtype != np.complex128 or not np.isfinite(array).all()
                   for array in (shared, total, foreground))):
        raise ValueError("Invalid G/P or shared component FFT arrays in the TDC II paired observation")

    with np.errstate(over="ignore", invalid="ignore"):
        common = shared.sum(axis=0)
        foreground_difference = foreground[0] - foreground[1]
        peak = np.max(np.abs(total), axis=(1, 2, 3))
        closure = np.max(np.abs(total - (foreground + common)), axis=(1, 2, 3))
        pair_peak = np.max(np.abs(foreground_difference))
        pair_error = np.max(np.abs((total[0] - total[1]) - foreground_difference))
    if (not np.isfinite([*peak, *closure, pair_peak, pair_error]).all()
            or np.any(peak <= 0) or pair_peak <= 0
            or np.any(closure > CLOSURE_TOLERANCE * peak)
            or pair_error > CLOSURE_TOLERANCE * pair_peak):
        raise ValueError("TDC II G/P component closure failed")
    return total


def load_tdcii_paired_observation(path, realization_id, law, *, expected_sha256,
                                  expected_role, expected_seed_namespace):
    """Read a complete G/P archive with its expected role and random namespace."""
    if law not in LAWS:
        raise ValueError("Expected a TDC II foreground law G or P")
    with open(path, "rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected_sha256:
            raise ValueError("TDC II paired observation SHA-256 mismatch")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as data:
            try:
                version = data["schema_version"]
                if (version.ndim or version.dtype.kind not in "iu" or version.item() != 1
                        or data["realization_id"].item() != realization_id):
                    raise ValueError("Unregistered TDC II paired observation ID or schema")
                axes = {name: data[name] for name in ("frequency", "time_tcb_s", "parameter_names")}
                theta = data["theta"]
                identity = {name: data[name].item() for name in
                            ("fft_psd_factor", "geometry", "preset", "source_rows_sha256", "cache_sha256",
                             "reference_fixture_sha256", "matrix_sha256", "seed_namespace", "role")}
                if (identity["role"] != expected_role
                        or type(identity["seed_namespace"]) is not int
                        or identity["seed_namespace"] != expected_seed_namespace):
                    raise ValueError("Unexpected TDC II observation role or random namespace")
                if (axes["frequency"].ndim != 1 or not axes["frequency"].size
                        or axes["time_tcb_s"].ndim != 2 or not axes["time_tcb_s"].size
                        or axes["parameter_names"].shape != (10,) or theta.shape != (10,)
                        or not all(x.dtype.kind in "fiu" and np.isfinite(x).all()
                                   for x in (theta, axes["frequency"], axes["time_tcb_s"]))
                        or not isinstance(identity["fft_psd_factor"], (int, float))
                        or not np.isfinite(identity["fft_psd_factor"]) or identity["fft_psd_factor"] <= 0):
                    raise ValueError("Invalid parameter or FFT axes in the TDC II paired observation")
                shape = (len(axes["time_tcb_s"]), len(axes["frequency"]), 3)
                fft = _validate_pair(data, shape)[LAWS.index(law)]
            except KeyError as error:
                raise ValueError(f"Incomplete TDC II paired observation: {error}") from error

    with np.errstate(over="ignore", invalid="ignore"):
        csd = fft.conj()[..., :, None] * fft[..., None, :]
    if not np.isfinite(csd).all():
        raise ValueError("Nonfinite TDC II observation cross spectrum")
    return {**axes, **identity, "realization_id": realization_id, "law": law, "parameters_true": theta,
            "data/fft_xyz": fft, "data/packed_xyz": pack_xyz(fft), "data/obs_csd_star": csd}
