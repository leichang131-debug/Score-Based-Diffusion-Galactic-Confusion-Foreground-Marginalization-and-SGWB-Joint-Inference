#!/usr/bin/env python3
"""Independently recompute the archived controlled coherent moment evidence."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def expect(condition, label):
    if not condition:
        raise ValueError(label)


def rank_array(cache, prefix):
    """Decode CSR to a tiny n_source × d oracle array with explicit bounds."""
    arrays = [cache[f"{prefix}_{key}"] for key in ("data", "indices", "indptr", "shape")]
    data, indices, offset, shape = arrays
    n_src, d = shape
    expect(len(data) == len(indices) and len(offset) == n_src+1
           and offset[0] == 0 and offset[-1] == len(data)
           and np.all(np.diff(offset) >= 0) and np.all((indices >= 0) & (indices < d))
           and np.isfinite(data).all(), f"{prefix} invalid sparse factor")
    factor = np.zeros(tuple(shape))
    for row, (start, end) in enumerate(zip(offset[:-1], offset[1:], strict=True)):
        cols = indices[start:end]
        expect(np.unique(cols).size == len(cols), "Duplicate core column")
        factor[row, cols] = data[start:end]
    return factor


def max_rel(first, golden):
    denom = np.linalg.norm(golden)
    return float(np.linalg.norm(first-golden)/denom) if denom else float(np.any(first != golden))


def pack(z, basis):
    rotations = np.einsum("...c,kc->...k", z, basis)
    return np.concatenate((rotations.real, -rotations.imag), axis=-1)


def moments(args):
    receipt_path = args.moments / "coherent-moments.json"
    legacy_path = args.moments / "legacy-order.json"
    receipt = json.loads(receipt_path.read_text())
    legacy = json.loads(legacy_path.read_text())
    protocol = json.loads(args.protocol.read_text())
    past = json.loads(Path("results/research/route-b/v19-step01/verification.json").read_text())["source_and_phase"]
    expect(legacy["passed"] and len(legacy["old_serial_mapping"]) == 64
           and legacy["guarded_count"] == protocol["canonical_guard_pool"]["row_count"]
           and legacy["guarded_id_sha256"] == protocol["canonical_guard_pool"]["source_ids_sha256"]
           and legacy["replicated_v19_p_phase_sha256"] == past["P_phase_sha256_by_pair"]
           and legacy["replicated_v19_g_coefficients_sha256"] == past["G_coefficient_sha256_by_pair"],
           "Historical source or coefficient identity changed")
    archive_path = args.moments / "coherent-moments.npz"
    expect(receipt["passed"] and receipt["artifacts"][archive_path.name] == sha(archive_path)
           and receipt["quadratures_sha256"] == sha(args.quadratures), "Changed input/artifact")
    tol = protocol["acceptance"]["same_support_reorder_max_relative"]
    with np.load(args.quadratures, allow_pickle=False) as raw, np.load(archive_path, allow_pickle=False) as cache:
        ids = raw["source_ids"]
        order = np.argsort(ids)
        np.testing.assert_array_equal(ids[order], cache["ids"])
        bins = raw["fft_bins"]
        np.testing.assert_array_equal(bins, cache["fft_bins"])
        layout = protocol["observational_layout"]
        np.testing.assert_array_equal(layout["full_fft_bin_inclusive"], bins[[0, -1]])
        nfft_dt = layout["fft_samples"]*layout["cadence_s"]
        centers = np.rint(raw["source_frequency_hz"]*nfft_dt).astype(int)
        mask = (abs(centers[:, None]-bins[None, :]) <= receipt["response_radius_bins"])
        a, b = [raw[k] * mask[:, None, :, None] for k in ("a", "b")]
        basis = np.array(layout["basis"])
        c_ref, s_ref = [pack(w[order], basis).reshape(len(ids), -1) for w in (a,b)]
        c, s = [rank_array(cache, name) for name in ("cosine", "sine")]
        compare_factors = max(max_rel(c_ref, c), max_rel(s_ref, s))
        expect(compare_factors <= tol, "Sparse factors differ from raw response")
        # Compare RNG bits directly: independent PCG64 construction, same acceptance key.
        random = protocol["randomness"]
        prefix = [random["development_root"], random["geometry_key"], random["parameter_center_key"]]
        expect(random["independent_physical_confirmation_opened"] is False, "Reserved physical confirmation stream was opened")
        np.testing.assert_array_equal(cache["pair_indices"], random["realization_keys"])
        phase, gaussian = [], []
        for pair in cache["pair_indices"]:
            def generator(role, row):
                return np.random.Generator(np.random.PCG64(
                    np.random.SeedSequence([*prefix, int(pair), role, int(row)])))
            phase.append([generator(5, row).uniform(0, 2*np.pi) for row in ids[order]])
            normals = np.stack([generator(6,row).standard_normal(2) for row in ids[order]])
            gaussian.append((normals[:, 0]+1j*normals[:, 1])/np.sqrt(2))
        p = np.broadcast_to(phase, cache["p"].shape)
        g = np.broadcast_to(gaussian, cache["g"].shape)
        np.testing.assert_array_equal(p, cache["p"])
        np.testing.assert_array_equal(g, cache["g"])
        coeff = np.stack((g, np.exp(1j*p)), axis=1)
        gain = cache["powers"][:, cache["source_band"]]
        z = coeff*np.sqrt(gain[:, None, None, :])
        ref_obs = np.einsum("klps,sd->klpd", z.real,c_ref)+np.einsum("klps,sd->klpd", z.imag,s_ref)
        err_obs = max_rel(cache["observations"].reshape(ref_obs.shape), ref_obs)
        probes = cache["probes"]
        # Verify by explicitly summing rank-one update actions and filtering
        # carrier bands. The helper's CSR and observations methods are unused.
        cp = np.einsum("vd,sd->vs", probes, c_ref)
        sp = np.einsum("vd,sd->vs", probes, s_ref)
        by_source = .5*(cp.T[:, :, None]*c_ref[:, None, :]+sp.T[:, :, None]*s_ref[:, None, :])
        action = np.einsum("ks,svd->kvd", gain, by_source)
        err_actions = max_rel(cache["actions"], action)
        by_band = np.stack([by_source[cache["source_band"] == j].sum(axis=0)
                            for j in np.unique(cache["source_band"])])
        err_band_actions = max_rel(cache["band_actions"], by_band)
    expect(max(err_obs, err_actions, err_band_actions) <= tol, "Archived CSR action or coherent sums differ")
    for record in receipt["core_overlap_reorder_checks"]:
        expect(record["freq_writes_min"] == record["freq_writes_max"] == 1 and
               max(record["observations"], record["actions"]) <= tol, "Invalid layout verdict")
    return dict(passed=True, protocol_sha256=sha(args.protocol),
                response_sha256=sha(args.quadratures), archive_sha256=sha(archive_path),
                moments_receipt_sha256=sha(receipt_path), history_receipt_sha256=sha(legacy_path),
                independently_recomputed_G_and_P_source_keys=len(ids)*len(phase)*2,
                sparse_factors_l2_relative=compare_factors, observations_l2_relative=err_obs,
                source_weighted_actions_l2_relative=err_actions, per_band_actions_l2_relative=err_band_actions)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--protocol", type=Path, required=True)
    cli.add_argument("--moments", type=Path, required=True)
    cli.add_argument("--quadratures", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    opts = cli.parse_args()
    result = moments(opts)
    with opts.output.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print("PASS independent raw response, source keys, coherent sums and CSR actions", flush=True)
