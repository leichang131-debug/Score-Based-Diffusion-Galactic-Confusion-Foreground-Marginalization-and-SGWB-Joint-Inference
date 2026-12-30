#!/usr/bin/env python3
"""Recheck raw matrices from the v1.9.4 priority centers in development A."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import platform
import runpy
import tarfile
from time import perf_counter

import numpy as np
import scipy

import tdcii_v193_step065a_block_factor_product as product

SCRIPTS = Path("scripts/research/route-b")
PLAN = Path("configs/research/route-b/v194-step065a-joint-whitening/protocol.json")
RESULTS = Path("results/research/route-b")
CONTROLS = RESULTS / "v193-step065a-development-reference"
SNAPSHOT = RESULTS / (
    "v193-step065a-formal-execution/a800-handoff/20261230-morning-evidence/"
    "snapshot-20261230-morning.tar.gz"
)
STATIONARY_CODE = SCRIPTS / "verify-tdcii-v193-step065a-stationary-dominance.py"
GEOMETRY_CODE = SCRIPTS / "verify-tdcii-v193-step065a-canonical-model-geometry.py"
CORE = product.CORE
NATIVE_CODE = SCRIPTS / "tdcii_cov_eft.c"
FACTOR_RELATIVE = "reference_left_relative_to_exact_factor_error_frobenius_upper"


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def checked_array(path, expected):
    require(digest(path) == expected, f"Frozen array fingerprint differs for {path.name}")
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    require(array.dtype == np.float64 and np.isfinite(array).all(),
            f"Invalid decoded binary64 array {path.name}")
    return array


def bound_gram(bank_root, plan):
    bank_path = bank_root / "source-bank.json"
    bank_sha = digest(bank_path)
    fine_path = bank_root / "fine/receipt.json"
    fine_sha = digest(fine_path)
    bank, fine = read(bank_path), read(fine_path)
    require(bank_sha == fine["bank_manifest_sha256"] == plan["rebuilt_source_manifest_sha256"]
            and len(bank["coefficient_files"]) == plan["batches"]
            and bank["source_count"] == sum(row["sources"] for row in fine["bands"]) == plan["sources"]
            and bank["matrix_dimension"] == plan["dimension"],
            "Wrong source bank or fine Gram denominator")
    require([row["band"] for row in fine["bands"]] == list(range(7)), "Wrong fine Gram order")
    bands, band_pins = [], {}
    for row in fine["bands"]:
        moment = bank["moments"][row["band"]]
        plane, expected = moment["file"], row["stored_plane_sha256"]
        name = f'fine/band-{row["band"]:02}.npy'
        band_pins[plane], band_pins[name] = expected, row["bundle_sha256"]
        require(moment["sha256"] == expected and digest(bank_root / plane) == expected,
                "Frozen baseline foreground plane fingerprint differs")
        values = checked_array(bank_root / name, row["bundle_sha256"])
        require(values.shape == (3, plan["dimension"], plan["dimension"]) and values.flags.c_contiguous
                and np.all(values[2] >= 0), "Invalid fine Gram enclosure")
        bands.append(values)
    manifest_pins = {**band_pins, "source-bank.json": bank_sha, "fine/receipt.json": fine_sha}
    return bank, fine, fine_sha, bands, manifest_pins


def archive_receipts(center, archive):
    names = ("chart/chart.json", "factor/receipt.json", "dominance.json")
    if center == "a-004":
        prefix = f"snapshot-20261230-morning/production/worker-0/{center}/chart/"
        output = {}
        for name in names:
            with archive.extractfile(prefix + name) as stream:
                output[name] = json.load(stream)
        return output
    root = CONTROLS / "charts" / center / "A"
    return {name: read(root / name) for name in names}


def forward_error(native, covariance, scale, high, low, preconditioner):
    """Use a direct signed covariance residual in the stored factor coordinates."""
    n = len(scale)
    trans = np.ascontiguousarray(high.T)
    hi, lo, radius = product.dot_enclosure(trans, trans, symmetric=True)
    del trans
    for left, right, mirror in ((high, low, True), (low, low, False)):
        dot = CORE["matmul"](left, right.T)
        if mirror:
            hi, lo, radius = CORE["represented_sum"](hi, lo, radius, dot.T)
        hi, lo, radius = CORE["represented_sum"](hi, lo, radius, dot)
        mag = CORE["abs_product"](left, right.T)
        term = CORE["upper"](CORE["gamma"](2*n + 6) * mag + 64*n*CORE["TINY"], 12)
        if mirror:
            term = CORE["up"](term + term.T)
        radius = CORE["up"](radius + term)
    factor = CORE["DenseGaussian"](high, scale)
    signed, error = CORE["OLD"]["compensated_residual"](
        native, covariance, factor, hi, lo, radius)
    del hi, lo, radius
    signed, error = CORE["symmetrize"](signed, error)
    # B F_ref-I is enclosed with signed cancellation of B F_hi-I. Using
    # ||B F_lo||_F <= ||B||_F ||F_lo||_F only widens the denominator.
    rows, anchor_defect = CORE["inverse_residual"](high, preconditioner)
    low_action = CORE["upper"](CORE["frob"](preconditioner) * CORE["frob"](low), 12)
    inverse_defect = float(CORE["upper"](anchor_defect + low_action, 8))
    require(inverse_defect < 1, "Independent left-inverse bound is not contractive")
    rows = CORE["upper"](rows + low_action, 8)
    signed_mid, entry_radius, residual = CORE["congruence"](
        preconditioner, rows, inverse_defect, signed, error)
    del signed_mid, entry_radius, signed, error
    eta = residual["certified_congruence_frobenius"]
    # F_ref^-1 F_exact = chol(I+T), T=F_ref^-1(C-F_ref F_ref^T)F_ref^-T.
    result = CORE["OLD"]["chol_forward"](eta)
    return {
        "epsilon_direct_upper": result["cholesky_difference_from_identity_frobenius_upper"],
        "left_inverse_defect_upper": inverse_defect,
        "relative_covariance_residual": residual,
    }


def geometry_check(geometry, axes, probes, masses, registered_q, models):
    lower, upper = geometry["dot_power"](axes, probes.T, 4)
    lo = geometry["pos_dot_bounds"](masses, lower)[0]
    hi = geometry["pos_dot_bounds"](masses, upper)[1]
    q_lo = geometry["pos_sum"](geometry["pos_product_bounds"](lo, lo)[0], 1)[0]
    q_hi = geometry["pos_sum"](geometry["pos_product_bounds"](hi, hi)[1], 1)[1]
    require(np.all(registered_q[:, 1] > 0) and np.all(registered_q[:, 1] <= q_lo)
            and np.all((q_hi - q_lo)/registered_q[:, 1] <= 1e-10),
            "Independent geometry cannot confirm positive q lower")
    return {
        model: {"lower": float(q_lo[i]), "upper": float(q_hi[i]),
                "frozen_q_lower": float(registered_q[i, 1]),
                "projection_lower": lo[i].tolist(), "projection_upper": hi[i].tolist()}
        for i, model in enumerate(models)
    }


def run_center(center, chart_root, expected, plan, bank, fine, fine_sha, bands, native, geometry,
               stationary_module):
    start = perf_counter()
    d = plan["dimension"]
    chart, factor, dominance = (expected[k] for k in ("chart/chart.json", "factor/receipt.json",
                                                       "dominance.json"))
    require(all(read(chart_root / name) == manifest for name, manifest in expected.items()),
            f"Local receipts do not match frozen archive for {center}")
    require(chart["center"] == factor["center"] == dominance["center"] == center
            and chart["bank"] == factor["bank"] == dominance["bank"] == "A"
            and chart["dimension"] == factor["dimension"] == d
            and chart["bank_manifest_sha256"] == dominance["bank_manifest_sha256"]
            == plan["rebuilt_source_manifest_sha256"]
            and chart["fine_gram_sha256"] == fine_sha
            and chart["fine_gram_bundle_sha256"] == [b["bundle_sha256"] for b in fine["bands"]]
            and chart["model_names"] == plan["models"],
            f"Local matrices have wrong identity for {center}")
    array_pins = {f"chart/{key}.npy": value for key, value in chart["array_sha256"].items()}
    arrays = {p.rsplit("/", 1)[1][:-4]: checked_array(chart_root / p, h)
              for p, h in array_pins.items()}
    raw_pins = {**array_pins}
    for name, previous in factor["targets"].items():
        for key, sha in previous["outputs"].items():
            raw_pins[f"factor/{name}/{key}"] = sha
    for key, sha in factor["original_inverse_outputs"].items():
        raw_pins[f"factor/{key}"] = sha
    for name, sha in raw_pins.items():
        if name not in array_pins:
            require(digest(chart_root / name) == sha, f"Local factor artifact differs from archive: {name}")
    raw_pins.update({k: digest(chart_root / k) for k in expected})
    require(raw_pins["chart/chart.json"] == factor["chart_receipt_sha256"]
            == dominance["chart_receipt_sha256"]
            and raw_pins["factor/receipt.json"] == dominance["factor_receipt_sha256"],
            "Raw covariance, factor and dominance receipts bind distinct inputs")
    combined = arrays["combined"]
    scale = arrays["scale"]
    require(combined.shape == (3, d, d) and scale.shape == (d,) and np.all(scale > 0)
            and np.array_equal(scale, np.sqrt(np.diag(arrays["rounded"])))
            and CORE["array_pin"](scale) == chart["scale_sha256"],
            "Invalid fixed scale or combined covariance")
    require(CORE["array_pin"](arrays["factor"]) == chart["factor_representation_sha256"],
            "Anchor factor byte identity differs")
    stationary, weights = stationary_module["STATIONARY"](np.asarray(chart["theta"]), bank)
    require(CORE["array_pin"](stationary) == chart["stationary_sha256"] == dominance["stationary_sha256"]
            and np.array_equal(weights, arrays["weights"]) and np.all(weights >= 0),
            "Stationary covariance or weights diverge from the frozen chart")
    positive = stationary_module["check_positive"](native, stationary)
    require(positive["positive_definite"] and positive["preconditioned_min_eigen_lower"] > 0
            and dominance["certified_foreground_upper_ratio_fine"] == 1.,
            "Fine-covariance foreground dominance not supported")
    reconstructed = np.zeros_like(combined)
    reconstructed[0] = stationary
    del stationary
    for weight, fine_band in zip(weights, bands, strict=True):
        native.tdcii_cov_dense_add(d*d, *reconstructed, *fine_band, float(weight))
    require(np.array_equal(reconstructed, combined), "Independent seven-band fine assembly differs")
    del reconstructed

    high, low, preconditioner = (
        np.load(chart_root / name, mmap_mode="r", allow_pickle=False)
        for name in ("factor/combined/factor-hi.npy", "factor/combined/factor-lo.npy",
                     "factor/inverse.npy")
    )
    require(all(array.shape == (d, d) and array.dtype == np.float64
                and np.isfinite(array).all() and np.array_equal(np.tril(array), array)
                for array in (high, low, preconditioner))
            and np.all(high.diagonal() > np.abs(low.diagonal())),
            "Stored factor limbs are not lower with a positive diagonal")
    raw_error = forward_error(native, combined, scale, high, low, preconditioner)
    archived_epsilon = factor["targets"]["combined"]["factor_refinement"][FACTOR_RELATIVE]
    axes, probes, masses = (arrays[key] for key in ("axes", "probes", "masses"))
    require(axes.shape == (256, d) and probes.shape == (plan["probes"], d)
            and masses.shape == (len(plan["models"]), 256) and np.all(masses >= 0)
            and arrays["q"].shape == (len(plan["models"]), 4),
            "Malformed frozen model geometry")
    by_model = geometry_check(geometry, axes, probes, masses, arrays["q"], plan["models"])
    return {
        "center": center, "input_sha256": raw_pins, "stationary_positivity": positive,
        "matching_reconstructed_covariance": True, "kappa": 1.,
        "epsilon_archived_upper": archived_epsilon,
        **raw_error, "q_direction_by_model": by_model,
        "model_endpoints": len(by_model), "wall_seconds": perf_counter() - start,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--control-charts", type=Path, required=True)
    parser.add_argument("--a004-chart", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan = read(PLAN)
    require(plan["schema"] == "tdcii-v194-step065a-joint-whitening-v1"
            and plan["target"] == "combined", "Protocol differs from the frozen target")
    for path, sha in plan["inputs_sha256"].items():
        require(digest(Path(path)) == sha, f"Registered repository input changed: {path}")
    args.out.mkdir()
    started = perf_counter()
    bank, fine, fine_sha, bands, bank_pins = bound_gram(args.bank, plan)
    geometry = runpy.run_path(str(GEOMETRY_CODE))
    stationary_module = runpy.run_path(str(STATIONARY_CODE))
    native, native_info = CORE["PART"]["native_engine"](NATIVE_CODE, args.out / (
        "covariance.dylib" if platform.system() == "Darwin" else "covariance.so"))
    known = {
        "dot_product": product.known_answer(),
        "direction_geometry": geometry["known_answer"](),
        "stationary_positivity": stationary_module["check_positive"](
            native, np.array([[2., .375], [.375 + 2**-40, 1.]])),
    }
    centers = {}
    with tarfile.open(SNAPSHOT, mode="r:gz") as archive:
        for center in [*plan["control_centers"], "a-004"]:
            chart_root = args.a004_chart if center == "a-004" else args.control_charts / center / "A"
            result = run_center(center, chart_root, archive_receipts(center, archive), plan, bank,
                                fine, fine_sha, bands, native, geometry, stationary_module)
            with (args.out / f"{center}.json").open("x") as stream:
                json.dump(result, stream, indent=2, allow_nan=False)
                stream.write("\n")
            centers[center] = result
            print(center, result["epsilon_direct_upper"], result["epsilon_archived_upper"],
                  result["wall_seconds"], flush=True)
    receipt = {
        "schema": "tdcii-v194-step065a-local-raw-matrix-verification-v1",
        "protocol_sha256": digest(PLAN),
        "implementation_sha256": {
            path.name: digest(path) for path in (Path(__file__), SCRIPTS / Path(product.__file__).name,
                STATIONARY_CODE, GEOMETRY_CODE, NATIVE_CODE)
        },
        "toolchain": {"python": platform.python_version(), "numpy": np.__version__,
                      "scipy": scipy.__version__, "platform": platform.machine(), "native": native_info},
        "frozen_bank_inputs_sha256": bank_pins,
        "known_answers": known, "centers": centers, "raw_center_count": len(centers),
        "missing_matching_raw_center_ids": ["a-008", "a-022"],
        "scope": "Same-chart local custody, fine Gram assembly, positivity, direction q, and independent left factor residual check.",
        "formal_handoff_issued": False, "elapsed_seconds": perf_counter() - started,
    }
    with (args.out / "receipt.json").open("x") as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
