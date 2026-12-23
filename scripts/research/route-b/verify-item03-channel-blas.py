"""Run the frozen item 03 verifier with an equivalent channel-wise contraction."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import platform
import runpy
import sys
from time import perf_counter

import numpy as np


def sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def channel_blas(self, spectrum):
    """Contract T*_[a,f] W_[f,i,j] T_[f,b] one channel pair at a time."""
    spectral_matrix = spectrum[:, None, None] * self.cw
    rows, channels = self.transfer_h.shape[0], spectral_matrix.shape[1]
    columns = self.transfer_t.shape[1]
    matrix = np.empty((rows, channels, columns, channels))
    for left in range(channels):
        for right in range(channels):
            left_weighted = self.transfer_h * spectral_matrix[:, left, right]
            matrix[:, left, :, right] = (left_weighted @ self.transfer_t).real
    matrix = matrix.reshape(rows * channels, columns * channels) * self.prefactor
    return 0.5 * (matrix + matrix.T)


def validate(frozen, args):
    cfg, registration = frozen["validate_header"](args.out, args.config)
    prior = frozen["read"](cfg["previous_config"])
    data = frozen["array"](
        args.out / "physical.npz", "theta", "obs", "directions", "stratum_index"
    )
    parent = frozen["array"](frozen["REDO"] / "physical.npz", "scale", "basis", "raw_basis")
    oracle = frozen["IndependentDensity"](parent, prior)
    kernel = frozen["IndependentKernel"]
    original = kernel.project
    tolerance = cfg["physical"]["numerical_replay_tolerance"]
    checks = []
    for i, stratum in enumerate(cfg["strata"]):
        centers = np.flatnonzero(data["stratum_index"] == i)
        center = int(centers[len(centers) // 2])
        theta = data["theta"][center]
        observations = data["obs"][center].reshape(-1, frozen["DIM"])
        directions = data["directions"]
        start = perf_counter()
        reference = oracle.center(theta, observations, directions)
        reference_values = oracle.at(theta, observations)
        original_seconds = perf_counter() - start
        kernel.project = channel_blas
        try:
            start = perf_counter()
            alternative = oracle.center(theta, observations, directions)
            alternative_values = oracle.at(theta, observations)
            fast_seconds = perf_counter() - start
        finally:
            kernel.project = original
        errors = {
            key: frozen["compare"](reference[key], alternative[key], tolerance,
                                   f"Channel contraction {stratum['name']} {key}")
            for key in reference
        }
        errors["fixed_observation_loglike"] = frozen["compare"](
            reference_values, alternative_values, tolerance, f"Channel contraction {stratum['name']} likelihood"
        )
        checks.append(dict(name=stratum["name"], index=center, theta=theta.tolist(),
                           original_seconds=original_seconds, accelerated_seconds=fast_seconds,
                           maximum_absolute_errors=errors))
    return cfg, registration, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pressure-payload", type=Path, required=True)
    parser.add_argument("--write-receipt", type=Path, required=True)
    parser.add_argument("--runtime-receipt", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    protected = {path.resolve() for path in args.out.iterdir()}
    destinations = {p.resolve() for p in (args.write_receipt, args.runtime_receipt)}
    if (len(destinations) != 2 or destinations & protected
            or args.write_receipt.name == "independent-verification.json"):
        raise ValueError("Use separate, new verifier and runtime receipts")
    verifier = Path("scripts/research/route-b/verify-tdcii-item03.py").resolve()
    cfg = json.loads(args.config.read_text())
    verifier_digest = sha(verifier)
    if verifier_digest != cfg["item03_code_sha256"][verifier.name]:
        raise ValueError("The underlying verifier must match the frozen file hash")
    sys.path.insert(0, str(verifier.parent))
    start = perf_counter()
    frozen = runpy.run_path(str(verifier))
    cfg, registration, cases = validate(frozen, args)
    wrapper = Path(__file__).resolve()
    receipt = dict(
        protocol_sha256=registration["protocol_sha256"],
        protocol_commit=registration["protocol_commit"],
        wrapper_sha256=sha(wrapper),
        verifier_sha256=verifier_digest,
        pressure_payload_sha256=sha(args.pressure_payload),
        absolute_tolerance=cfg["physical"]["numerical_replay_tolerance"], cases=cases,
        validation_seconds=perf_counter() - start,
        array_library=np.__version__, platform=platform.platform(),
        formula="For each (i,j), (T_conj * [S W_ij]) @ T_transpose; reshape (a,i,b,j), symmetrize real part.",
        validate_only=args.validate_only,
    )
    if not args.validate_only:
        print(f"Validated equivalent contractions in {len(cases)} archived strata.", file=sys.stderr, flush=True)
        frozen["IndependentKernel"].project = channel_blas
        sys.argv = [
            str(verifier), "--config", str(args.config), "--out", str(args.out),
            "--pressure-payload", str(args.pressure_payload), "--write-receipt", str(args.write_receipt),
        ]
        frozen["main"]()
        independent = json.loads(args.write_receipt.read_text())
        if not independent["passed"] or independent["verifier_sha256"] != verifier_digest:
            raise ValueError("Unexpected result from the frozen independent verifier")
        receipt["verification_receipt_sha256"] = sha(args.write_receipt)
    receipt["total_seconds"] = perf_counter() - start
    args.runtime_receipt.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
