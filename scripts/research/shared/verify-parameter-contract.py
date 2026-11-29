#!/usr/bin/env python3
"""Verify the shared parameter contract against the pinned Figure 8 campaign."""

import ast
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
UPSTREAM = ROOT / "external/taiji-sgwb-time-domain"
CONFIG = ROOT / "configs/research/shared/parameters.json"
FORMAL = ROOT / "results/taiji-sgwb-time-domain/formal-sampling"
PROVENANCE = ROOT / "results/research/shared/p1.1-figure-8-provenance/audit.json"
DRIVER = UPSTREAM / "scripts/astro/ch33_sw10_fullxyz_20260531.py"
sys.path[:0] = [str(ROOT / "src"), str(UPSTREAM)]

from infer import NAMES, make_loglike, record_for
from py_code.parameters import input_parameters, para_range
from sgwb_diffusion.physics.parameters import ParameterContract


def campaign_constants():
    # The production driver changes cwd and imports the simulation stack.
    # Read only its parameter-order tuple and literal truth vector.
    tree = ast.parse(DRIVER.read_text())
    wanted = {"FIT_NAMES_FULL", "TRUTH_FULL"}
    assignments = {node.targets[0].id: node.value for node in tree.body
                   if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                   and node.targets[0].id in wanted}
    nodes = assignments["TRUTH_FULL"].args[0].elts
    truth = [ast.literal_eval(node.left) / ast.literal_eval(node.right)
             if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)
             else ast.literal_eval(node) for node in nodes]
    return ast.literal_eval(assignments["FIT_NAMES_FULL"]), truth


def verify_posterior(h5, contract):
    np.testing.assert_array_equal(h5["pe/fit_parameter_names"].asstr()[:], contract.names)
    np.testing.assert_array_equal(h5["pe/truth_fit"][:], contract.injection)


def verify_archives(contract, cases):
    results = {}
    for fit, case in cases.items():
        original = UPSTREAM / case["author_posterior"]["path_under_upstream"]
        record = record_for(fit)
        np.testing.assert_array_equal(record["fit_names"], contract.names)
        with h5py.File(original) as h5:
            verify_posterior(h5, contract)
            np.testing.assert_array_equal(h5["parameter_names"].asstr()[:], contract.names)
            np.testing.assert_array_equal(h5["prior_bounds"][:], contract.prior_bounds)
            np.testing.assert_array_equal(h5["parameters_true"][:], contract.injection)
        with tarfile.open(FORMAL / "archives" / case["fresh_posterior"]["archive"]) as archive:
            prefix = f"production/{fit}/"
            with h5py.File(io.BytesIO(archive.extractfile(prefix + "posterior.h5").read())) as h5:
                verify_posterior(h5, contract)
            bilby = json.load(archive.extractfile(prefix + f"{fit}_result.json"))
        np.testing.assert_array_equal(bilby["search_parameter_keys"], contract.names)
        bounds = []
        for name in contract.names:
            prior = bilby["priors"][name]
            np.testing.assert_equal(prior["__name__"], "Uniform")
            bounds.append([prior["kwargs"]["minimum"], prior["kwargs"]["maximum"]])
        np.testing.assert_array_equal(bounds, contract.prior_bounds)
        results[fit] = {"author_hdf5": "pass", "fresh_hdf5": "pass", "fresh_bilby_priors": "pass"}
    return results


def verify_coordinates(contract):
    lower, upper = np.asarray(contract.prior_bounds).T
    points = np.asarray([lower, upper, (lower + upper) / 2, contract.injection])
    network = contract.code_to_network(points)
    np.testing.assert_array_equal(network[:3], np.broadcast_to([[-1], [1], [0]], (3, 10)))
    np.testing.assert_allclose(contract.network_to_code(network), points, rtol=0, atol=4e-15)
    np.testing.assert_allclose(contract.code_to_network(contract.network_to_code(network)),
                               network, rtol=0, atol=4e-15)
    paper = contract.code_to_paper(points)
    np.testing.assert_allclose(contract.paper_to_code(paper), points, rtol=0, atol=4e-15)
    np.testing.assert_allclose(paper[-1, :2], [3e-15, 8e-12], rtol=2e-16, atol=0)
    np.testing.assert_array_equal(paper[:, 2:], points[:, 2:])
    return {"points": ["lower", "upper", "midpoint", "injection"],
            "absolute_tolerance": 4e-15,
            "noise_amplitudes_paper_si": paper[-1, :2].tolist(),
            "code_network_max_abs_error": float(np.max(np.abs(contract.network_to_code(network) - points))),
            "code_paper_max_abs_error": float(np.max(np.abs(contract.paper_to_code(paper) - points)))}


def verify_noise_scaling(contract, author_fit):
    # Use a positive-definite frequency bin from each real transfer table.
    # With zero observations, one segment and one noise term, the upstream
    # likelihood is minus the log determinant plus its chosen constant.
    report = {}
    with h5py.File(author_fit) as h5:
        for index, field in enumerate(("acc_transfer", "oms_transfer")):
            table = h5[f"tables/{field}"][:]
            positive = np.flatnonzero(np.all(np.linalg.eigvalsh(table) > 0, axis=-1))
            bin_index = int(positive[len(positive) // 2])
            transfer = table[bin_index:bin_index + 1]
            freq = float(h5["frequency"][bin_index])
            arrays = {"frequency": np.array([freq]),
                      "data/obs_csd_star": np.zeros((1, 1, 3, 3), dtype=complex),
                      "tables/response": np.zeros_like(transfer),
                      "tables/acc_transfer": np.zeros_like(transfer),
                      "tables/oms_transfer": np.zeros_like(transfer)}
            arrays[f"tables/{field}"] = transfer
            loglike = make_loglike(arrays, {"segment_days": 1, "likelihood_factor": 1}, backend="jax")
            base = np.asarray(contract.injection).copy()
            base[1 - index] = 0
            doubled = base.copy()
            doubled[index] *= 2
            physical = contract.code_to_paper(base)[index]
            scale = np.max(np.abs(transfer[0]))
            chol = np.linalg.cholesky(transfer[0] / scale)
            logdet = 2 * np.log(np.real(np.diag(chol))).sum() + 3 * np.log(scale * physical**2)
            expected = -3 * np.log(np.pi) - logdet
            np.testing.assert_allclose(float(loglike(base)), expected, atol=1e-10, rtol=0)
            delta = float(loglike(doubled) - loglike(base))
            power_ratio = float(np.exp(-delta / 3))
            np.testing.assert_allclose(power_ratio, 4, rtol=1e-12, atol=0)
            report[field] = {"frequency_hz": freq, "observed_power_ratio": power_ratio,
                             "expected_power_ratio": 4, "loglike_delta": delta,
                             "baseline_loglike_abs_error": abs(float(loglike(base)) - expected)}
    return report


def main():
    contract = ParameterContract.load(CONFIG)
    driver_names, driver_truth = campaign_constants()
    np.testing.assert_array_equal(contract.names, NAMES)
    np.testing.assert_array_equal(contract.names, driver_names)
    np.testing.assert_array_equal(contract.injection, driver_truth)
    np.testing.assert_array_equal(contract.prior_bounds, [para_range[name][:2] for name in NAMES])
    provenance = json.loads(PROVENANCE.read_text())
    cases = provenance["cases"]
    general_truth = input_parameters("noise+dwd+ast+sw")
    noise_scaling = verify_noise_scaling(
        contract, UPSTREAM / cases["fit_081"]["author_posterior"]["path_under_upstream"])
    import jax

    report = {
        "status": "pass",
        "upstream_commit": provenance["upstream_commit"],
        "parameter_config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
        "names": contract.names,
        "bounds_code": contract.prior_bounds,
        "injection_code": contract.injection,
        "generic_injection_differences": {
            name: {"generic": float(generic), "figure_8": exact}
            for name, generic, exact in zip(NAMES, general_truth, contract.injection)
            if generic != exact
        },
        "archives": verify_archives(contract, cases),
        "coordinates": verify_coordinates(contract),
        "noise_test_backend": f"jax_{jax.default_backend()}_float64",
        "upstream_noise_scaling": noise_scaling,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
