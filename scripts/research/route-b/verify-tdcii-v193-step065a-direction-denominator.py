#!/usr/bin/env python3
"""Re-enclose the six frozen directional denominators from 24 projected coordinates."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tdcii_v193_step065a_direction_contract import (
    aggregate, compile_native, digest, model_projection, mul, outward, require,
)

Q_PIN = "31db9e2fa1b8405f39fbaa640d106b545b60e9a15d60ac254f87bb3131aa157d"


def compute(chart, registration):
    chart_path = chart / "chart.json"
    chart_sha = digest(chart_path)
    meta = json.loads(chart_path.read_text())
    frozen = json.loads(registration.read_text())
    require(meta["schema"] == "tdcii-v193-step065a-a012-frozen-chart-v1"
            and (meta["center"], meta["bank"]) == ("a-012", "A")
            and meta["model_names"] == frozen["endpoint_names"]
            and meta["array_sha256"]["q"] == frozen["q_lower_file_sha256"] == Q_PIN
            and frozen["input_receipt_sha256"]["chart"] == chart_sha,
            "Chart is outside the frozen directional replay")
    files = ("axes", "probes", "masses", "q")
    paths = {name: chart / f"{name}.npy" for name in files}
    pins = {name: digest(path) for name, path in paths.items()}
    require(all(pins[name] == meta["array_sha256"][name] for name in files),
            "Frozen chart auxiliary arrays changed")
    axes, probes, masses, original_q = (np.load(paths[name], allow_pickle=False) for name in files)
    require(axes.shape == (256, 4740) and probes.shape == (24, 4740)
            and masses.shape == (6, 256) and original_q.shape == (6, 4)
            and all(np.isfinite(x).all() for x in (axes, probes, masses, original_q))
            and np.all(masses >= 0.) and np.all(original_q[:, 1] > 0.),
            "Frozen chart denominator changed")
    with TemporaryDirectory(prefix="tdcii-065a-q-") as temp:
        lib, native = compile_native(Path(temp) / "direction")
        require(native["c_source_sha256"] == frozen["source_sha256"]["tdcii_direction_eft.c"],
                "Native enclosure implementation is outside registration")
        projected = model_projection(lib, axes, probes, masses)
        mid, roundoff, uncertain = aggregate(tuple(x.T for x in mul(projected, projected)))
    radius = outward(roundoff + uncertain)
    low = np.nextafter(mid - radius, -np.inf)
    high = np.nextafter(mid + radius, np.inf)
    original_lower = original_q[:, 1]
    require(np.all(low >= original_lower) and np.all(high >= low),
            "Independent enclosure does not support archived lower denominator")
    return {
        "schema": "tdcii-v193-step065a-a012-direction-denominator-audit-v1",
        "endpoint_registration_sha256": digest(registration),
        "chart_sha256": chart_sha,
        "input_array_sha256": pins,
        "numerical_implementation": native,
        "projections_per_model": 24,
        "denominator_identity": "q = sum_p (sum_j mass_j * (axis_j dot probe_p)^4)^2",
        "official_gate_denominator": "frozen_directional_q_lower",
        "endpoints": {name: {
            "frozen_q_lower": float(ql), "independent_q_lower": float(lo),
            "independent_q_upper": float(hi),
            "signed_lower_bound_normalization": "Use independent_q_upper with the absolute signed lower.",
            "projected_model_midpoints": projected[0][i].tolist(),
            "projected_model_arithmetic_radii": projected[1][i].tolist(),
            "projected_model_input_radii": projected[2][i].tolist(),
        } for i, (name, ql, lo, hi) in enumerate(
            zip(meta["model_names"], original_lower, low, high, strict=True)
        )},
        "passed": True,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chart", required=True, type=Path)
    p.add_argument("--endpoint-registration", required=True, type=Path)
    args = p.parse_args()
    print(json.dumps(compute(args.chart, args.endpoint_registration), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
