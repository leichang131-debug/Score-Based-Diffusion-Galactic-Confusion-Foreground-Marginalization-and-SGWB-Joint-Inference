"""Coordinate conversions for the shared ten-parameter Taiji model."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ParameterContract:
    """Ordered code fields, with conversions that preserve leading batch axes."""

    names: tuple[str, ...]
    paper_scales: tuple[float, ...]
    prior_bounds: tuple[tuple[float, float], ...]
    injection: tuple[float, ...]

    @classmethod
    def load(cls, path: str | Path) -> "ParameterContract":
        config = json.loads(Path(path).read_text())
        if (config["contract_version"] != 1
                or config["prior"] != "independent_uniform_in_code_coordinates"
                or config["model"] != "noise+dwd+ast+sw"):
            raise ValueError("Unsupported parameter contract")
        fields = config["parameters"]
        names = tuple(field["name"] for field in fields)
        scales = tuple(float(field["paper_value_per_code_unit"]) for field in fields)
        bounds = tuple(tuple(map(float, field["prior_bounds_code"])) for field in fields)
        injection = tuple(float(field["injection_code"]) for field in fields)
        if (len(names) != 10 or len(set(names)) != 10
                or not np.all(np.isfinite(scales)) or np.any(np.asarray(scales) <= 0)
                or not np.all(np.isfinite(bounds))
                or not all(lo < value < hi for (lo, hi), value in zip(bounds, injection))):
            raise ValueError("Invalid ten-parameter fields, scales, bounds or injection")
        return cls(names, scales, bounds, injection)

    def _vector(self, values):
        vector = np.asarray(values, dtype=np.float64)
        if vector.shape[-1:] != (len(self.names),) or not np.all(np.isfinite(vector)):
            raise ValueError("Expected finite parameter vectors with a final axis of length 10")
        return vector

    def code_to_paper(self, values):
        """Scale the two instrument amplitudes into SI. Preserve log coordinates."""
        return self._vector(values) * self.paper_scales

    def paper_to_code(self, values):
        return self._vector(values) / self.paper_scales

    def code_to_network(self, values):
        """Map the uniform prior box to [-1, 1] without clipping."""
        lower, upper = np.asarray(self.prior_bounds).T
        return 2.0 * (self._vector(values) - lower) / (upper - lower) - 1.0

    def network_to_code(self, values):
        lower, upper = np.asarray(self.prior_bounds).T
        return lower + (self._vector(values) + 1.0) * (upper - lower) / 2.0
