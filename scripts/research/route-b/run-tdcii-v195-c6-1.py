"""Frozen two-day engineering replay for C6.1. It never constructs observations."""
import argparse
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import resource
import sys
import tempfile
from time import perf_counter

import numpy as np
import scipy
from scipy.linalg import solve_triangular


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path, expected):
    require(path.is_file(), f"Missing frozen input: {path.name}")
    require(digest(path) == expected, f"Invalid frozen input fingerprint: {path.name}")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def fingerprint(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def array_key(value):
    return np.ascontiguousarray(value, dtype="<f8").tobytes().hex()


def atomic_json(path, payload):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as fp:
        temp = Path(fp.name)
        fp.write(canonical(payload))
        fp.flush()
        os.fsync(fp.fileno())
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def as_theta(value):
    shape = np.asarray(value, dtype=np.float64)
    require(shape.shape == (10,) and np.isfinite(shape).all(),
            "Expected finite ten-coordinate parameter point")
    return shape


def template_key(component, theta):
    selections = {"AST": [7], "SW": [9], "AST_SW": [6, 7, 8, 9]}
    return array_key(theta[selections[component]])


def timed(function):
    start = perf_counter()
    value = function()
    return value, perf_counter() - start


def algebra(covariance, factor, y, z):
    # This probe works in the row-equilibrated raw-Cholesky coordinates.
    scale = factor.scale
    rhs = y / scale[:, None]
    corr = covariance / scale[:, None] / scale[None, :]
    norm = np.linalg.norm
    reconstructed = factor.lower @ z
    inverse_actions = solve_triangular(factor.lower, z, lower=True, trans="T",
                                       check_finite=False)
    require(np.isfinite(inverse_actions).all(), "Non-finite solve")
    return {
        "whiten_roundtrip_relative": float(norm(reconstructed - rhs) / norm(rhs)),
        "solve_backward_relative": float(norm(corr @ inverse_actions - rhs) /
                                         (norm(corr) * norm(inverse_actions) + norm(rhs))),
    }


def evaluate(context, covariance, theta):
    (factor, factor_s) = timed(lambda: context.module.DenseGaussian.factor(covariance))
    start = perf_counter()
    y = context.physical.y.T
    z = factor.whiten(y)
    quad = np.square(z).sum(axis=0)
    gaussian = -.5 * (len(z) * np.log(2 * np.pi) + factor.logdet + quad) + len(z)//3 * np.log(6.)
    density_s = perf_counter() - start
    rho, head_s = timed(lambda: context.module.head(context.physical.models, theta, z.T))
    record = {"theta": theta.tolist(), "logdet": factor.logdet, "quad": quad.tolist(),
              "D": gaussian.tolist(), "rho": rho.tolist(), "B": (gaussian + rho).tolist(),
              "whitened_key": hashlib.sha256(bytes.fromhex(array_key(z.T))).hexdigest()}
    times = {"factor_s": factor_s, "density_s": density_s, "B_two_heads_s": head_s}
    return record, z.T.copy(), factor, times


@dataclass
class Trial:
    record: dict
    white: np.ndarray
    templates: dict
    hits: list
    numerical: dict
    timing: dict


class ReplayContext:
    """Frozen engineering identity for one backend and byte-verified domain."""

    def __init__(self, protocol_path, bank):
        self.protocol = load_json(protocol_path)
        self.protocol_hash = digest(protocol_path)
        root = Path.cwd()
        for name, expected in self.protocol["pinned_repo_inputs_sha256"].items():
            checked(root / name, expected)
        for name, expected in self.protocol["pinned_bank_inputs_sha256"].items():
            checked(bank / name, expected)
        audit_path = root / "docs/research-plan/route-ab/v1.9.5-audit/benchmark.py"
        spec = importlib.util.spec_from_file_location("archive_benchmark", audit_path)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        self.physical = self.module.Context(bank)
        runtime = {"python": platform.python_version(), "numpy": np.__version__,
                   "scipy": scipy.__version__, "machine": platform.machine(),
                   "system": platform.system(), "system_release": platform.release(),
                   "threads": {name: os.getenv(name) for name in (
                       "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                       "VECLIB_MAXIMUM_THREADS")}}
        self.binding = {
            "protocol": self.protocol_hash, "implementation": digest(Path(__file__)),
            "geometry": fingerprint(self.protocol["layout"]),
            "window": self.protocol["pinned_repo_inputs_sha256"][
                "results/research/route-b/v193-step0604/window-factors.npz"],
            "observation": hashlib.sha256(bytes.fromhex(array_key(self.physical.y))).hexdigest(),
            "model": [self.protocol["pinned_repo_inputs_sha256"][name]
                      for name in self.protocol["pinned_repo_inputs_sha256"] if "v193-step064/" in name],
            "bank": self.protocol["pinned_bank_inputs_sha256"],
            "backend": runtime,
            "chart": "raw XYZ2 row equilibrated Cholesky",
        }
        with np.load(Path("results/research/route-b/v193-step062/solver-witness.npz"),
                     allow_pickle=False) as witness:
            self.points = {}
            for name, entry in self.protocol["known_answer_points"].items():
                point = witness["theta"][entry["archive_row"]].copy()
                for index in (entry.get("copy_background_indices_from_anchor", []) +
                              entry.get("copy_shape_indices_from_anchor", [])):
                    point[index] = witness["theta"][0, index]
                self.points[name] = point
            anchors = self.protocol["known_answer_points"]
            self.historical = {name: witness["f395-0__dense__logpdf"][anchors[name]["archive_row"], 64:].tolist()
                               for name in ("anchor", "both_shapes", "registered_far_21", "registered_far_25")}

    def direct(self, name):
        theta = self.points[name]
        cov, rebuild_s = timed(lambda: self.physical.direct(theta))
        record, white, factor, secs = evaluate(self, cov, theta)
        lu, lu_s = timed(lambda: self.independent_lu(cov))
        checks = algebra(cov, factor, self.physical.y.T, white.T)
        one_column = np.column_stack([factor.whiten(row) for row in self.physical.y]).T
        checks["batched_relative"] = relative(white, one_column)
        checks["direct_lu_absolute_nat"] = maximum_difference(record["D"], lu["D"])
        checks["zero_correction_absolute_nat"] = maximum_difference(
            record["D"], factor.logpdf(self.physical.y.T, raw_xyz_measure=True))
        return dict(value=record, checks=checks, lu=lu,
                    timing={**secs, "covariance_s": rebuild_s, "independent_lu_s": lu_s}), white

    def independent_lu(self, cov):
        from tdcii_v193_step062_gaussian import independent_lu_parts
        quad, determinant = independent_lu_parts(cov, self.physical.y.T)
        n = len(cov)
        value = -.5 * (n * np.log(2 * np.pi) + determinant + quad) + n//3 * np.log(6.)
        return {"quad": quad.tolist(), "logdet": determinant, "D": value.tolist()}


class Cache:
    """Accepted-state template cache. A proposed factor and white vector are never cached."""

    def __init__(self, context, mode, fixed=None):
        self.context = context
        self.mode = mode
        self.components = ("AST_SW",) if mode == "combined" else ("AST", "SW")
        self._accepted = {}
        self.current = None
        self.pending = None
        if fixed is None:
            fixed = [context.physical.template(context.physical.x, name) for name in ("ACC", "OMS")]
        self.fixed = fixed

    def stage(self, theta):
        require(self.pending is None, "Settle previous trial before constructing a new trial")
        point = as_theta(theta)
        physical = self.context.physical
        templ = {}
        hits = []
        start = perf_counter()
        for component in self.components:
            key = template_key(component, point)
            entry = self._accepted.get(component)
            if entry is not None and entry[0] == key:
                hits.append(component)
                templ[component] = entry
            elif component == "AST_SW":
                spectra = self.context.module.stationary_component_psds(physical.spec, point, physical.h)
                templ[component] = key, physical.project(spectra["AST"] + spectra["SW"])
            else:
                templ[component] = key, physical.template(point, component)
        projection_s = perf_counter() - start
        weights = (point[:2] / physical.x[:2])**2
        if self.mode == "combined":
            cov = templ["AST_SW"][1].copy()
            tables = self.fixed + physical.gb
        else:
            cov = np.zeros((len(physical.y.T), len(physical.y.T)))
            weights = np.r_[weights, 10.**(point[[6, 8]] - physical.x[[6, 8]])]
            tables = self.fixed + [templ[c][1] for c in self.components] + physical.gb
        assemble_start = perf_counter()
        self.context.module.add(cov, np.r_[weights, physical.weights(point)], tables)
        assembly_s = perf_counter() - assemble_start
        values, white, factor, secs = evaluate(self.context, cov, point)
        checks = algebra(cov, factor, physical.y.T, white.T)
        self.pending = Trial(values, white, templ, hits, checks,
                             {"projection_s": projection_s, "assembly_s": assembly_s, **secs})
        return self.pending

    def settle(self, promote):
        require(self.pending is not None, "No pending trial")
        if promote:
            self._accepted = self.pending.templates
            self.current = self.pending.record
        self.pending = None

    def packet(self, position):
        require(self.current is not None and self.pending is None, "Cannot checkpoint unsettled trial")
        payload = {"schema": "tdcii-v195-c6-1-cache-state-v1", "scope": self.context.binding,
                   "mode": self.mode, "position": position, "current": self.current,
                   "keys": {name: value[0] for name, value in self._accepted.items()}}
        return {"payload": payload, "sha256": fingerprint(payload)}

    @classmethod
    def restore(cls, context, mode, packet, position, current_tag, fixed=None):
        payload = packet.get("payload")
        require(isinstance(payload, dict) and packet.get("sha256") == fingerprint(payload),
                "Checkpoint payload fingerprint changed")
        require(payload.get("schema") == "tdcii-v195-c6-1-cache-state-v1",
                "Wrong cache checkpoint schema")
        require(payload.get("scope") == context.binding, "Cache checkpoint belongs to a different context")
        require(payload.get("mode") == mode and payload.get("position") == position,
                "Cache checkpoint mode or position differs")
        theta = as_theta(payload["current"]["theta"])
        require(array_key(theta) == array_key(context.points[current_tag]), "Incorrect current point")
        expected = ("AST_SW",) if mode == "combined" else ("AST", "SW")
        require(payload["keys"] == {name: template_key(name, theta) for name in expected},
                "Cache checkpoint template keys differ from stored state")
        engine = cls(context, mode, fixed)
        trial = engine.stage(theta)
        require(fingerprint(trial.record) == fingerprint(payload["current"]),
                "Cold restoration changed accepted density or white vector")
        engine.settle(True)
        return engine


def maximum_difference(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


def relative(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), np.finfo(float).tiny))


def run_track(context, engine, start, stop, reference, white, out):
    steps = context.protocol["same_input_replays"][engine.mode]
    records, new_white = [], {}
    for index in range(start, stop):
        tag, action, expected_hits = steps[index]
        before = engine.current
        trial = engine.stage(context.points[tag])
        require(trial.hits == expected_hits, f"{tag}: bad template-key transition")
        other = reference[tag]["value"]
        errors = {key: maximum_difference(trial.record[key], other[key])
                  for key in ("D", "B", "rho", "quad", "logdet")}
        errors["white_relative"] = relative(trial.white, white["direct_" + tag])
        gate = context.protocol["acceptance"]
        require(max(errors["D"], errors["B"]) <= gate["full_direct_reference_absolute_nat_max"],
                f"{tag}: absolute log density disagreement")
        require(max(trial.numerical.values()) <= gate["algebra_relative_max"],
                f"{tag}: numerical solve or whitening residual")
        engine.settle(action == "commit")
        if action == "rollback":
            require(engine.current == before, f"{tag}: rejected trial overwrote the accepted target")
        answer = {"proposal": index + 1, "tag": tag, "action": action, "hits": trial.hits,
                  "value": trial.record, "accepted_point_after": engine.current["theta"],
                  "accepted_state_sha256": fingerprint(engine.current),
                  "same_bank_errors": errors, "algebra": trial.numerical, "timing": trial.timing}
        records.append(answer)
        new_white[f"{engine.mode}_{index + 1:02}"] = trial.white
        if index + 1 == context.protocol["checkpoint_after_proposal"] and out is not None:
            atomic_json(out / f"{engine.mode}-checkpoint.json", engine.packet(index + 1))
    return records, new_white


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", type=Path, help="Output of a prior run with closed checkpoints")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    begin = perf_counter()
    context = ReplayContext(args.protocol, args.bank)
    verification_s = perf_counter() - begin
    if args.resume:
        authors = load_json(args.resume / "run.json")
        require(authors["scope"] == context.binding, "Reference report context differs")
        reference = authors["direct"]
        with np.load(args.resume / "white.npz", allow_pickle=False) as archive:
            white = {name: archive[name] for name in archive.files if name.startswith("direct_")}
    else:
        reference, white = {}, {}
        for tag in context.points:
            reference[tag], white["direct_" + tag] = context.direct(tag)
            print("Direct", tag, flush=True)
    modes = {}
    fixed, fixed_s = timed(lambda: [context.physical.template(context.physical.x, name)
                                  for name in ("ACC", "OMS")])
    for mode, steps in context.protocol["same_input_replays"].items():
        if args.resume:
            position = context.protocol["checkpoint_after_proposal"]
            current_tag = next(step[0] for step in reversed(steps[:position]) if step[1] == "commit")
            engine = Cache.restore(context, mode,
                                   load_json(args.resume / f"{mode}-checkpoint.json"),
                                   position, current_tag, fixed)
        else:
            engine, position = Cache(context, mode, fixed), 0
        modes[mode], new_white = run_track(context, engine, position, len(steps), reference, white, args.out)
        white.update(new_white)
        print("Complete", mode, flush=True)
    ru = resource.getrusage(resource.RUSAGE_SELF)
    report = {"schema": "tdcii-v195-c6-1-cache-run-v1", "scope": context.binding,
              "run_kind": "resumed_new_process" if args.resume else "continuous",
              "direct": reference, "tracks": modes, "historical_062_D": context.historical,
              "timing": {"verification_and_loading_s": verification_s, "instrument_setup_s": fixed_s,
                         "full_wall_s": perf_counter() - begin,
                         "process_peak_rss_bytes": ru.ru_maxrss * (1 if platform.system() == "Darwin" else 1024)}}
    atomic_json(args.out / "run.json", report)
    np.savez_compressed(args.out / "white.npz", **white)


if __name__ == "__main__":
    main()
