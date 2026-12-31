"""Read-only diagnostic of the rebuilt-chart, development-A numerical handoff.

Run with Python 3.11+ from anywhere. Prints deterministic JSON to stdout.
Only reads the 3 pinned repository artefacts. No extra observations or fitting.
"""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[4] / "results/research/route-b"
FINAL = ROOT / "v195-step065a-a800-handoff/final"
ARCHIVE = FINAL / "evidence.tar.gz"
HANDOFF = FINAL / "numerical-handoff.json"
REGISTRY = ROOT / "v193-step065a/development-a-registry.json"
PINS = {
    HANDOFF: "8229c26f323e2a144ae5627f3095c55461ef9ebb7f5b7eaf0f51e475ba25cde6",
    ARCHIVE: "d66623910a4c6f3ac1a30f72e8d3f219302c61a6479213014773252f283c4975",
    REGISTRY: "94deb9c19081e4b340923ab21d2e3682c6f80209255567d6e0685d2a599f8608",
}
SEEDS = ("2612930742", "2612930743")
METHODS = ("B", "B_noDSM", "E_group")
ARMS = tuple(f"{m}-{s}" for m in METHODS for s in SEEDS)
FAMILIES = ("diagonal", "mixed", "direction", "full")
PER_AXIS = Fraction(97, 100) ** 4  # 2 lambda = 1, group probabilities sum to 1


def check(test, label):
    if not test:
        raise ValueError(label)


def sign(interval):
    lo, hi = interval
    check(lo <= hi, "inverted interval")
    return "positive" if lo > 0 else "negative" if hi < 0 else "unresolved"


def read_archive():
    """Use compact certified text only. No extraction to disk or binary replay."""
    files = {}
    with tarfile.open(ARCHIVE, "r|gz") as stream:
        for item in stream:
            if not item.isfile() or not item.name.startswith("status/production/"):
                continue
            _, _, worker, center, *name = item.name.split("/")
            key = "/".join(name)
            if key not in {"receipt.json", "coordinates/coordinates.json",
                           "contraction/model-geometry.json"}:
                continue
            check(worker == f"worker-{int(center[2:]) % 2}", "unexpected worker")
            check((center, key) not in files, "duplicate file")
            files[center, key] = stream.extractfile(item).read()
    check(len(files) == 52 * 3, "compact files missing")
    return files


def main():
    for path, digest in PINS.items():
        check(sha256(path.read_bytes()).hexdigest() == digest, path.name)
    hand = json.loads(HANDOFF.read_bytes())
    registry = json.loads(REGISTRY.read_bytes())
    check(hand["numerical_handoff_issued"] and not hand["formal_streams_opened"]
          and registry["stream"] == "development_a", "scope")
    rows = hand["model_endpoints"]
    centers = [f"a-{i:03d}" for i in range(52)]
    check(sorted(rows) == [x["id"] for x in registry["centers"]] == centers, "roster")
    layers = {}
    signs = Counter()
    files = read_archive()
    delta, ray, capacity = {}, {}, {}
    for entry in registry["centers"]:
        c = entry["id"]
        layers.setdefault(entry["layer"], []).append(c)
        raw = files[c, "receipt.json"]
        check(sha256(raw).hexdigest() == rows[c]["terminal_sha256"]
              and json.loads(raw)["theta_sha256"] == entry["theta_sha256"], c)
        coords = json.loads(files[c, "coordinates/coordinates.json"])
        h = coords["all_source_double_trace"]
        hlo, hhi = map(Fraction, h["positive_minus_fourth_double_trace_direct_interval"])
        check(coords["center"] == c and h["passed"] and 0 < hlo <= hhi, c)
        capacity[c] = {"trace_mid": float((hlo + hhi) / 2),
                       "necessary_rank_per_group": int(hlo // PER_AXIS + 1)}
        geometry = json.loads(files[c, "contraction/model-geometry.json"])
        model = rows[c]["model_intervals"]
        check(geometry["passed"] and set(geometry["rows"]) == set(model) == set(ARMS), c)
        for arm in ARMS:
            check(set(model[arm]) == set(FAMILIES), arm)
            for family, endpoint in model[arm].items():
                interval = tuple(map(Fraction, endpoint["interval"]))
                key = c, arm, family
                check(sign(interval) == endpoint["supplemental_sign"] != "unresolved", key)
                signs[sign(interval)] += 1
                delta[key] = interval
                # delta = Q - 2 C. The unconstrained optimum is C/Q.
                g = geometry["rows"][arm][family]
                q = Fraction(g["low"]), Fraction(g["high"])
                check(0 < q[0] <= q[1], key)
                scales = [(1 - d / n) / 2 for d in interval for n in q]
                ray[key] = min(scales), max(scales)
    check(len(layers) == 13 and all(len(v) == 4 for v in layers.values()), "strata")
    check(signs == hand["recomputed_model_signs"], "sign ledger")

    def summary(group, arm):
        def wins(c, f):
            return sign(delta[c, arm, f]) == "negative"
        means = {f: sum(sum(delta[c, arm, f]) for c in group) / (2 * len(group))
                 for f in FAMILIES}
        return {
            "better_than_D_counts": {f: sum(wins(c, f) for c in group) for f in FAMILIES},
            "all_four_better": sum(all(wins(c, f) for f in FAMILIES) for c in group),
            "direction_better_full_worse": sum(wins(c, "direction") and not wins(c, "full")
                                               for c in group),
            "mean_delta_mid": {f: float(value) for f, value in means.items()},
            "positive_full_ids": [c for c in group if not wins(c, "full")],
        }

    result = {
        "scope": "Development A only. Numerical intervals, not sampling uncertainty. "
                 "Negative is smaller squared fourth-order error than dense Gaussian D. "
                 "No posterior or independent gain inference.",
        "inputs": {str(p.relative_to(ROOT)): v for p, v in PINS.items()},
        "original_failures_retained": [c for c in centers if not rows[c]["original_pass"]],
        "counts": dict(signs),
        "trace_limit_at_rank_128": float(128 * PER_AXIS),
        "trace_limit_exceeded": {c: h for c, h in capacity.items()
                                 if h["necessary_rank_per_group"] > 128},
        "overall": {a: summary(centers, a) for a in ARMS},
        "by_stratum": {layer: {"ids": group, "arms": {a: summary(group, a) for a in ARMS}}
                       for layer, group in layers.items()},
        "seeds": {},
    }
    for s in SEEDS:
        b = f"B-{s}"
        comparisons = {}
        for m in METHODS[1:]:
            pairs = Counter()
            for c in centers:
                lo, hi = delta[c, b, "full"]
                x, y = delta[c, f"{m}-{s}", "full"]
                pairs[sign((lo - y, hi - x))] += 1
            comparisons[f"B_minus_{m}_full"] = dict(pairs)
        comparisons["different_sign_across_methods"] = sum(
            len({sign(delta[c, f"{m}-{s}", f]) for m in METHODS}) > 1
            for c in centers for f in FAMILIES)
        comparisons["B_optimal_scalar_mid_full"] = {
            c: float(sum(ray[c, b, "full"]) / 2) for c in centers}
        comparisons["B_disjoint_full_and_direction_optima"] = sum(
            max(ray[c, b, f][0] for f in ("full", "direction"))
            > min(ray[c, b, f][1] for f in ("full", "direction"))
            for c in centers)
        result["seeds"][s] = comparisons
    result["B_full_sign_disagreement"] = [
        c for c in centers if len({sign(delta[c, f"B-{s}", "full"]) for s in SEEDS}) > 1]
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
