"""Independently reduce the archived D2 optimizer traces and historical null cases."""
import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import mean

PIN = "0b04ad434822615510b60dbab8bc8018246dbb67f9f54067ea59ef26217807b5"
ORIGINAL = Path("results/research/route-b")
RUNNER = Path("scripts/research/route-b/audit-tdcii-v1961-d2-r8-replay.py")


def verify(folder):
    from hashlib import sha256

    def load(path):
        data = path.read_bytes()
        return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)

    def equal(a, b, msg):
        if a != b:
            raise ValueError(msg)

    data_path = folder / "trajectories.json.gz"
    data = load(data_path)
    report = load(folder / "replay.json")
    equal(report["protocol_sha256"], PIN, "Replay freeze")
    equal(report["script_sha256"], sha256(RUNNER.read_bytes()).hexdigest(), "Replay source")
    equal(report["trajectories_sha256"], sha256(data_path.read_bytes()).hexdigest(),
          "Replay data")
    rounds = {
        6: load(ORIGINAL / "v1961-first-parallel/d2/development.json.gz")["families"],
        7: load(ORIGINAL / "v1961-d2-round7/d2/development.json.gz")["families"],
    }
    sparse = [row for rows in data["sparse"].values() for row in rows]
    original_sparse = {row["episode_id"]: row for row in rounds[7]["sparse_weak"]}
    equal({row["episode"] for row in sparse}, set(original_sparse), "Sparse denominator")
    equal(len(sparse), 24, "Sparse duplicate")
    endpoints = {}
    for arm in ("baseline", "D", "balanced"):
        values = []
        for row in sparse:
            old = original_sparse[row["episode"]]
            equal(row["input_sha256"], old["paired_input_sha256"], "Sparse pair")
            value = row["states"][arm]["24"]["ema"]["positive_risk"]
            if not math.isclose(value, old["arms"][arm]["excess"], abs_tol=1e-14):
                raise ValueError("Sparse terminal risk")
            values.append(value)
        endpoints[arm] = mean(values)
    equal(endpoints, report["sparse"]["endpoint_risks"], "Sparse terminal means")
    effect = 1 - endpoints["balanced"] / endpoints["baseline"]
    equal(effect, report["sparse"]["balanced_primary_effect"], "Sparse paired effect")

    strong = {}
    for row in data["strong"]:
        old, = (x for x in rounds[row["round"]]["strong"] if x["episode_id"] == row["episode"])
        equal(row["input_sha256"], old["paired_input_sha256"], "Strong pair")
        base = old["arms"]["baseline"]["strong_null_probe"]
        cand = old["arms"][row["components_candidate"]]["strong_null_probe"]
        margin = max(1e-9, 0.01 * base)
        excess = cand - base - margin
        equal(row["original_criterion"], dict(baseline=base, candidate=cand,
                                             allowed_margin=margin, excess=excess, passed=False),
              "Strong null result")
        components = row["terminal_component_change"]
        if excess <= 0 or not math.isclose(
            math.fsum(components["components"].values()), components["difference"],
            abs_tol=2e-15
        ):
            raise ValueError("Strong null decomposition")
        strong[row["episode"]] = excess
    equal(set(strong), {"strong-004-00", "strong-001-00"}, "Historical null roster")
    n = sum(row["matched_update_rows"] for row in sparse + data["strong"])
    equal(n, report["archived_adam_ema_updates"], "Historical replay count")
    return dict(archived_updates=n, sparse_units=len(sparse), balanced_improvement=effect,
                strong_excess=strong, new_stream_opened=False)


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("directory", type=Path)
    print(json.dumps(verify(cmd.parse_args().directory), indent=2, allow_nan=False))
