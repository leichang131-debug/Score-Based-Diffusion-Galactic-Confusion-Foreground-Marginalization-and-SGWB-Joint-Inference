"""Check R8 engineering admission and each accepted optimizer trial independently."""
import argparse
import gzip
import json
import math
from hashlib import file_digest
from pathlib import Path
import runpy
from statistics import mean, median

SCRIPTS = Path(__file__).resolve().parent
RESULTS = Path("results/research/route-b")
CFG = Path("configs/research/route-b/v1961-d2-round8")
ORIGINAL = runpy.run_path(str(SCRIPTS / "verify-tdcii-v1961-d2-round6.py"))
GUARDS = ORIGINAL["guards"]
DEVELOPMENT_ARMS = ("baseline", "uniform", "balanced", "reinit", "guarded", "joint")
UPDATE_ARMS = {"guarded", "joint"}
SCALES = (1.0, 0.5, 0.25, 0.0)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(p):
    raw = p.read_bytes()
    return json.loads(gzip.decompress(raw) if p.suffix == ".gz" else raw)


def require_close(a, b, reason):
    require(math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-13), reason)


def trace(d, expect_backtrack):
    GUARDS(d)
    b = d.get("backtrack")
    require((b is not None) == expect_backtrack, "Unexpected backtracking policy")
    if b is None:
        return d["added_gradient_fraction"]
    ref = b["reference"]
    GUARDS(b["reference_trace"])
    trials = b["trials"]
    require(1 <= len(trials) <= len(SCALES) and
            tuple(x["fraction"] for x in trials) == SCALES[:len(trials)], "Wrong trial sizes")
    for i, row in enumerate(trials):
        GUARDS(row["trace"])
        score = row["score"]
        require(all(math.isfinite(x) for x in (*score.values(), *ref.values()) if x is not None),
                "Nonfinite fit risk")
        if b["fit_null"]:
            accept = (score["null_max"] <= ref["null_max"] and
                      row["nonweak_model_ema_adam_exact"] is True)
        else:
            accept = (score["positive"] <= ref["positive"] and
                      score["negative"] <= ref["negative"] + max(.01 * ref["negative"], 1e-4))
        require(accept == row["accepted"] == (i == len(trials) - 1), "Incorrect trial acceptance")
    chosen = trials[-1]
    require(b["selected"] == chosen["fraction"] and
            {k: v for k, v in d.items() if k != "backtrack"} == chosen["trace"], "Accepted trace mismatch")
    require(b["selected"] != 0 or
            (b["selected_sha256"] == b["reference_sha256"] and chosen["score"] == ref),
            "Fallback state mismatch")
    return max(d["added_gradient_fraction"], b["reference_trace"]["added_gradient_fraction"],
               *(x["trace"]["added_gradient_fraction"] for x in trials))


def run_trace(r, arm):
    rows = r["guard_and_axis_block_trace"]
    require(r["guards_passed"] and r["updates"] == 24 and
            [x["update"] for x in rows] == list(range(1, 25)), "Optimizer budget")
    for name, values in r["endpoint_rows"].items():
        if name not in ("excess", "undershoot", "weak_probe", "tensor", "probe",
                        "zero_trace", "zero_probe", "zero_tensor", "strong_null_probe"):
            continue
        require(len(values) == 4, "Missing readout")
        combine = max if name.startswith(("zero", "strong")) else mean
        require_close(combine(values), r[name], "Endpoint reduction")
    init = r["initialization"]
    require((init is not None) == (arm in {"reinit", "joint"}), "Wrong initializer")
    if init is not None and "use_original" not in init:
        require(init["kkt_relative"] <= 1e-10 and init["fit_H"] < 1e-5 and
                init["minimum_interior_mass"] >= 1e-10, "Invalid initializer")
    return max(trace(row, arm in UPDATE_ARMS) for row in rows)


def audit(folder):
    spec = read(CFG / "d2/protocol.json")
    decision = read(folder / "decision.json")
    gram = read(folder / "gram.json")
    r7 = runpy.run_path(str(SCRIPTS / "verify-tdcii-v1961-d2-r7-engineering.py"))
    gram_summary = r7["verify_gram"](folder)
    init = gram["initialization"]
    require(len(init["rows"]) == 8 and all(row["passed"] for row in init["rows"]) ==
            init["passed"] and init["rejected_cross_pair"], "Initializer controls")
    require(gram["passed"] == decision["gram_passed"] and
            init["passed"] == decision["initializer_passed"], "Gram decisions")
    if not (gram["passed"] and init["passed"]):
        require(not decision["development_opened"], "Opened with failing Gram")
        return dict(gram_passed=gram["passed"], initializer_passed=init["passed"],
                    engineering_passed=False, eligible=[])
    eng = read(folder / "engineering.json")
    groups = eng["panels"]
    require(list(groups) == ["mixed", "strong"] and
            groups["mixed"]["panel"] != groups["strong"]["panel"], "Engineering panel roster")
    recovery = eng["fresh_process_recovery"]
    require(eng["checkpoint_step"] == 11 and
            set(map(tuple, eng["negative_tests"])) ==
            {(g, a, f) for g in groups for a in DEVELOPMENT_ARMS for f in ("arm", "key")} and
            len(eng["negative_tests"]) == 24, "Wrong restart negative controls")
    expected_cases = {"R6": "strong-004-00", "R7": "strong-001-00"}
    archive = eng["archived_strong"]
    require({k: r["episode_id"] for k,r in archive.items()} == expected_cases, "Missing historical cases")
    null = {}
    for label, result in archive.items():
        base = result["arms"]["baseline"]["strong_null_probe"]
        allowed = max(.01 * base, 1e-9)
        null[label] = {arm: dict(excess=r["strong_null_probe"] - base - allowed,
                                 passed=r["strong_null_probe"] <= base + allowed)
                       for arm, r in result["arms"].items()}
    peak = 0.0
    for p in (*groups.values(), *archive.values()):
        require(tuple(p["arms"]) == DEVELOPMENT_ARMS, "Engineering arm roster")
        for arm, r in p["arms"].items():
            peak = max(peak, run_trace(r, arm))

    eligible, points = list(spec["priority"]), {}
    recovered = all(set(group) == set(DEVELOPMENT_ARMS) and all(group.values())
                    for group in recovery.values())
    require(set(recovery) == set(groups) and recovered == eng["passed"], "Exact recovery")
    if not recovered:
        require(not decision["development_opened"], "Opened with failing recovery")
        return dict(gram_passed=True, initializer_passed=True, engineering_passed=False,
                    eligible=[], archive_null_results=null)
    data = read(folder / "shadow.json.gz")
    previous_weak = read(RESULTS / "v194-step065a-d2-round3/weak-development.json")["families"]
    previous_strong = read(RESULTS / "v1961-first-parallel/d2/development.json.gz")["families"]
    originals = {x["episode_id"]:x for f in ("sparse_weak", "mixed_weak") for x in previous_weak[f]}
    originals.update({x["episode_id"]:x for x in previous_strong["strong"]})
    require(len(data) == len({r["panel"] for r in data}) == 84, "Incomplete shadow fixtures")
    for row in data:
        original = originals.pop(row["episode_id"])
        require(row["panel"] == original["paired_input_sha256"] and
                row["baseline"] == original["arms"]["baseline"]["terminal_sha256"], "Opened fixture changed")
        family = row["family"]
        states = {"step0", "step12"}
        if family != "strong":
            states.add("step0_1.5x_weak")
        require({t["state"] for t in row["cases"]} == states and
                len(row["cases"]) == len(states), "Wrong initial states")
        for t in row["cases"]:
            base = t["arms"]["baseline"]["after"]
            for arm, result in t["arms"].items():
                require(result["safe"], "Failed original engineering guard")
                trace(result["trace"], arm in UPDATE_ARMS)
                post = result["after"]
                gain = 24 * (base["excess"] - post["excess"]) / max(base["excess"], 1e-12)
                safe = all(post[k] - base[k] <= max(.01 * base[k], 1e-4)
                           for k in ("undershoot", "all_probe", "weak_probe", "full_tensor"))
                require_close(gain, result["gain"], "Shadow gain")
                require(safe == result["ni"], "Shadow noninferiority")
                points.setdefault((family, t["state"], arm), []).append((gain, safe))
    summary = read(folder / "shadow-summary.json")
    with (folder / "shadow.json.gz").open("rb") as stream:
        require(file_digest(stream, "sha256").hexdigest() == summary["trace"], "Shadow trace hash")
    require(not originals, "Missing archived fixtures")
    total = sum(map(len, points.values()))
    require(total == summary["expressed_updates"] == 1440, "Wrong shadow denominator")
    for r in summary["summary"]:
        key = (r["family"], r["state"], r["arm"])
        v = points.pop(key)
        require(len(v) == r["n"] == {"sparse_weak": 24, "mixed_weak": 48, "strong": 12}[key[0]],
                "Wrong shadow family denominator")
        m, f = median(x for x, _ in v), sum(x > 0 for x, _ in v) / len(v)
        fail = sum(not ok for _, ok in v)
        passed = m >= .01 and f >= .5 and fail == 0
        require_close(m, r["median"], "Shadow median")
        require(f == r["positive_fraction"] and fail == r["ni_failures"] and passed == r["passed"],
                "Recomputed shadow decision")
        if not passed and key[0] == "mixed_weak" and key[-1] in eligible:
            eligible.remove(key[-1])
    require(not points and eligible == summary["eligible"] and bool(eligible) ==
            summary["passed"] == decision["engineering_passed"], "Engineering gate")
    return dict(gram_passed=True, gram_cases=gram_summary, initializer_passed=True, engineering_passed=bool(eligible),
                eligible=eligible, recovered_cases=12, negative_controls=24,
                optimizer_updates=576, archived_shadow_cases=84, max_gradient_fraction=peak,
                archive_null_results=null)


def verify_supplement(folder):
    """Check the late separate-key replay without reopening any simulation streams."""
    import numpy as np

    def pin(path):
        with path.open("rb") as stream:
            return file_digest(stream, "sha256").hexdigest()

    data = read(folder / "engineering-supplement.json")
    prior = read(folder / "engineering.json")
    require(data["appendix_sha256"] == pin(CFG / "d2/engineering-supplement-protocol.json") and
            data["primary_runner_sha256"] == pin(SCRIPTS / "run-tdcii-v1961-d2-round8.py") and
            data["program_sha256"] ==
            pin(SCRIPTS / "verify-tdcii-v1961-d2-round8-distinct-engineering.py") and
            data["primary_execution_lock_sha256"] == pin(folder / "execution-lock.json") and
            data["primary_engineering_sha256"] == pin(folder / "engineering.json"), "Supplement source")
    streams = read(CFG / "d2/protocol.json")["streams"]
    seed = [streams["root"], streams["engineering"]]
    require(data["stream"] == seed and data["draw_indices"] == {"mixed": 0, "strong": 1}
            and data["checkpoint_step"] == 11, "Wrong supplemental seed rule")
    draws = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))
    groups = data["panels"]
    require(set(groups) == {"mixed", "strong"}, "Supplement panel roster")
    for group in ("mixed", "strong"):
        key = int(draws.integers(0, 2**63, dtype=np.int64))
        require(groups[group]["key"] == key and
                tuple(groups[group]["arms"]) == DEVELOPMENT_ARMS, "Wrong supplemental key or arm")
    require(groups["mixed"]["key"] == prior["panels"]["mixed"]["key"] and
            groups["mixed"]["panel"] == prior["panels"]["mixed"]["panel"] and
            groups["strong"]["key"] != prior["panels"]["strong"]["key"] and
            groups["strong"]["panel"] != prior["panels"]["strong"]["panel"], "Supplement pair overlap")
    top = 0.
    for label, group in groups.items():
        for arm, row in group["arms"].items():
            require(row["fresh_process_exact"] and row["fingerprints"] == row["fresh_process_fingerprints"]
                    and row["fingerprints"]["state"] == row["run"]["terminal_sha256"],
                    "Supplement restart mismatch")
            if label == "mixed":
                require(row["original_mixed_exact"] and row["run"] == prior["panels"][label]["arms"][arm],
                        "Mixed fingerprint changed")
            run_trace(row["run"], arm)
            top = max(top, row["maximum_static_coefficient"])
    require(top == data["maximum_static_coefficient"] and top <= .25 and data["passed"] and
            not data["failures"] and not data["new_development_opened"] and
            not data["new_confirmation_opened"] and data["new_physical_observations"] == 0,
            "Supplement guard or scope")
    expected = {(g, a, field) for g in groups for a in DEVELOPMENT_ARMS
                for field in ("arm", "key")}
    require(set(map(tuple, data["negative_tests"])) == expected and len(data["negative_tests"]) == 24,
            "Missing supplemental negative case")
    return dict(passed=True, panels=2, exact_resume=12, negative_rejections=24, static_max=top)


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("directory", type=Path)
    print(json.dumps(audit(cmd.parse_args().directory), allow_nan=False, indent=2))
