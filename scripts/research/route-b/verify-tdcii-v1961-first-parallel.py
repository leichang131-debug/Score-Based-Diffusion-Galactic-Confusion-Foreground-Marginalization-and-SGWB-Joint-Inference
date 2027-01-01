"""Offline closeout of the v1.9.6.1 development batch. No bank, RNG or sampling."""
import gzip
import hashlib
import json
import math
import subprocess
import sys
from fractions import Fraction
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

CFG = Path("configs/research/route-b/v1961-first-parallel")
RES = Path("results/research/route-b")
OUT = RES/"v1961-first-parallel"
SRC = Path("scripts/research/route-b")
PINS = {
    "": "b2ffc5da75282a5159bb07630c415288c6d16d4510ef8c5ae66d4d126fa2ae30",
    "moments": "e6cf95a2dc62f98ad21b11235e3fa7f9dee95e34dd3d9afe5ae32bfc35e364d1",
    "d2": "905cf460a6cf8ec5cd920cc14d4ec52f645999d1d64f7a0daa82cff99681b562",
    "tail": "4a48c43b168e1bd2f0aea33c05da7f9b5bed042002c6741ab8dd2da55db0222e",
    "cache": "2df8b659cc252fe1fa2e25f12e069ed101762271e4b491c9ed16a48de69fb3b6",
}


def load(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as h:
            return json.load(h)
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def bind():
    for scope, pin in PINS.items():
        path = CFG/scope/"protocol.json"
        assert sha(path) == pin, scope
        key = {"moments": "pins", "tail": "pinned"}.get(scope, "inputs_sha256")
        for name, expected in load(path)[key].items():
            assert sha(Path(name)) == expected, name
    return load(CFG/"protocol.json")


def rerun(name, path):
    cmd = [sys.executable, "-B", str(SRC/f"verify-tdcii-v1961-{name}.py"), str(path)]
    return json.loads(subprocess.check_output(cmd))


def tail():
    folder = OUT/"tail"
    rec = load(folder/"decision.json")
    assert rec["protocol_sha256"] == PINS["tail"] and rec["passed"]
    assert not any(rec[k] for k in ("physical_certification", "formal_sample_size_issued",
                                    "may_open_development_b", "all_cost_upper_certified"))
    for base, group in [(SRC, "code"), (folder, "outputs")]:
        for name, expected in rec[group].items():
            assert sha(base/name) == expected, name
    repeat = load(folder/"repeat.json")
    assert repeat["code"] == rec["code"] and repeat["physical_draws"] == 0
    assert repeat["output_sha256"] == {k:v for k,v in rec["outputs"].items() if k.endswith(".gz")}
    a, b = [load(folder/(name+".json.gz")) for name in ("endpoints", "inverse-cdf")]
    assert len(a) == len(b) == 13
    n = 4194304
    ranks = []
    for m in (3822, 3744):
        x = Fraction(n, 40*m)
        assert x >= 24
        ranks.append([math.ceil(x), n-math.floor(x)])
    assert ranks == rec["ranks_one_based"]
    total = [0]*4
    count = 0
    axes = list(product(range(24), (0, 1)))+[(None, None)]
    expected = [[w, law, j, q] for w in ("five-scattered", "f16-0", "f395-0")
                for law in "GP" for j, q in axes]
    for i, (row, chk) in enumerate(zip(a, b, strict=True)):
        assert row["layer"] == i == chk["layer"] and row["rows"] == n
        assert [e[0] for e in row["endpoints"]] == expected
        want = []
        for (key, (p, amp, events, centers)), profile in zip(row["endpoints"], row["events"], strict=True):
            assert len(profile) == 16 and sum(profile)==events and sum(x>0 for x in profile)==centers
            assert all(0 <= x <= 64 for x in profile) and 0 <= p[0] <= p[1] <= 1024
            ok = [events>=40, centers>=12, (p[1]-p[0])*(200 if key[3]==0 else 2000) <= 2048]
            total = [x+y for x, y in zip(total, ok+[all(ok)], strict=True)]
            want.extend(ranks[0])
            if key[3] is None:
                assert amp is None
            else:
                assert 0 <= amp[0] <= amp[1] and math.isfinite(amp[1])
                want.extend(ranks[1])
        for r, (left, right) in zip(want, chk["empirical_rank_brackets"], strict=True):
            assert 0 <= left < r <= right <= n
            count += 1
    assert count == rec["bracket_checks"] == 15132 and rec["disagreements"] == 0
    assert rec["restart_exact_first_layer"] and len(rec["tests"]["rejected"]) == 12
    assert total == [18, 810, 227, 0]
    return dict(engineering=True, synthetic_rows=len(a)*n, verified_brackets=count,
                probability_cells_passing_all_three=total[3], physical_budget_issued=False)


def audit():
    if not __debug__:
        raise RuntimeError("Keep Python assertions enabled")
    cfg = bind()
    old = load(RES/"v196-first-parallel/closeout.json")
    baseline = load(RES/"v195-step065a-a800-handoff/final/numerical-handoff.json")
    assert baseline["numerical_handoff_issued"] and baseline["counts"]["failed"]==3
    assert not baseline["held"]["original_sha256_gate_passed"]
    cover = baseline["coverage"]
    assert (cover["terminal_centers_all_components_valid"], cover["joint_directions_in_budget"],
            cover["terminal_model_intervals_in_budget"]) == (52, 312, 1248)
    records = {key: load(OUT/key/"decision.json") for key in PINS if key}
    assert all(records[s]["restrictions"]==cfg["restrictions"] for s in ("tail","moments","cache"))
    mom = rerun("moments", OUT/"moments")
    for name, value in records["moments"].items():
        if name not in ("verification_wall_s", "verification_cpu_s"):
            assert mom[name]==value
    assert mom["passed"] and mom["strength_selected"] is None and not mom["new_064_signed"]
    d = rerun("d2-round6", OUT/"d2")
    assert d == load(OUT/"d2/independent-audit.json")
    assert d["audit_passed"] and d["gram_branches"]==816 and d["engineering_steps"]==144
    assert d["shadow_updates"]==1296 and d["shadow_eligible"]==["C","D"]
    dev = d["development"]
    assert dev["updates"] == 12960 and dev["peak_fraction"] <= .25
    assert set(dev["tests"]) == set("ABCD") and all(v["failed"] for v in dev["tests"].values())
    assert not d["confirmation_opened"] and d["locked"] is None
    assert records["d2"]["held"] == load(CFG/"d2/protocol.json")["held"]
    with TemporaryDirectory() as tmp:
        fp = Path(tmp)/"audit.json"
        cmd = [sys.executable, "-B", str(SRC/"verify-tdcii-v1961-c6.py"), "--protocol",
               str(CFG/"cache/protocol.json"), "--evidence", str(OUT/"cache"), "--out", str(fp)]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        cache = load(fp)
    assert cache == records["cache"] and cache["stress_passed"]
    h = cache["history"]
    assert h["stencils"]==576 and h["number_over_limit"]==1
    assert h["candidate_budget"]>.01 and not cache["historical_curvature_passed"]
    assert not cache["full_panel_eligible"] and not cache["fresh_full_panel_started"]
    # These four evidence types are independent. E and C6 are not D3 predicates.
    gates = dict(old["d3"])
    assert list(gates) == cfg["d3_requires_all"]
    gates["full_065a_3_and_4_signed"] = baseline["numerical_handoff_issued"]
    # This batch has no selected arm and no independent confirmation receipt.
    gates["independent_synthetic_candidate_confirmed"] = False
    assert list(gates.values()) == [True, False, False, False]
    return dict(schema="v1961-first-parallel-audit-v1", base=cfg["base"],
                protocols={k or "parent": v for k,v in PINS.items()},
                receipts={k: sha(OUT/k/"decision.json") for k in records},
                numerical_handoff_retained=True, historical_sha256_passed=False,
                M1_M2=dict(qp_checks=mom["qp_verified"], regression_cases=mom["model_strength_cases"],
                           decimal_checks=mom["decimal_checks"], strength_selected=None),
                D2=dict(gram_branches=d["gram_branches"], development_updates=dev["updates"],
                        failed={k:v["failed"] for k,v in dev["tests"].items()},
                        locked=d["locked"], confirmation_opened=d["confirmation_opened"]),
                E1=tail(), C6_2a=dict(stress_passed=True, history_passed=False,
                        direct_budget=h["candidate_budget"], centered_diagnostic=h["centered_diagnostic_budget"],
                        fresh_panel=False, production_admitted=False),
                d3=gates, may_start_d3=all(gates.values()), restrictions=cfg["restrictions"])


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
