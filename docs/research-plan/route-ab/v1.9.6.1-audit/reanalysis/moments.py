"""Recompute projected cumulants of the four opened development controls."""
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.special import expit, softmax

from tdcii_v193_step065a_full_contraction_vector import matmul

OUT = Path(__file__).resolve().parent
ROOT = Path("results/research/route-b")
D = ROOT / "v196-first-parallel/capacity"
CONTROLS = ["a-010", "a-012", "a-013", "a-040"]
MODELS = {
    "B-2612930742": "271a1430885b7c666bd04d012b365be01bc8cdfe56b053ed75b9e384b9372879",
    "B-2612930743": "7c4261469f6f81b21ef0ab42d3d8aea3b7c5988e34f3f09071043126bd7558b1",
    "B_noDSM-2612930742": "d18876cfc0d3e48c3a395dcecc1ba8bc29f35d655fff17d42586c2b59affbf71",
    "B_noDSM-2612930743": "aca9e0c4ff1b1d2ced0623f11690c1bcb541a63fb8beb11955dd495b2afba02a",
    "E_group-2612930742": "151eeb82aba592b0ee51869b2fe9f0439440b0a205de4f63767212e14dabe1d1",
    "E_group-2612930743": "ec38d379ab009079aa513a1803c4727cba9a7af91ae05df06840ff201f638bc9",
}


def check(path, pin):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != pin:
            raise ValueError(f"Wrong input digest for {path}")


def read(path, pin):
    check(path, pin)
    return json.loads(path.read_bytes())


def load(path, pin):
    check(path, pin)
    return np.load(path, allow_pickle=False)


def operator(bank, protocol, center, record):
    receipt = record["label_receipt"]
    info = receipt["projection_report"]
    loc = bank / "charts" / center / "A/chart"
    inv = bank / "whitening" / center / "A/combined/inverse"
    chart = read(loc / "chart.json", info["chart_sha256"])
    assert chart["bank_manifest_sha256"] == protocol["bank_manifest_sha256"]
    inverse = read(inv / "receipt.json", info["inverse_sha256"])
    assert inverse["chart_sha256"] == info["chart_sha256"]
    assert inverse["factor_sha256"] == info["factor_sha256"]
    with load(D / f"{center}-labels.npz", receipt["npz_sha256"]) as arr:
        assert arr["passed"].all()
        label, gram = arr["label"], arr["gram"]

    def field(name):
        return load(loc / (name + ".npy"), chart["array_sha256"][name])

    def limb(name):
        filename = f"inverse-{name}.npy"
        return load(inv / filename, inverse["outputs"][filename])

    axes = field("axes")
    probes = np.vstack([axes, field("probes")])
    assert axes.shape == (256, 4740) and probes.shape == (280, 4740)
    assert np.max(abs(np.linalg.norm(probes, axis=1) - 1)) < protocol["total_relative"]
    pull = (matmul(probes, limb("hi")) + matmul(probes, limb("lo"))) / field("scale")
    band = record["trace_bands"][-1]
    assert band["trace_relative_tolerance"] is None
    witness, = band["strict_witnesses"]
    models = {"QP": (np.array(witness["m"]), witness["pi_group0"])}
    assert sorted(chart["model_names"]) == sorted(MODELS)
    masses = field("masses")
    for k, name in enumerate(chart["model_names"]):
        path = ROOT / "v193-step064" / f"model-f395-0-{name}.npz"
        with load(path, MODELS[name]) as ck:
            assert ck["lam"] == .5 and ck["delta_cap"] == .97
            q = 2 * (np.array(chart["theta"]) - ck["bounds"][:, 0]) / np.ptp(ck["bounds"], axis=1) - 1
            h = np.tanh(q @ ck["hidden_in"] + ck["hidden_bias"]) @ ck["hidden_out"] + ck["output_bias"]
        prob = softmax(h[:2])
        m = np.repeat(prob, 128) * np.nextafter(.97, 0.)**4 * expit(h[2:])
        assert np.max(abs(m - masses[k])) < 1e-12
        models[name] = m, prob[0]
    return dict(A=pull, b=label, G=gram, U=probes @ axes.T, weights=field("weights"),
                models=models, p4=np.zeros(len(probes)), p6=np.zeros(len(probes)))


def phase_sums(folder, roster, files, sets):
    seen = np.zeros(len(roster), bool)
    for i, info in enumerate(files):
        with load(folder / info["file"], info["sha256"]) as batch:
            rows, idx = batch["source_rows"], batch["columns"]
            C, S = batch["cosine"], batch["sine"]
            assert rows.min() >= 0 and rows.max() < len(roster)
            assert np.array_equal(roster[rows], batch["source_ids"])
            assert not seen[rows].any() and len(np.unique(rows)) == len(rows)
            seen[rows] = True
        for store in sets.values():
            op = np.ascontiguousarray(store["A"][:, idx].T)
            v = .5 * store["weights"][info["band_index"]] * (matmul(C, op)**2 + matmul(S, op)**2)
            store["p4"] += 1.5 * (v**2).sum(0)
            store["p6"] += 10 * (v**2 * v).sum(0)
        if (i + 1) % 180 == 0:
            print("batches", i + 1, flush=True)
    assert seen.all()


def report(sets, tol):
    rows, summary = [], {}
    for center, s in sets.items():
        b, p4, p6, U, G = (s[k] for k in ("b", "p4", "p6", "U", "G"))
        gap = float(np.max(abs(p4[:256] - b) / b))
        print(center, "maximum K4 relative discrepancy", gap, flush=True)
        assert gap < tol and np.all(p6 <= 10 * (p4 / 1.5)**1.5 * (1 + tol))
        stats = summary[center] = {"K4_check": gap, "models": {}}
        for model, (m, pi) in s["models"].items():
            q4 = U**4 @ m
            q6 = U**6 @ (8 * m * np.sqrt(m / np.repeat([pi, 1 - pi], 128)))
            outrow = {"full_K4_squared_difference": float(m @ G @ m - 2 * b @ m)}
            for tag, sl in (("axes", slice(0, 256)), ("probes", slice(256, None))):
                p4s, q4s, p6s, q6s = (x[sl] for x in (p4, q4, p6, q6))
                r6 = (q6s - p6s) @ (q6s - p6s) / (p6s @ p6s)
                r4 = (q4s - p4s) @ (q4s - p4s) / (p4s @ p4s)
                outrow[tag] = {
                    "k6_above_physical": int(sum(q6s > p6s)),
                    "k6_over_2x_physical": int(sum(q6s > 2 * p6s)),
                    "k6_over_2x_theory_upper": int(sum(q6s > 20 * (p4s / 1.5)**1.5)),
                    "k6_squared_error_over_D": float(r6), "k4_squared_error_over_D": float(r4),
                    "physical_k6_range": [float(p6s.min()), float(p6s.max())],
                    "k6_max_absolute_error": float(abs(q6s - p6s).max()),
                }
                for idx, vals in enumerate(zip(p4s, q4s, p6s, q6s)):
                    rows.append([center, tag, idx, model, *vals])
            stats["models"][model] = outrow
    assert len(rows) == 4 * 280 * 7
    with (OUT / "moments.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["center", "set", "zero_based_index", "candidate", "physical_minus_k4",
                         "candidate_minus_k4", "physical_k6", "candidate_k6"])
        writer.writerows(rows)
    (OUT / "moments.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to retain input and coverage checks")
    bank = Path(os.environ["BANK_ROOT"])
    protocol = read(D / "protocol.json", "fe54bd2a471d9257e308bc82fe7d87d4acd4adc47d3632fafe06a991df175e78")
    folder = bank / "primary"
    book = read(folder / "source-bank.json", protocol["bank_manifest_sha256"])
    roster = load(folder / book["source_ids_file"]["file"], book["source_ids_file"]["sha256"])
    assert len(roster) == 218547 and len(book["coefficient_files"]) == 720
    cases = read(D / "reachability.json", "a4083f386b6c223f0d179a9788847e19acc90e08d231ab03f3ec2e793d00bb69")["controls"]
    assert sorted(cases) == CONTROLS
    sets = {c: operator(bank, protocol, c, cases[c]) for c in CONTROLS}
    phase_sums(folder, roster, book["coefficient_files"], sets)
    report(sets, protocol["total_relative"])


if __name__ == "__main__":
    main()
