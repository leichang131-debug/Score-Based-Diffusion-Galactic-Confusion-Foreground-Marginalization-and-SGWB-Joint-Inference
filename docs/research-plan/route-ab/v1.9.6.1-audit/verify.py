"""Read-only release audit by default. --emit-dir writes to an external build directory."""
import argparse
import csv
from decimal import Decimal
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import subprocess
import sys

from pypdf import PdfReader
import pypdfium2 as pdfium

HERE = Path(__file__).resolve().parent
PLAN = HERE.parent
ROOT = HERE.parents[3]
STUDY = ROOT / "results/research/route-b/v196-first-parallel"
DATA = HERE / "reanalysis"
BASE = "407a54d23e4e0d06a72089d62174437271fd7a73"
NAME = "route-ab-implementation-plan-v1.9.6.1"
CHECKS = PLAN / "v1.9.6.1-verification.json"
FILES = HERE / "SHA256SUMS"
SOURCE = PLAN / (NAME + ".tex")
BOOK = PLAN / (NAME + ".pdf")
ORIGIN = ("https://github.com/leichang131-debug/Score-Based-Diffusion-Galactic-Confusion-"
          "Foreground-Marginalization-and-SGWB-Joint-Inference/blob/" + BASE + "/")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def table(name):
    with (DATA / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def original(relative):
    return subprocess.check_output(["git", "show", BASE + ":" + str(relative)], cwd=ROOT)


def integrity():
    rec = read(DATA / "replay.json")
    pins = STUDY / "publication-sha256.json"
    check(rec["baseline"] == BASE and digest(pins) == rec["publication_sha256"], "baseline")
    files = read(pins)["files_sha256"]
    historical = set(rec["original_reports_read_at_baseline"])
    check(len(files) == 65 and len(historical) == 3 and historical <= set(files), "release scope")
    for name, fingerprint in files.items():
        current = sha256(original(name)).hexdigest() if name in historical else digest(ROOT / name)
        check(current == fingerprint, name)
    for suffix in ("tex", "pdf"):
        parent = PLAN / ("route-ab-implementation-plan-v1.9.6." + suffix)
        check(digest(parent) == sha256(original(parent.relative_to(ROOT))).hexdigest(), parent)
    for key, expected in (("script_sha256", 6), ("replayed_outputs_sha256_csv_lf", 14)):
        check(len(rec[key]) == expected, key)
        for name, fingerprint in rec[key].items():
            check(digest(DATA / name) == fingerprint, name)
    check(len(rec["bytewise_replays"]) == 4, "receipt count")
    for name, details in rec["bytewise_replays"].items():
        check(digest(DATA / name) == details["sha256"] == digest(ROOT / details["source"]), name)
    state = read(STUDY / "closeout.json")
    check(len(state["d3"]) == 4 and sum(state["d3"].values()) == 1 and
          state["d3"]["full_065a_3_and_4_signed"] and state["cache_same_chart_repair"], "D3")
    for name in ("may_start_d3", "c6_2a_admitted", "physical_tail_cost_upper_certified",
                 "development_b_admitted"):
        check(state[name] is False, name)
    check(state["held"] == rec["held"] and rec["formal_acceptances_added"] == 0, "status")
    check(state["basis_scope"]["archived_centres"] == 52, "numerical scope")
    return rec, state


def recount(rec):
    bounds = table("bounds.csv")
    totals = read(DATA / "bounds.json")["totals"]
    src = rec["source_replay"]
    controls = set(src["controls"])
    check(controls == {"a-010", "a-012", "a-013", "a-040"}, "opened controls")
    check(len(bounds) == 1024 and {(r["center"], int(r["axis"])) for r in bounds} ==
          {(c, i) for c in controls for i in range(256)}, "axis denominator")
    for name, value in totals.items():
        check(sum(int(r[name]) for r in bounds) == value, name)
    for key, n in rec["interval_exclusions"].items():
        check(totals[key] == n, key)
    qp = (DATA / "qp-replay.txt").read_text().splitlines()
    check(len(qp) == 20 and sum("infeasible ok" in x for x in qp) == 3, "QP replay")
    moments = table("moments.csv")
    stats = read(DATA / "moments.json")
    check(len(moments) == src["rows"] == 7840, "moment rows")
    expected = {(c, m, tag, i) for c in controls for m in stats[c]["models"]
                for tag, length in (("axes", 256), ("probes", 24)) for i in range(length)}
    check({(r["center"], r["candidate"], r["set"], int(r["zero_based_index"]))
           for r in moments} == expected and len(expected) == len(moments), "moment denominator")
    check(max(stats[c]["K4_check"] for c in controls) == src["maximum_K4_relative_discrepancy"]
          < 8.36e-13, "labels")
    axes = [r for r in moments if r["candidate"] == "QP" and r["set"] == "axes"]
    for factor, count in ((1, 1020), (2, 486)):
        check(sum(float(r["candidate_k6"]) > factor*float(r["physical_k6"]) for r in axes)
              == count, "sixth-order projection count")
    replay = read(DATA / "r5-verified.json")["development"]
    check(sum(replay["episodes"].values()) == 90 and replay["updates"] == 10800, "round 5")
    check(replay["guard_violations_by_arm"]["uniform"]["coherent_ratio"] == 7, "guard")
    return dict(bounds=totals, source_replay=src, original_qp_rows=len(qp),
                archived_r5_updates=replay["updates"], r6_updates_run=0)


def costs():
    for cmd in (["icc_report.py"], ["budget.py", "--check"]):
        subprocess.run([sys.executable, "-B", *cmd], cwd=HERE, check=True)
    icc = read(HERE / "icc-report-check.json")
    ledger = read(STUDY / "tail/cost-review.json")
    rows = table("icc.csv")
    data = {(int(r["centres_per_layer"]), int(r["repeats"])): r for r in rows}
    check(len(data) == len(rows) == 5, "ICC input grid")
    cells = 0
    for grid in ledger["conditional_13_layer_grid"]:
        row = data[grid["centers_per_layer"], grid["repeats"]]
        for item in grid["count_conditions"]:
            # Avoid losing two extremely rare cells by comparing log probabilities.
            log = Decimal(row["ICC=" + str(float(item["icc"]))]).log10()
            check(abs(float(log) - item["log10_joint_if_independent_layers"]) < 1e-8, row)
            cells += 1
        hours, = [48-x["remaining_cpu_hours"] for x in grid["fallback_and_cost"]
                  if x["fallback_assumption"] == .01]
        check(isclose(hours, float(row["cpu_hours_partial_at_fallback_1pct"])), "partial hours")
    check(icc["cells"] == cells == 20 and len(icc["negative_tests_rejected"]) == 5, "ICC tests")
    sen = read(DATA / "sensitivity.json")
    check(len(sen) == 5 and all(x["joint_n_minus_one"] < .8 <= x["joint_n"] and
          x["icc"] == .01 for x in sen), "count boundaries")
    b = read(HERE / "budget.json")
    sched = b["schedule"]
    check(all(sched[key] is None for key in ("physical_sample_size", "measured_90d_rate",
                                             "production_date")), "unmeasured values")
    needed = [sched["envelopes"][k]["integer_Q_quota"]
              for k in ("two_seed_90", "two_seed_90_1day_late")]
    check(needed == [524, 649] and b["cache"]["D_comparisons"] == 21450, "windows and pairs")
    return dict(icc_log10_cells=cells, icc_max_abs_log10_error_below=1e-8,
                negative_tests=icc["negative_tests_rejected"], sensitivity_boundaries=len(sen),
                c6_D_pairs=21450, scenario_min_proposals_per_second=needed)


def inspect_pdf(path):
    pdf = PdfReader(path)
    check(len(pdf.pages) == len(pdf.outline) == 18, "pages or outline")
    check([pdf.get_destination_page_number(x) for x in pdf.outline] == list(range(18)), "outline")
    links = {"internal": 0, "pinned_external": 0}
    unique = set()
    for page in pdf.pages:
        check(abs(float(page.mediabox.width)-595.28) < 1 and
              abs(float(page.mediabox.height)-841.89) < 1, "A4")
        for entry in page.get("/Annots", []):
            action = entry.get_object()["/A"]
            if action["/S"] == "/GoTo":
                check(action["/D"] in pdf.named_destinations, str(action))
                links["internal"] += 1
            else:
                uri = action["/URI"]
                check(uri.startswith(ORIGIN), uri)
                unique.add(uri[len(ORIGIN):])
                links["pinned_external"] += 1
    for name in unique:
        subprocess.run(["git", "cat-file", "-e", BASE + ":" + name], cwd=ROOT, check=True)
    check(links["internal"] >= 24 and len(unique) == 14, "navigation")
    texts = []
    with pdfium.PdfDocument(str(path)) as doc:
        for i in range(len(doc)):
            page = doc[i]
            text = "".join(page.get_textpage().get_text_range().split())
            check(len(text) > 300 and "v1.9.6.1" in text and "??" not in text, i + 1)
            texts.append(text)
            im = page.render(scale=1).to_pil().convert("L")
            x, y, x2, y2 = im.point(lambda n: 255 if n < 210 else 0).getbbox()
            check(min(x, y, im.width-x2, im.height-y2) >= 10, "outer edge " + str(i+1))
    for page, tags in {4: ["516", "384"], 8: ["12960"], 11: ["58.1086%", "4.2661%"],
                       12: ["1543", "47.62"], 14: ["510840"], 17: ["524", "649"]}.items():
        check(all(t in texts[page-1] for t in tags), "published numbers on page " + str(page))
    return dict(rendered_A4_pages=len(texts), bookmarks=len(pdf.outline),
                unique_baseline_files=len(unique), **links), texts


def check_build(directory, book):
    log = (directory / (NAME + ".log")).read_text(errors="replace")
    check("This is XeTeX" in log and "(18 pages)." in log, "build")
    for token in ("Warning", "Overfull", "Underfull", "Missing character", "\n!"):
        check(token not in log, token)
    if (directory / SOURCE.name).exists():
        check(digest(directory / SOURCE.name) == digest(SOURCE), "compiled source")
    check(inspect_pdf(directory / BOOK.name) == book, "rebuild content or navigation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit-dir", type=Path)
    parser.add_argument("--build-dir", type=Path)
    args = parser.parse_args()
    rec, state = integrity()
    book = inspect_pdf(BOOK)
    if args.build_dir:
        check_build(args.build_dir, book)
    result = dict(schema="tdcii-v1961-supplement-v1", baseline=BASE, original_files=65,
                  original_reports_at_baseline=rec["original_reports_read_at_baseline"],
                  pdf_sha256=digest(BOOK), source_sha256=digest(SOURCE), layout=book[0],
                  reproduction=recount(rec), statistics_and_budget=costs(),
                  d3=state["d3"], may_start_d3=False, c6_2a_admitted=False,
                  formal_acceptances_added=0, held=state["held"])
    files = [ROOT / "README.md", PLAN.parent / "README.md", PLAN / "README.md",
             STUDY / "README.md", STUDY / "tail/README.md", BOOK, SOURCE,
             PLAN / "v1.9.6.1-evidence.md", STUDY / "publication-sha256.json"]
    files += [p for p in HERE.rglob("*") if p.is_file() and
              p.suffix in (".md", ".py", ".json", ".txt", ".csv")]
    result["files_sha256"] = {str(p.relative_to(ROOT)): digest(p) for p in sorted(files)}
    payload = (json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()
    sums = {**result["files_sha256"], str(CHECKS.relative_to(ROOT)): sha256(payload).hexdigest()}
    manifest = "".join(f"{h}  {p}\n" for p, h in sorted(sums.items())).encode()
    if args.emit_dir:
        check(args.build_dir and not args.emit_dir.resolve().is_relative_to(ROOT), "external build")
        for path, content in ((CHECKS, payload), (FILES, manifest)):
            (args.emit_dir / path.name).write_bytes(content)
    else:
        check(CHECKS.read_bytes() == payload and FILES.read_bytes() == manifest, "release drift")
    print("Verified", book[0], "and", len(sums), "file hashes. D3 remains closed.")


if __name__ == "__main__":
    main()
