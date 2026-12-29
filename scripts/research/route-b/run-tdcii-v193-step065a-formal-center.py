#!/usr/bin/env python3
"""Recompute one registered development-A center on the rebuilt source bank."""

import argparse
from ctypes import c_double
from fractions import Fraction
from hashlib import file_digest
import json
import math
from pathlib import Path
import runpy
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter
from types import FunctionType, SimpleNamespace

import numpy as np

SCRIPTS = Path("scripts/research/route-b")
RECORDS = Path("results/research/route-b/v193-step065a-development-reference")
REFERENCE = Path("configs/research/route-b/v193-step065a/development-reference.json")
N = 4740
MIXED = N * (N - 1) // 2
SOURCES = 218547
BATCHES = 720
DIRECTIONS = 24
FAMILIES = ("full", "direction", "diagonal", "mixed")
LIMITS = {"total_relative": 1e-10, "whitening_relative": 2e-11,
          "source_relative_allocation": 4e-11, "arithmetic_relative_allocation": 4e-11}
FLAGS = {"original_sha256_gate_passed": False, "formal_52_started": False,
         "new_observation_draws": 0, "held_out_physical_confirmation_opened": False,
         "sealed_streams": ["development_b", "confirmation_a", "confirmation_b"],
         "legacy_sampling": {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True}}


def module(filename):
    return runpy.run_path(str(SCRIPTS / filename))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False, sort_keys=True)
        handle.write("\n")


def pure(record):
    """Remove run-specific diagnostics from deterministic proof comparisons."""
    if isinstance(record, dict):
        return {k: pure(v) for k, v in record.items()
                if k not in ("wall_seconds", "elapsed_seconds", "runner_sha256", "native",
                             "registration_sha256", "chart_sha256", "chart_receipt_sha256",
                             "factor_receipt_sha256", "inverse_receipt_sha256", "inputs_sha256")}
    if isinstance(record, list):
        return [pure(x) for x in record]
    return record


def statements(args):
    parent = read(REFERENCE)
    require(parent["thresholds"] == LIMITS and all(parent[k] == v for k, v in FLAGS.items()),
            "Numerical allocations or reserved-stream holds changed")
    inventory_file = RECORDS / "inventory-52-preflight.json"
    inventory = read(inventory_file)
    require(inventory["protocol_sha256"] == digest(REFERENCE)
            and inventory["registry_sha256"] == parent["pinned_predecessors"][
                "results/research/route-b/v193-step065a/development-a-registry.json"]
            and inventory["bank_manifest_sha256"] == parent["bank_manifest_sha256"]
            and len(inventory["jobs"]) == 52 and inventory["registered_support"]["pairs"] == 832,
            "Changed fixed inventory")
    jobs = {row["id"]: row for row in inventory["jobs"]}
    require(args.center in jobs and jobs[args.center]["ordinal"] == int(args.center[-3:]),
            "Center is outside development A")
    require(digest(args.bank / "source-bank.json") == parent["bank_manifest_sha256"]
            and digest(args.bank / "fine/receipt.json") == parent["fine_receipt_sha256"],
            "Changed source or fine Gram manifest")
    source, fine = read(args.bank / "source-bank.json"), read(args.bank / "fine/receipt.json")
    require(len(source["coefficient_files"]) == fine["batches"] == BATCHES
            and len(source["moments"]) == len(fine["bands"]) == 7
            and fine["sources"] == source["source_count"] == SOURCES
            and fine["bank_manifest_sha256"] == parent["bank_manifest_sha256"],
            "Incomplete bank, source cohort or seven-band Gram")
    return parent, source, fine, jobs[args.center], {
        "center": args.center, "bank": "A", "formal_plan_sha256": digest(args.plan),
        "parent_protocol_sha256": digest(REFERENCE), "source_bank_sha256": parent["bank_manifest_sha256"],
        "fine_gram_sha256": parent["fine_receipt_sha256"], "inventory_sha256": digest(inventory_file),
        "thresholds": LIMITS, **FLAGS,
    }


def verify_array(folder, filename, pin):
    path = folder / filename
    require(digest(path) == pin, f"Modified chart artifact {filename}")
    return np.load(path, mmap_mode="r", allow_pickle=False)


def factor_target(factor):
    return factor["targets"]["combined"]


def read_chart(root, control, identity, plan):
    chart = read(root / "chart/chart.json")
    factor = read(root / "factor/receipt.json")
    dominance = read(root / "dominance.json")
    inverse = read(root / "inverse/receipt.json")
    chart_pin, factor_pin = digest(root / "chart/chart.json"), digest(root / "factor/receipt.json")
    require(all((r["center"], r["bank"]) == (identity["center"], "A")
                and all(r[k] == v for k, v in FLAGS.items())
                for r in (chart, factor, inverse, dominance))
            and chart["dimension"] == factor["dimension"] == N
            and chart["model_names"] == plan["models"]
            and chart["bank_manifest_sha256"] == dominance["bank_manifest_sha256"] == identity["source_bank_sha256"]
            and chart["fine_gram_sha256"] == identity["fine_gram_sha256"]
            and factor["chart_receipt_sha256"] == inverse["chart_sha256"]
                == dominance["chart_receipt_sha256"] == chart_pin
            and inverse["factor_sha256"] == dominance["factor_receipt_sha256"] == factor_pin
            and inverse["target"] == "combined"
            and inverse["verified_against_two_limb_triangular_factor"]
            and factor["known_answer"]["passed"] and inverse["known_answer"]["passed"]
            and dominance["stationary_positive_definite"]["positive_definite"]
            and dominance["certified_foreground_upper_ratio_fine"] == 1.,
            "Unbound chart, covariance target, inverse or stationary positivity")
    if control:
        pin = read(RECORDS / "scale-clarification.json")["array_sha256"][identity["center"]]
        require(all(chart["array_sha256"][k] == v for k, v in pin.items()),
                "Cached control does not match the archived exact chart")
    arrays = {k: verify_array(root / "chart", f"{k}.npy", p)
              for k, p in chart["array_sha256"].items()}
    arrays.update({f"factor-{x}": verify_array(root / "factor/combined", f"factor-{x}.npy",
                      factor_target(factor)["outputs"][f"factor-{x}.npy"]) for x in ("hi", "lo")})
    arrays.update({f"inverse-{x}": verify_array(root / "inverse", f"inverse-{x}.npy",
                      inverse["outputs"][f"inverse-{x}.npy"]) for x in ("hi", "lo")})
    epsilon = factor_target(factor)["factor_refinement"][
        "reference_left_relative_to_exact_factor_error_frobenius_upper"]
    rho = inverse["left_defect_frobenius_upper"]
    require(0 <= epsilon < 1 and 0 <= rho < 1 and np.all(arrays["q"] > 0),
            "Singular chart or nonpositive certified model denominator")
    return chart, factor, dominance, inverse, arrays, float(epsilon), float(rho)


def stage_location(args):
    require(args.previous is not None, "Chart must be committed first")
    return args.previous / "chart"


def chart_stage(args, parent, bank, fine, job, identity):
    start = perf_counter()
    engines = module("build-tdcii-v193-step065a-triangle-forward-repaired-chart.py")
    ops, core, rays = (engines[k] for k in ("OPS", "CORE", "RAYS"))
    use_cache = args.control_runtime is not None and args.center in parent["centers"]
    if use_cache:
        cached = args.control_runtime / f"charts/{args.center}/A"
        for src in ("chart", "factor"):
            shutil.copytree(cached / src, args.out / src)
        for src in ("dominance.json", "registration.json"):
            shutil.copy2(cached / src, args.out / src)
        shutil.copytree(args.control_runtime / f"whitening/{args.center}/A/combined/inverse",
                        args.out / "inverse")
    else:
        ordinal = job["ordinal"]
        archived, _, _ = core["REF"]["history"](ordinal)
        require(archived["center"]["id"] == args.center
                and core["array_pin"](archived["center"]["theta"]) == job["theta_sha256"],
                "Wrong physical parameters for registered center")
        theta = np.asarray(archived["center"]["theta"])
        stationary, weights = core["OLD"]["centered_stationary"](theta, bank)
        stationary_pin = core["array_pin"](stationary)
        del stationary
        archived_digest = digest(Path("results/research/route-b/v193-step065a/development-a")
                                 / f"center-{ordinal:03d}.json")
        require(archived_digest == job["archived_receipt_sha256"], "Original fixed-y receipt changed")
        reg = {"schema": "tdcii-v193-step065a-rebuilt-formal-chart-registration-v1",
               "center": args.center, "bank": "A", "protocol_sha256": identity["formal_plan_sha256"],
               "input_file_sha256": {"bank": identity["source_bank_sha256"],
                                     "fine_gram": identity["fine_gram_sha256"],
                                     "original_chart": archived_digest},
               "fine_gram_bundle_sha256": [b["bundle_sha256"] for b in fine["bands"]],
               "runner_sha256": digest(Path(__file__)), "thresholds": LIMITS, **FLAGS}
        write(args.out / "registration.json", reg)
        lib, native = rays["native_library"](args.out / "native.json")
        context = SimpleNamespace(out=args.out, side="A", source=args.bank, gram=args.bank / "fine",
                                  ordinal=ordinal, stationary_proof=None)
        chart_args = {**parent, "controls": {"hypotheses": parent["models"]}}
        anchor, scale, rounded, combined, stationary = engines["chart"](
            context, lib, native, reg, chart_args, bank, fine,
            {"stationary_sha256": stationary_pin, "represented_weights": weights.tolist()})
        factor = ops["make_factor"](context, lib, native, parent, reg, anchor, scale, rounded, combined)
        del anchor, scale, rounded, combined
        ops["make_dominance"](context, lib, parent, reg, stationary, factor)
        del stationary
        inv_engine = module("build-tdcii-v193-step065a-one-step-inverse.py")
        invroot = args.out / "inverse"
        invroot.mkdir()
        factor_root = args.out / "factor"
        tracked = factor_target(factor)["outputs"]
        lh, ll = (verify_array(factor_root / "combined", f"factor-{x}.npy", tracked[f"factor-{x}.npy"])
                  for x in ("hi", "lo"))
        anchor = verify_array(factor_root, "inverse.npy", factor["original_inverse_outputs"]["inverse.npy"])
        high, low, certificate = inv_engine["refine"](anchor, lh, ll)
        pins = {}
        for name, value in (("inverse-hi.npy", high), ("inverse-lo.npy", low)):
            np.save(invroot / name, value, allow_pickle=False)
            pins[name] = digest(invroot / name)
        write(invroot / "receipt.json", {"schema": "tdcii-v193-step065a-rebuilt-formal-inverse-v1",
              "center": args.center, "bank": "A", "target": "combined",
              "protocol_sha256": identity["formal_plan_sha256"],
              "chart_sha256": digest(args.out / "chart/chart.json"),
              "factor_sha256": digest(factor_root / "receipt.json"),
              "known_answer": inv_engine["known_answer"](), "outputs": pins, **certificate, **FLAGS})
    chart, factor, dominance, inverse, arrays, epsilon, rho = read_chart(args.out, use_cache, identity, parent)
    write(args.out / "science.json", {**identity, "stage": "chart", "passed": True, "observed_dimensions": N,
              "observed_band_count": len(chart["fine_gram_bundle_sha256"]),
              "fine_gram_bundle_sha256": chart["fine_gram_bundle_sha256"],
              "chart_array_sha256": chart["array_sha256"], "factor_array_sha256": factor_target(factor)["outputs"],
              "inverse_array_sha256": inverse["outputs"], "stationary_sha256": chart["stationary_sha256"],
              "stationary_positive": True, "factor_upper": epsilon, "inverse_defect_upper": rho})
    write(args.out / "timing.json", {"wall_seconds": perf_counter() - start,
                                     "construction": "verified chart cache" if use_cache else "new chart"})


def compute_model_q(args, arrays, plan):
    geom = module("verify-tdcii-v193-step065a-canonical-model-geometry.py")
    low, high = geom["geom"](arrays["axes"], arrays["masses"], arrays["probes"])
    up = geom["up"]
    registered = arrays["q"]
    history, _, _ = module("verify-tdcii-v193-step065a-rebuild-canary.py")["history"](int(args.center[-3:]))
    q_archive = history["windows"]["f395-0"]["tensor"]["candidates"]
    require(np.all(registered <= high) and np.all(low > 0) and np.all(high >= low), "Invalid model geometry")
    rows = {}
    for i, model in enumerate(plan["models"]):
        for j, family in enumerate(FAMILIES):
            r = float(registered[i, j])
            q = q_archive[model][family]["model_norm_squared"]
            l, h = float(low[i, j]), float(high[i, j])
            width = float(up(up(h-l) / min(l, r)))
            disagreement = float(up(up(max(h-q, q-l)) / min(l, r)))
            rows.setdefault(model, {})[family] = {
                "q_lower": r, "old_q": q, "low": l, "high": h,
                "interval_width_over_q": width, "old_gap_over_q": disagreement,
                "passed": max(width, disagreement) <= LIMITS["total_relative"] and r <= h}
    return {"rows": rows, "model_count": len(rows), "endpoint_count": sum(map(len, rows.values())),
            "known_answer": geom["known_answer"](), "passed": all(v["passed"] for row in rows.values()
                                                                for v in row.values())}


def compute_fixed_y(args, identity, chart_root, factor, inverse, job):
    method = module("verify-tdcii-v193-step065a-canonical-fixed-y-d.py")
    history, _, _ = module("verify-tdcii-v193-step065a-rebuild-canary.py")["history"](job["ordinal"])
    require(history["raw_GP_sha256"] == job["raw_pair_sha256"], "Archived observed G/P changed")
    temp = args.out / "fixed-y"
    temp.mkdir()
    files = {"scale": chart_root / "chart/scale.npy"}
    for name in ("hi", "lo"):
        files[f"factor-{name}"] = chart_root / "factor/combined" / f"factor-{name}.npy"
        files[f"inverse-{name}"] = chart_root / "inverse" / f"inverse-{name}.npy"
    reg = {**identity, "archived_raw_array_sha256": history["raw_GP_sha256"], "original_nat_budget": .01}
    write(temp / "fixed-y-registration.json", reg)
    return method["run"](SimpleNamespace(out=temp, center=args.center), reg, files,
                         factor_target(factor)["factor_refinement"], inverse)


def compute_directions(args, source, chart_root, chart, factor, dominance, identity):
    directions = module("replay-tdcii-v193-step065a-repaired-whitening.py")
    run = directions["run"]
    # Apply the same certified routine to the frozen combined chart exclusively.
    combined_run = FunctionType(run.__code__, {**run.__globals__, "TARGETS": ("combined",)}, "combined_run")
    folder = args.out / "directions"
    folder.mkdir()
    reg = {**identity, "protocol_sha256": identity["formal_plan_sha256"], "mode": "formal"}
    write(folder / "registration.json", reg)
    combined_run(SimpleNamespace(out=folder, chart=chart_root / "chart", factor=chart_root / "factor",
                                  source=args.bank, scope="formal", contract_native=SCRIPTS / "tdcii_direction_eft.c"),
                 reg, {"chart": chart, "factor": factor, "dominance": dominance, "bank": source})
    return read(folder / "receipt.json")


def compute_contractions(args, source, arrays, epsilon, rho, identity, plan):
    method = module("tdcii_v193_step065a_full_contraction_block_split.py")
    with TemporaryDirectory(prefix="tdcii-065a-model-") as folder:
        lib, native = method["build_native"](Path(folder))
        known = method["known_answer"](lib)
        raw = method["timed_values"](lib, args.bank, source, arrays["axes"], arrays["masses"], arrays["scale"],
                                     arrays["weights"], arrays["inverse-hi"], arrays["inverse-lo"])
    caps = method["combined_caps"](arrays["axes"], arrays["masses"], arrays["q"], epsilon, rho, 1., raw)
    require((raw["sources"], raw["batches"], raw["four_phase_rays"]) == (SOURCES, BATCHES, 4),
            "Incomplete model source contraction")
    rows = {}
    for i, model in enumerate(plan["models"]):
        for j, (family, qindex) in enumerate(zip(("full", "diagonal", "mixed"), (0, 2, 3), strict=True)):
            q = float(arrays["q"][i, qindex])
            white = caps["normalized_endpoint_change_upper"][i][j]
            arith = caps["arithmetic_relative_upper"][i][j]
            total = caps["combined_white_and_arithmetic_relative_upper"][i][j]
            rows.setdefault(model, {})[family] = {
                "q_lower": q, "minus_2c": raw["represented_negative_twice_contraction"][i][j],
                "arithmetic_absolute": raw["contraction_arithmetic_radius"][i][j],
                "white_relative_upper": white, "arithmetic_relative_upper": arith,
                "total_relative_upper": total, "passed": white <= LIMITS["whitening_relative"]
                    and arith <= LIMITS["arithmetic_relative_allocation"] and total <= LIMITS["total_relative"]}
    return {**identity, "known_answer": known, "native": native, "replay": raw, "rows": rows,
            "passed": all(v["passed"] for row in rows.values() for v in row.values())}


def contraction_stage(args, parent, source, fine, job, identity):
    start = perf_counter()
    root = stage_location(args)
    chart, factor, dominance, inverse, arrays, epsilon, rho = read_chart(root, False, identity, parent)
    q = compute_model_q(args, arrays, parent)
    y = compute_fixed_y(args, identity, root, factor, inverse, job)
    dirs = compute_directions(args, source, root, chart, factor, dominance, identity)
    models = compute_contractions(args, source, arrays, epsilon, rho, identity, parent)
    for name, receipt in (("model-geometry", q), ("fixed-y-d", y), ("directions", dirs), ("models", models)):
        write(args.out / f"{name}.json", receipt)
    proof = dirs["targets"]["combined"]
    passed = q["passed"] and y["passed"] and dirs["all_directional_numerical_passed"] and models["passed"]
    write(args.out / "science.json", {**identity, "stage": "contraction", "passed": passed,
          "fixed_y": pure(y), "model_geometry": q, "directions": pure(proof), "models": pure(models)})
    write(args.out / "timing.json", {"wall_seconds": perf_counter() - start})


def batch_rank_update(group, matrix, cut, product, alpha=1., syrk=None):
    """Evaluate one BLAS dot block, then explicitly add it once to the sheet.

    Accelerate may fuse the old C into every term of a beta=1 rank update.
    The per-batch reduction envelope requires beta=0 followed by one separate
    addition. A reusable array avoids an extra large allocation per ray family.
    """
    n, count = matrix.shape
    require(matrix.flags.f_contiguous and product.flags.f_contiguous
            and product.shape == group.upper.shape
            and group.upper.shape[0] - cut == n, "Invalid batch rank-update layout")
    target = group.upper[cut:, cut:]
    tile = product[:n, :n]
    native = group.syrk if syrk is None else syrk
    if native:
        native(102, 121, 111, n, count, alpha, matrix.ctypes.data, n, 0.,
               tile.ctypes.data, len(product))
    else:
        tile[:] = np.triu((matrix @ matrix.T)*alpha)
    # Only the upper triangle of the BLAS tile is used or read.
    for start in range(0, n, 64):
        stop = min(start+64,n)
        block = target[start:stop, start:]
        scratch = tile[start:stop, start:]
        np.add(block, scratch, out=block,
               where=np.arange(start,stop)[:,None]<=np.arange(start,n)[None,:])


def proved_rank_update(implementation, dimension):
    intervals = implementation(dimension)
    intervals.product = np.empty((dimension,dimension), dtype=np.float64, order="F")

    def hook(group, syrk):
        def split_syrk(layout, uplo, trans, width, depth, alpha, matrix, matrix_ld,
                       beta, destination, destination_ld):
            cut = dimension-width
            expected = group.upper[cut:,cut:].ctypes.data
            require((layout,uplo,trans,matrix_ld,beta,destination,destination_ld)
                    == (102,121,111,width,1.,expected,dimension),
                    "Unexpected frozen upper-rank update request")
            vector = np.ctypeslib.as_array((c_double*(width*depth)).from_address(matrix))
            batch_rank_update(group,vector.reshape((width,depth),order="F"),
                              cut,intervals.product,alpha,syrk)
        return split_syrk

    for group in intervals.arrays:
        if group.syrk:
            group.syrk=hook(group,group.syrk)
    return intervals


def batch_rank_update_known_answer(proof):
    n,count=128,2048
    cut=13
    array=np.asfortranarray(np.full((n,count),2.**-27))
    product=np.empty((n+cut,n+cut),dtype=np.float64,order="F")
    chart=proof["SHEET"]["PhaseGram"](n+cut)
    chart.upper.fill(1.)
    expected=1.+count*2.**-54
    lost=None
    if chart.syrk:
        old=np.ones((n,n),order="F")
        chart.syrk(102,121,111,n,count,1.,array.ctypes.data,n,1.,old.ctypes.data,n)
        lost=int(np.sum(np.triu(old!=expected)))
    batch_rank_update(chart,array,cut,product)
    i,j=np.triu_indices(n)
    require(np.all(chart.upper[i+cut,j+cut]==expected),"Split rank-update lost an exact increment")
    require(np.all(chart.upper[:cut]==1.) and np.all(chart.upper[:,:cut]==1.),
            "Split rank-update modified structural prefix")
    require(np.all(np.tril(chart.upper[cut:,cut:],-1)[np.tril_indices(n,k=-1)]==1.),
            "Split rank-update touched unused lower triangle")
    all_rays = proved_rank_update(proof["QuarticIntervals"], n+cut)
    for gram in all_rays.arrays:
        gram.upper.fill(1.)
    # Four independent certificate accumulators traverse this same hook. An
    # exact positive increment must survive each independently encoded input.
    padding = np.zeros((count,n),dtype=np.float64)
    all_rays.add(((array.T,padding,padding),),cut)
    require(all(np.all(np.abs(gram.upper[i+cut,j+cut]-expected)<=4*np.spacing(expected))
                for gram in all_rays.arrays),"A certificate envelope missed the positive increment")
    require(all_rays.rows==count and all_rays.groups==1,"Changed rank-update denominator")
    mid,ar,total,white = all_rays.products(i+cut,j+cut)
    require(np.all(mid==expected) and np.all(ar[0]<=expected) and np.all(ar[1]>=expected)
            and np.all(total[0]<=expected) and np.all(total[1]>=expected) and np.all(white>0.),
            "Batchwise intervals missed an exactly representable positive update")
    return {"passed":True,"exact_upper_cells":len(i),"matrix_width":n,"dot_depth":count,
            "nonzero_prefix_columns":cut,"separate_update_increment":expected-1.,
            "backend_beta_one_wrong_upper_cells":lost,"validated_certificate_matrices":4}


class IndependentCells:
    """Integrate phase using its constant, cosine and sine coefficients."""

    def __init__(self, sheet, dimension, product=None):
        self.mat = sheet["PhaseGram"](dimension)
        self.product = np.empty_like(self.mat.upper,order="F") if product is None else product

    def add(self, cosine, sine, cut, weight):
        cc, ss = cosine * cosine, sine * sine
        a = (cc + ss) * weight
        b = (cc - ss) * weight
        c = (2. * cosine * sine) * weight
        # -kappa_ij=(2 A_i A_j+B_i B_j+C_i C_j)/8. |BB+CC| <= AA.
        # This independent point is compared to a rigorous exact interval.
        values = np.asfortranarray(np.concatenate((math.sqrt(2.) * a, b, c)).T)
        batch_rank_update(self.mat, values, cut, self.product, .125)
        self.mat.rows += values.shape[1]
        self.mat.groups += 1

    def known_answer(self):
        c = np.array([[.25, -.5]])
        s = np.array([[.375, 1.]])
        self.add(c, s, 0, .25)
        a = [Fraction(x)**2 + Fraction(y)**2 for x, y in zip(c[0], s[0], strict=True)]
        b = [Fraction(x)**2 - Fraction(y)**2 for x, y in zip(c[0], s[0], strict=True)]
        p = [2 * Fraction(x) * Fraction(y) for x, y in zip(c[0], s[0], strict=True)]
        for i, j in ((0, 0), (0, 1), (1, 1)):
            exact = (2*a[i]*a[j] + b[i]*b[j] + p[i]*p[j]) / 128
            midpoint = Fraction(float(self.mat.upper[i, j]))
            require(abs(midpoint-exact) <= 10*Fraction(2.**-53)*exact,
                    "Alternate harmonic fixture failed")
        return {"passed": True, "rational_harmonic_cells_checked": 3}


def source_rows(args, manifest):
    frozen = manifest["source_ids_file"]
    filename = args.bank / frozen["file"]
    require(digest(filename) == frozen["sha256"], "Changed frozen source IDs")
    ids = np.load(filename, allow_pickle=False)
    seen = np.zeros(len(ids), dtype=bool)
    for item in reversed(manifest["coefficient_files"]):
        path = args.bank / item["file"]
        require(digest(path) == item["sha256"], "Changed frozen coefficient payload")
        with np.load(path, allow_pickle=False) as f:
            rows, roster, cols, c, s = (f[v] for v in ("source_rows", "source_ids", "columns", "cosine", "sine"))
        require(len(rows) == item["count"] == len(np.unique(rows))
                and np.all((rows >= 0) & (rows < len(ids))) and not seen[rows].any()
                and np.array_equal(ids[rows], roster)
                and len(np.unique(cols)) == len(cols) and np.all((cols >= 0) & (cols < N))
                and c.shape == s.shape == (len(rows), len(cols)) and c.dtype == s.dtype == np.float64
                and np.isfinite(c).all() and np.isfinite(s).all(), "Changed source ID or coordinate support")
        seen[rows] = True
        yield item, cols, c, s
    require(seen.all() and len(ids) == SOURCES, "Not all registered sources were evaluated")


def sheet_for_control(args, parent):
    if args.reference_sheets is None or args.center not in parent["centers"]:
        return None, None
    sheet = args.reference_sheets / args.center / "A"
    pin = digest(sheet / "receipt.json")
    receipt = read(sheet / "receipt.json")
    require(pin == parent["reference_sheet_receipts_sha256"][args.center]
            and receipt["center"] == args.center and receipt["bank"] == "A"
            and receipt["source_count"] == SOURCES and receipt["coefficient_batches"] == BATCHES
            and receipt["phase_rays"] == 4, "Independent archived control sheet changed")
    return verify_array(sheet, "upper.npy", receipt["coordinate_files_sha256"]["upper.npy"]), pin


def tight_quartics(args, arrays, manifest, epsilon, rho):
    proof = module("verify-tdcii-v193-step065a-canonical-cells-tight.py")
    method, outward, tiny = (proof[k] for k in ("METHOD", "outward", "TINY"))
    gram = proved_rank_update(proof["QuarticIntervals"], N)
    witness = IndependentCells(proof["SHEET"], N, gram.product)
    harmonic_check = IndependentCells(proof["SHEET"], 2).known_answer()
    backend_check = batch_rank_update_known_answer(proof)
    e = outward(epsilon + rho + epsilon*rho + 16*tiny, 12)
    scalar = float(outward(e / np.nextafter(1.-e, -np.inf), 12))
    with TemporaryDirectory(prefix="tdcii-065a-center-quartic-") as folder:
        work = Path(folder)
        cov_lib, _ = proof["CORE"]["PART"]["native_engine"](SCRIPTS / "tdcii_cov_eft.c", work / "cov.dylib")
        answer = proof["known_answer"](cov_lib)
        fh, fl, bh, bl = (arrays[k] for k in ("factor-hi", "factor-lo", "inverse-hi", "inverse-lo"))
        linear, nonlinear, white_proof = proof["supported_map"](
            arrays["combined"], arrays["scale"], fh, fl, bh, bl, cov_lib, scalar)
        lib, native = method["build_native"](work)
        operator = method["projection_operator"](lib, bh, bl, arrays["scale"])
        print(args.center, "tight component map checked", flush=True)
        prior = None
        for ordinal, (item, cols, c, s) in enumerate(source_rows(args, manifest), 1):
            cut = int(min(cols))
            if prior is None or not np.array_equal(cols, prior):
                support = method["operator_support"]([x[cut:] for x in operator], cols)
                prior = cols.copy()
            wc, ac = proof["second_limb_project"](c, support)
            ws, ass = proof["second_limb_project"](s, support)
            wl = linear[cut:, cut:]
            white_c = proof["chart_projection_error"](wc, ac, wl, nonlinear, scalar)
            white_s = proof["chart_projection_error"](ws, ass, wl, nonlinear, scalar)
            w = float(arrays["weights"][item["band_index"]])
            gram.add(proof["rays"](wc, ws, ac, ass, white_c, white_s, w), cut)
            ic, _ = method["blocked_project"](c, support)
            is_, _ = method["blocked_project"](s, support)
            witness.add(ic, is_, cut, w)
            if ordinal == 1:
                write(args.out / "coordinates-progress.json", {"center": args.center,
                      "verified_batches": gram.groups, "verified_source_rows": gram.rows // 4,
                      "coordinate_column_start": cut, "first_nonzero_trace_interval":
                          [gram.trace_lower, gram.trace_upper]})
            if ordinal % 90 == 0:
                print(args.center, f"{ordinal}/{BATCHES} source quartic batches", flush=True)
    require((gram.rows, gram.groups, witness.mat.rows, witness.mat.groups) ==
            (4*SOURCES, BATCHES, 3*SOURCES, BATCHES), "Incomplete quartic arithmetic cohorts")
    return gram, witness.mat.upper, {**answer, "alternate_harmonic": harmonic_check, "stable_rank_update": backend_check}, white_proof, native, proof


def outward_interval(lo, hi, unit):
    return [float(np.nextafter(lo*(1.-16*unit),-np.inf)),
            float(np.nextafter(hi*(1.+16*unit),np.inf))]


def close_coordinates(gram, independent, archived, axes, masses, proof):
    out, unit, tiny = (proof[k] for k in ("outward", "UNIT", "TINY"))
    method = proof["METHOD"]
    keys = ("checked", "arithmetic_qualified", "white_qualified", "total_qualified",
            "independent_point_qualified", "joint_passed")
    families = ("diagonal", "strict_mixed")
    labels = ("arithmetic_max", "white_max", "total_max", "independent_point_max")
    limits = (LIMITS["arithmetic_relative_allocation"], LIMITS["whitening_relative"],
              LIMITS["total_relative"], LIMITS["total_relative"])
    counts = {name: {**dict.fromkeys(keys, 0), **dict.fromkeys(labels, 0.), "unresolved_first": []}
              for name in families}
    trace_low, trace_high = [], []
    model_lows, model_highs = {family: [] for family in families}, {family: [] for family in families}
    axes2 = axes**2
    weighted = [axes2.T * row for row in masses]
    for start in range(0, N, 48):
        rows = np.arange(start, min(start+48, N))
        ri, rj = np.where(rows[:, None] < np.arange(N))
        for family, i, j in (("diagonal", rows, rows), ("strict_mixed", rows[ri], rj)):
            if not len(i):
                continue
            m, (alo, ahi), (tlo, thi), white = gram.products(i, j)
            point = independent[i, j]
            require(np.isfinite(thi).all() and np.isfinite(point).all() and np.all(point>=0.),
                    "Nonfinite or negative alternate quartic")
            ar = out(np.maximum(np.abs(alo-m), np.abs(ahi-m)) + 16*tiny, 10)
            total = out(np.maximum(np.abs(tlo-m), np.abs(thi-m)) + 16*tiny, 10)
            independent_rad = np.maximum(np.abs(tlo-point), np.abs(thi-point))
            if archived is not None:
                old = archived[i, j]
                require(np.isfinite(old).all() and np.all(old>=0.), "Invalid frozen control sheet")
                independent_rad = np.maximum(independent_rad, np.maximum(np.abs(tlo-old), np.abs(thi-old)))
            independent_rad = out(independent_rad + 16*tiny, 10)
            errors = [out(np.divide(rad, tlo, where=tlo>0., out=np.full_like(tlo, np.inf)), 10)
                      for rad in (ar, white, total, independent_rad)]
            cut = [err<=lim for err, lim in zip(errors, limits, strict=True)]
            joint = np.logical_and.reduce(cut)
            item = counts[family]
            item["checked"] += len(i)
            for name, status in zip(keys[1:], (*cut,joint), strict=True):
                item[name] += int(status.sum())
            for name, err in zip(labels, errors, strict=True):
                maximum = float(err.max())
                item[name] = None if item[name] is None or not np.isfinite(maximum) else max(item[name], maximum)
            failed = np.flatnonzero(~joint)[:max(0, 16-len(item["unresolved_first"]))]
            item["unresolved_first"].extend([[int(i[k]), int(j[k])] for k in failed])
            mult = 1 if family=="diagonal" else 2
            trace_low.append(mult * math.fsum(tlo))
            trace_high.append(mult * math.fsum(thi))
            # The model-cell map uses only positive products and a 256-term dot.
            lower_row, upper_row = [], []
            for matrix in weighted:
                if family=="diagonal":
                    weight = np.sum(matrix[i] * axes2.T[j], axis=1)
                else:
                    weight = method["matmul"](matrix[rows], axes2)[ri, rj]
                weight_error = out((2*len(axes)+32)*unit*weight + 64*len(axes)*tiny, 12)
                low_weights = np.maximum(0., np.nextafter(weight-weight_error, -np.inf))
                high_weights = out(weight + weight_error + 16*tiny, 12)
                lower_row.append(math.fsum(np.maximum(0., np.nextafter(low_weights*tlo, -np.inf))))
                upper_row.append(math.fsum(out(high_weights*thi + 16*tiny, 12)))
            model_lows[family].append(lower_row)
            model_highs[family].append(upper_row)
    require(counts["diagonal"]["checked"]==N and counts["strict_mixed"]["checked"]==MIXED,
            "Incomplete all-cell gate")
    coord = outward_interval(math.fsum(trace_low), math.fsum(trace_high), unit)
    direct = [float(gram.trace_lower), float(gram.trace_upper)]
    low = max(coord[0], direct[0])
    rel = float(out(max(coord[1]-direct[0], direct[1]-coord[0])/low,10)) if low>0 else None
    trace = {"positive_minus_fourth_double_trace_direct_interval": direct,
             "positive_minus_fourth_double_trace_coordinates_interval": coord,
             "certified_relative_cross_enclosure": rel,
             "passed": rel is not None and low<=min(coord[1],direct[1]) and rel<=LIMITS["total_relative"]}
    positive = {family: [outward_interval(math.fsum(l),math.fsum(h),unit)
                         for l,h in zip(zip(*model_lows[family]),zip(*model_highs[family]),strict=True)]
                for family in families}
    return counts, trace, positive


def signed_bounds(point, white, arith, q_row):
    q = Fraction(q_row["q_lower"])
    radius = (Fraction(white)+Fraction(arith))*q
    lower = Fraction(q_row["low"])+Fraction(point)-radius
    upper = Fraction(q_row["high"])+Fraction(point)+radius
    lo,hi = float(np.nextafter(float(lower),-np.inf)),float(np.nextafter(float(upper),np.inf))
    scale = Fraction(q_row["high"])+abs(Fraction(point))+radius
    return {"interval":[lo,hi],"positive_scale_upper":float(np.nextafter(float(scale),np.inf)),
            "sign":"negative" if hi<0 else "positive" if lo>0 else "unresolved"}


def compare_models(q, model_raw, directions, positive, plan):
    rows = {}
    for i, name in enumerate(plan["models"]):
        for family in FAMILIES:
            qr = q["rows"][name][family]
            denom = qr["q_lower"]
            if family=="direction":
                direction = directions["direction"][name]
                point = direction["repaired_minus2cross_midpoint"]
                white = direction["whitening_upper_over_q"]
                arith = direction["arithmetic_upper_over_q"]
                ok = direction["zero_increment_verified"]
            else:
                raw = model_raw["rows"][name][family]
                point = raw["minus_2c"]
                white = raw["white_relative_upper"]
                arith = raw["arithmetic_relative_upper"]
                ok = raw["passed"]
            total = float(np.nextafter(white+arith,np.inf))
            check = None
            if family in ("diagonal","mixed"):
                cell_family = "diagonal" if family=="diagonal" else "strict_mixed"
                c_lo,c_hi = positive[cell_family][i]
                physical_lo = float(np.nextafter(-2*c_hi,-np.inf))
                physical_hi = float(np.nextafter(-2*c_lo,np.inf))
                abs_radius = float(np.nextafter(total*denom,np.inf))
                agreement = float(np.nextafter(max(abs(point-physical_lo),abs(point-physical_hi))/denom,np.inf))
                overlap = max(point-abs_radius,physical_lo)<=min(point+abs_radius,physical_hi)
                check = {"physical_cross_interval":[physical_lo,physical_hi], "intervals_overlap":bool(overlap),
                         "difference_upper_over_q":agreement, "passed":bool(overlap and agreement<=LIMITS["total_relative"])}
                ok = ok and check["passed"]
            rows.setdefault(name,{})[family] = {"q_lower":denom,"minus_2c":point,
                "white_relative_upper":white,"arithmetic_relative_upper":arith,"total_relative_upper":total,
                "signed_loss":signed_bounds(point,white,arith,qr),"independent_cell_reduction":check,
                "passed":ok and qr["passed"] and white<=LIMITS["whitening_relative"]
                     and arith<=LIMITS["arithmetic_relative_allocation"] and total<=LIMITS["total_relative"]}
    return rows


def coordinate_stage(args, parent, source, fine, job, identity):
    start = perf_counter()
    root = stage_location(args)
    chart, factor, dominance, inverse, arrays, epsilon, rho = read_chart(root, False, identity, parent)
    contraction = read(args.previous / "contraction/science.json")
    require(all(contraction[k]==identity[k] for k in identity)
            and contraction["stage"]=="contraction", "Mismatched source contraction stage")
    archived, sheet_pin = sheet_for_control(args, parent)
    gram, witness, known, white_proof, native, proof = tight_quartics(args, arrays, source, epsilon, rho)
    counts,trace,positive = close_coordinates(gram, witness, archived, arrays["axes"], arrays["masses"], proof)
    model_rows = compare_models(contraction["model_geometry"], contraction["models"],
                                contraction["directions"], positive, parent)
    elapsed = perf_counter() - start
    receipt = {**identity,"stage":"coordinates","known_answer":known,"componentwise_whitening_proof":white_proof,
               "reference_sheet_sha256":sheet_pin,"alternate_cell_code":"compensated source projection and harmonic integral",
               "source_count":SOURCES,"coefficient_batches":gram.groups,"phase_rays":4,"distinct_directions":DIRECTIONS,
               "counts":counts,"all_source_double_trace":trace,"cells_passed":all(v["joint_passed"]==v["checked"]
                  for v in counts.values()),"model_rows":model_rows,"model_count":len(model_rows),
               "model_rows_passed":sum(v["passed"] for row in model_rows.values() for v in row.values()),
               "combined_covariance_sha256":chart["array_sha256"]["combined"]}
    receipt["passed"] = bool(contraction["passed"] and receipt["cells_passed"] and trace["passed"]
                             and receipt["model_rows_passed"]==24)
    write(args.out / "coordinates.json", {**receipt,"wall_seconds":elapsed,"native":native})
    write(args.out / "science.json", receipt)
    write(args.out / "timing.json", {"wall_seconds":elapsed})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan","bank","out"):
        parser.add_argument("--"+name, type=Path, required=True)
    for name in ("previous","control-runtime","reference-sheets"):
        parser.add_argument("--"+name,type=Path)
    parser.add_argument("--center", required=True)
    parser.add_argument("--stage", choices=("chart","contraction","coordinates"), required=True)
    args = parser.parse_args()
    require(args.out.is_dir() and not (args.out/"science.json").exists(), "Invalid or already completed stage output")
    execute = {"chart":chart_stage,"contraction":contraction_stage,"coordinates":coordinate_stage}
    execute[args.stage](args, *statements(args))


if __name__=="__main__":
    main()
