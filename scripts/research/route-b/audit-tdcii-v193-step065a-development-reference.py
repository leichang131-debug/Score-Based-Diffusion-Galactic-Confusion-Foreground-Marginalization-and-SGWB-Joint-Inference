#!/usr/bin/env python3
"""Adjudicate the frozen development-reference canaries from independently auditable receipts."""

import argparse
from decimal import Decimal, localcontext
from fractions import Fraction
from hashlib import file_digest
import json
import runpy
from math import inf, isfinite, nextafter
from pathlib import Path

ROOT = Path("results/research/route-b")
SCRIPTS = Path("scripts/research/route-b")
OLD = ROOT / "v193-step065a-forward-coordinate-completion"
HISTORIC = ROOT / "v193-step065a"
CENTERS = ("a-010", "a-012", "a-013", "a-040")
MODELS = tuple(f"{model}-{seed}" for model in ("E_group", "B", "B_noDSM")
               for seed in (2612930742, 2612930743))
FAMILIES = ("full", "direction", "diagonal", "mixed")
COUNTS = {"sources": 218547, "batches": 720, "bands": 7, "dimensions": 4740, "diagonal": 4740,
          "strict_mixed": 11231430, "directions": 24, "models": 6, "centers": 4}
BUDGETS = {"total_relative": 1e-10, "whitening_relative": 2e-11,
           "source_relative_allocation": 4e-11, "arithmetic_relative_allocation": 4e-11}
HOLDS = {"original_sha256_gate_passed": False, "formal_52_started": False,
         "new_observation_draws": 0, "held_out_physical_confirmation_opened": False,
         "sealed_streams": ["development_b", "confirmation_a", "confirmation_b"],
         "legacy_sampling": {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True}}
GRAMPATH = SCRIPTS / "verify-tdcii-v193-step065a-new-baseline-gram.py"
STAGEPATH = SCRIPTS / "stage-tdcii-v193-step065a-development-reference.py"
DENSITYPATH = SCRIPTS / "verify-tdcii-v193-step065a-canonical-fixed-y-d.py"
CELLSPATH = SCRIPTS / "verify-tdcii-v193-step065a-canonical-cells.py"
TIGHTPATH = SCRIPTS / "verify-tdcii-v193-step065a-canonical-cells-tight.py"
QPATH = SCRIPTS / "verify-tdcii-v193-step065a-canonical-model-geometry.py"
ARITHPATH = SCRIPTS / "verify-tdcii-v193-step065a-actual-vs-analytic.py"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def verified(path, **requirements):
    record = read(path)
    check(all(record[key] == value for key,value in {**HOLDS, **requirements}.items()),
          f"Receipt scope or protected flags changed at {path}")
    return record


def scalar(value):
    check(isinstance(value, (int,float)) and not isinstance(value,bool) and isfinite(value),
          "Expected finite real receipt field")
    return Fraction(value)


def bounded(value):
    magnitude = scalar(value)
    check(magnitude >= 0, "Negative numerical bound")
    return magnitude


def pin_claim(path, record, reg="registration.json"):
    check(record["registration_sha256"] == digest(path.with_name(reg)),
          f"Receipt registration mismatch at {path}")


def validate_plan(path):
    plan = verified(path, schema="tdcii-v193-step065a-development-reference-v1")
    check(plan["historical_source_forward_error_certified"] is False
          and plan["denominators"] == COUNTS and plan["thresholds"] == BUDGETS
          and tuple(plan["centers"]) == CENTERS and tuple(plan["models"]) == MODELS
          and plan["canary"]["fixed_observation_nat"] == .01
          and plan["canary"]["source_error_new_reference"] == 0.
          and plan["registry_52"]["launch_this_round"] is False
          and all(digest(Path(name)) == sha for name,sha in plan["pinned_predecessors"].items()),
          "Changed historical evidence, positive guard, metadata or holds")
    return plan


def validate_custody(path, plan, plan_sha):
    receipt = verified(path, schema="tdcii-v193-step065a-development-reference-custody-v1",
                       protocol_sha256=plan_sha, bank_manifest_sha256=plan["bank_manifest_sha256"])
    check(receipt["historical_source_forward_error_certified"] is False
          and receipt["coefficient_batches"] == COUNTS["batches"]
          and receipt["covariance_bands"] == receipt["fine_gram_bands"] == COUNTS["bands"]
          and receipt["primary_and_backup_verified"] is True,
          "Custody or backup denominator mismatch")
    files = receipt["artifacts"]
    check(len({row["file"] for row in files}) == len(files) == receipt["files"] == 738
          and sum(b["bytes"] for b in files) == receipt["bytes_per_copy"], "Incomplete/duplicate bank inventory")
    rows = {f["file"]: f for f in files}
    for path_name,key in (("source-bank.json","bank_manifest_sha256"),
                          ("assembly-receipt.json","assembly_receipt_sha256"),
                          ("fine/receipt.json","fine_receipt_sha256")):
        check(rows[path_name]["sha256"] == plan[key], f"Frozen asset {path_name} changed")
    check(sum(row["kind"] == "coefficient" for row in files)==720
          and sum(row["kind"] == "coefficient" and row["matches_historical"] is True for row in files)==613
          and sum(row["kind"] == "covariance" and row["matches_historical"] is True for row in files)==3
          and sum(row["kind"] == "fine_gram" for row in files)==7,
          "Canonical or historically retained file count changed")
    tests = receipt["verification_known_answer"]
    if STAGEPATH.is_file():
        check(receipt["implementation_sha256"] == digest(STAGEPATH), "Custody implementation changed")
    refused_resumed = tests["passed"] is True and tests["identical_resume"] is True and set(tests["rejected"]) == {
        "missing","wrong_sha256","unsafe_path","modified_checkpoint"}
    return receipt["passed"] is True, refused_resumed, rows


def validate_gram(path, plan, plan_sha, inventory):
    receipt = verified(path, schema="tdcii-v193-step065a-new-baseline-gram-audit-v1",
                       protocol_sha256=plan_sha, bank_manifest_sha256=plan["bank_manifest_sha256"])
    pin_claim(path, receipt, "gram-registration.json")
    check(receipt["fine_receipt_sha256"] == plan["fine_receipt_sha256"]
          and receipt["thresholds"] == BUDGETS and receipt["dimension"] == 4740
          and receipt["batches"] == 720 and receipt["sources"] == 218547 and receipt["phase_epoch_tcb_s"] == 0
          and receipt["row_block"] == plan["gram"]["block_rows"]
          and receipt["known_answer"]["passed"] is True,
          "Unqualified or inconsistent independent Gram test")
    if GRAMPATH.is_file():
        check(receipt["implementation_sha256"] == digest(GRAMPATH), "Gram implementation changed")
    bands = receipt["bands"]
    check([row["band"] for row in bands] == list(range(7))
          and sum(row["batches"] for row in bands) == receipt["batches"]
          and sum(row["sources"] for row in bands) == receipt["sources"], "Incomplete independent band denominator")
    results = []
    for i,row in enumerate(bands):
        check(row["entry_denominator"] == 4740**2 and row["exact_gram_psd_by_nonnegative_phase_factor_sum"]
              and row["stored_plane_sha256"] == inventory[f"foreground-{i:02d}.npy"]["sha256"]
              and row["fine_bundle_sha256"] == inventory[f"fine/band-{i:02d}.npy"]["sha256"],
              f"Independently compared a different Gram band {i}")
        metrics = row["comparisons"]
        check(set(metrics) == {"stored","fine"}, f"Gram band {i} reused one reference")
        passed = all(item["row_zero_hits"] == 0
                     and max(bounded(item[k]) for k in ("frobenius_relative_upper", "entry_cauchy_scaled_upper",
                             "diagonal_relative_upper", "symmetry_cauchy_scaled_upper"))
                         <= scalar(BUDGETS["total_relative"])
                     for item in metrics.values())
        check(passed == row["passed"], f"Gram band {i} decision differs from original thresholds")
        results.append(passed)
    check(sum(results)==receipt["seven_bands_passed"] and (all(results) is receipt["passed"]),
          "Aggregate independent Gram decision changed")
    return sum(results)


def gram_support(path, gram_receipt):
    obj=read(path)
    check(obj["schema"] == "tdcii-v193-step065a-new-baseline-gram-structural-support-v1"
          and obj["gram_receipt_sha256"]==digest(gram_receipt)
          and [row["band"] for row in obj["bands"]]==list(range(7)),
          "Structural-zero audit not bound to independent Gram")
    passes = all(row["full_plane_entries"]==4740**2
                 and 0<=row["exact_no_source_overlap_entries"]<=4740**2
                 and row["nonzero_structural_midpoint_failures"]=={"stored":0,"fine":0,"independent":0}
                 for row in obj["bands"])
    check(passes==obj["passed"],"Gram structural-zero decision differs")
    return passes


def target(bundle, center, plan, scale_pin):
    chart_path = bundle/"chart/chart.json"
    factor_path = bundle/"factor/receipt.json"
    chart = verified(chart_path, center=center, bank="A", dimension=4740, thresholds=BUDGETS,
                     bank_manifest_sha256=plan["bank_manifest_sha256"], model_names=list(MODELS),
                     fine_gram_sha256=plan["fine_receipt_sha256"])
    factor = verified(factor_path, center=center, bank="A", dimension=4740,
                      chart_receipt_sha256=digest(chart_path))
    prior = read(OLD / "whitening/charts" / center / "A/chart/chart.json")
    check(all(chart[key] == prior[key] for key in
              ("theta","stationary_sha256","model_names","fine_gram_bundle_sha256","scale_sha256"))
          and all(chart["array_sha256"][key] == prior["array_sha256"][key] for key in
                  ("scale","combined","rounded","weights","axes","probes","masses","q"))
          and all(chart["array_sha256"][k] == pin for k,pin in scale_pin.items())
          and factor["known_answer"]["passed"] is True,
          "New D or white coordinates differ from the frozen identical-chart reference sheet")
    return chart, digest(chart_path), digest(factor_path)


def validate_fixed_y(path, center, plan, plan_sha, chart, chart_sha, factor_sha, inv_sha):
    old = HISTORIC / "development-a" / f"center-{center[-3:]}"
    scope = {"center":center,"protocol_sha256":plan_sha,"bank_manifest_sha256":plan["bank_manifest_sha256"],
             "chart_receipt_sha256":chart_sha,"combined_array_sha256":chart["array_sha256"]["combined"],
             "factor_receipt_sha256":factor_sha,"inverse_receipt_sha256":inv_sha,
             "original_receipt_sha256":digest(old.with_suffix(".json")),
             "original_npz_sha256":digest(old.with_suffix(".npz")),
             "archived_raw_array_sha256":read(old.with_suffix(".json"))["raw_GP_sha256"],
             "original_nat_budget":plan["canary"]["fixed_observation_nat"],"registered_rows":32}
    obj = verified(path, schema="tdcii-v193-step065a-canonical-fixed-y-d-v1", occupied_rows=32, **scope)
    pin_claim(path,obj,"fixed-y-registration.json")
    if DENSITYPATH.is_file():
        check(obj["implementations_sha256"][DENSITYPATH.name]==digest(DENSITYPATH), "Fixed-y code changed")
    saved, row_decisions = obj["rows"], []
    check(len(saved)==32 and {(row["law"], row["draw_index"]) for row in saved} ==
          {(law,i) for law in ("G","P") for i in range(16)} and obj["known_answer"]["passed"],
          "Fixed-y actual observations or independent known answer are incomplete")
    for row in saved:
        with localcontext() as ctx:
            ctx.prec = 75
            ref = Decimal.from_float(row["frozen_old_nat"])
            a = Decimal(row["inverse_nat"])
            b = Decimal(row["independent_nat"])
            radii = [Decimal.from_float(float(bounded(row[f"{k}_abs_radius_nat"])))
                     for k in ("inverse","independent")]
            certified = max(abs(a-ref)+radii[0],abs(b-ref)+radii[1])
            check(Decimal.from_float(row["max_old_vs_new_abs_error_upper_nat"]) >= certified,
                  "Fixed-y recorded bound is rounded inward")
            # The signed report pads its summed binary radii outward once.
            calculated_gap=nextafter(float(abs(a-b)),inf)
            radii_sum=float(radii[0])+float(radii[1])
            rounded_sum=nextafter(radii_sum/(1-nextafter((8*2.**-53)/(1-8*2.**-53),inf)),inf)
            overlap=calculated_gap<=rounded_sum
            check(calculated_gap==row["method_point_gap_nat"] and overlap==row["method_intervals_overlap"],
                  "D interval overlap cannot be reproduced")
            row_decisions.append(overlap and certified <= Decimal.from_float(scope["original_nat_budget"]))
    check(max(row["max_old_vs_new_abs_error_upper_nat"] for row in saved)
          == obj["max_old_vs_new_abs_error_upper_nat"] and all(row_decisions) == obj["passed"],
          "Fixed-y archived decision differs from original tolerance")
    return all(row_decisions), obj["max_old_vs_new_abs_error_upper_nat"]


def endpoint_inputs(prefix, center, chart_sha, factor_sha, inv_sha, source):
    group = prefix/center/"A"
    protocol = read(OLD/"whitening/protocol.json")
    plan_sha = digest(OLD/"whitening/protocol.json")
    direction = group/"direction/receipt.json"
    actual = group/"combined/actual.json"
    d = verified(direction, center=center, bank="A", thresholds=BUDGETS, protocol_sha256=plan_sha, probes=24,
                 source_count=218547, coefficient_batches=720, phase_rays=4)
    a = verified(actual, center=center, bank="A", target="combined", thresholds=BUDGETS,
                 family_order=["full","diagonal","mixed"], model_order=list(MODELS))
    pin_claim(direction,d)
    pin_claim(actual,a,"actual-registration.json")
    ds = read(direction.with_name("registration.json"))["input_sha256"]
    af = a["inputs_sha256"]
    check(ds["chart"]==af["chart"]==chart_sha and ds["factor"]==af["factor"]==factor_sha
          and ds["bank"]==af["source"]==source and af["protocol"]==plan_sha and af["inverse"]==inv_sha
          and a["replay"]["batches"]==720 and a["replay"]["sources"]==218547
          and a["replay"]["four_phase_rays"]==4 and d["all_directional_numerical_passed"] is True
          and tuple(protocol["controls"]["hypotheses"])==MODELS
          and set(d["targets"]["combined"]["direction"])==set(a["endpoints"])==set(MODELS),
          "Endpoint solve or six-model denominator changed")
    return d, a


def weighted_point_audit(fresh, center):
    unit=fresh/center/"A"/"combined"
    candidate=unit/"actual-vs-analytic.json"
    if not candidate.is_file():
        return None
    packet=read(candidate)
    expected=runpy.run_path(str(ARITHPATH))["audit"](unit,OLD/"whitening/protocol.json")
    check(expected==packet,"Cannot reproduce newly measured vs design receipt")
    return digest(candidate)


def quantified(model,family,d,a):
    if family == "direction":
        row = d["targets"]["combined"]["direction"][model]
        point = scalar(row["repaired_minus2cross_midpoint"])
        white = bounded(row["whitening_upper_over_q"])
        arith = bounded(row["arithmetic_upper_over_q"])
        check(row["zero_increment_verified"], "Directional identity control missing")
    else:
        row = a["endpoints"][model][family]
        point = scalar(row["signed_minus_2c"])
        white = bounded(row["shared_factor_solver_whitening_relative_upper"])
        arith = bounded(row["contraction_arithmetic_relative_upper"])
    q = bounded(row["q_lower"])
    check(q > 0, "q denominator must be strictly positive")
    return point, q, white, arith


def model_panel(fresh, center, plan, chart_sha, factor_sha, inv_sha, independent_q):
    source = plan["bank_manifest_sha256"]
    old = OLD/"whitening"
    if not (fresh/center/"A/combined/actual.json").is_file():
        return None, None
    d,a = endpoint_inputs(fresh,center,chart_sha,factor_sha,inv_sha,source)
    od,oa = endpoint_inputs(old,center,
                            digest(old/"charts"/center/"A/chart/chart.json"),
                            digest(old/"charts"/center/"A/factor/receipt.json"),
                            digest(old/center/"A/combined/inverse/receipt.json"),source)
    rows=[]
    for model in MODELS:
        for family in FAMILIES:
            point, q, white, arith = quantified(model,family,d,a)
            ref, ref_q, old_white, old_arith = quantified(model,family,od,oa)
            check(q == ref_q, "A different positive lower bound was used")
            difference = abs(point-ref)/q
            overlap = difference <= white+arith+old_white+old_arith
            correct = (white <= scalar(BUDGETS["whitening_relative"])
                   and arith <= scalar(BUDGETS["arithmetic_relative_allocation"])
                   and white+arith <= scalar(BUDGETS["total_relative"]))
            gate = correct and overlap and difference <= scalar(BUDGETS["total_relative"])
            science = None
            if independent_q is not None:
                qr = independent_q[(model,family)]
                check(scalar(qr["registered_q_lower"]) == q,"Changed q for signed comparison")
                lower_q,upper_q=[bounded(qr[f"independent_q_{side}"]) for side in ("low","high")]
                magnitude=(white+arith)*q
                delta_lo=lower_q+point-magnitude
                delta_hi=upper_q+point+magnitude
                check(delta_lo<=delta_hi,"Disordered scientific contrast enclosure")
                signed_positive_scale=upper_q+abs(point)+magnitude
                science={"signed_positive_scale_upper":float(signed_positive_scale),
                         "signed_loss_interval":[nextafter(float(delta_lo),-inf),nextafter(float(delta_hi),inf)],
                         "sign":"negative" if delta_hi<0 else "positive" if delta_lo>0 else "unresolved"}
                gate &= qr["passed"]
            rows.append({"model":model,"family":family,"q_lower":float(q),"minus_2c":float(point),
                         "reference_minus_2c":float(ref),"signed_cross_gap_over_q_lower":float(difference),
                         "whitening_relative_upper":float(white),"arithmetic_relative_upper":float(arith),
                         "overlap_with_identical_target_witness":overlap,"signed_scientific_contrast":science,
                         "passed":gate})
    return sum(row["passed"] for row in rows),rows


def model_geometry(path,center,plan,plan_sha,chart,chart_sha):
    row = verified(path,schema="tdcii-v193-step065a-canonical-model-q-v2",center=center,protocol_sha256=plan_sha,
                   bank_manifest_sha256=plan["bank_manifest_sha256"],chart_receipt_sha256=chart_sha,
                   models=6,endpoint_count=24,strict_mixed_denominator=11231430)
    pin_claim(path,row,"model-q-registration.json")
    old=HISTORIC/"development-a"/f"center-{center[-3:]}.json"
    check(row["historical_model_receipt_sha256"]==digest(old),"Changed historical model point witness")
    legacy=read(old)["windows"]["f395-0"]["tensor"]["candidates"]
    check(all(row[f"{k}_sha256"]==chart["array_sha256"][k] for k in ("axes","masses","probes","q"))
          and row["known_answer"]["passed"],"Different model or known-answer denominator")
    if QPATH.is_file():
        check(row["implementation_sha256"]==digest(QPATH),"Model geometry implementation changed")
    fields={(r["model"],r["family"]):r for r in row["rows"]}
    check(len(row["rows"])==len(fields)==24 and set(fields)=={(m,f) for m in MODELS for f in FAMILIES},
          "Incomplete model positive norm verification")
    for r in row["rows"]:
        q,lo,hi=[bounded(r[key]) for key in ("registered_q_lower","independent_q_low","independent_q_high")]
        archive=bounded(r["archived_point_q"])
        gap,width=(bounded(r[k]) for k in ("archived_q_point_gap_upper_over_q","independent_q_width_upper_over_q"))
        check(min(q,lo)>0 and lo<=hi and q<=hi and gap>=max(hi-archive,archive-lo)/min(q,lo)
              and width>=(hi-lo)/min(q,lo)
              and archive==bounded(legacy[r["model"]][r["family"]]["model_norm_squared"]),
              "False model norm enclosure or point witness")
        check(r["registered_q_lower_verified_by_independent_interval"]==(q<=lo)
              and r["passed"]==(max(gap,width)<=scalar(BUDGETS["total_relative"])),
              "Changed model q tolerance")
    check(row["passed"]==all(r["passed"] for r in row["rows"]),"Model q verdict inconsistent")
    return row["passed"],fields


def coordinate_panel(path, center, plan, plan_sha, chart, chart_sha, factor_sha, inv_sha, *, tight=False):
    row = verified(path,schema="tdcii-v193-step065a-canonical-all-cell-receipt-v1", center=center,
                   new_protocol_sha256=plan_sha, chart_sha256=chart_sha,
                   fixed_covariance_sha256=chart["array_sha256"]["combined"],
                   source_bank_sha256=plan["bank_manifest_sha256"],factor_receipt_sha256=factor_sha,
                   inverse_receipt_sha256=inv_sha,
                   reference_sheet_receipt_sha256=plan["reference_sheet_receipts_sha256"][center],
                   thresholds=BUDGETS,source_count=218547,coefficient_batches=720,phase_rays=4)
    pin_claim(path,row,"coordinates-registration.json")
    registered=path.with_name("coordinates-registration.json")
    runner = TIGHTPATH if tight else CELLSPATH
    check(runner.is_file() and row["runner_sha256"]==digest(runner)
          and read(registered)["implementation_sha256"]==row["runner_sha256"],
          "Independent coordinate certificate implementation changed")
    known=row["known_answer"]
    check(known["passed"] is True and (not tight or (
          known["exact_second_limb_projection_tests"] > 0
          and row["white_radius_excludes_arithmetic_projection_and_uses_outward_positive_product_difference"] is True)),
          "Independent cell known answer or isolated whitening enclosure missing")
    counts = row["counts"]
    check(set(counts)=={"diagonal","strict_mixed"},"Wrong full-coordinate denominator")
    results={}
    for name,group in counts.items():
        denominator=COUNTS[name]
        fields=("arithmetic_qualified","white_qualified","total_qualified","archive_point_qualified","joint_passed")
        check(group["checked"]==denominator and all(isinstance(group[k],int) and 0<=group[k]<=denominator
                                                  for k in fields)
              and group["joint_passed"]<=min(group[k] for k in fields),
              "Missing cells or malformed independent qualification counts")
        for field, metric, limit in zip(fields[:4],("arithmetic_max","white_max","total_max","archive_point_max"),
                                        (4e-11,2e-11,1e-10,1e-10)):
            top=group[metric]
            check((top is not None and 0<=top<=limit)==(group[field]==denominator),
                  "Cell category decision differs from its frozen maximum")
        results[name]=group["joint_passed"]
    qualifies=all(results[name] == COUNTS[name] for name in results)
    check(qualifies==row["cell_passed"],"All-cell decision and actual envelope counts disagree")
    trace=row["all_source_double_trace"]
    a,b=[trace[f"positive_minus_fourth_double_trace_{k}_interval"] for k in ("direct","coordinates")]
    bound=bounded(trace["certified_relative_cross_enclosure"])
    lower=max(bounded(a[0]),bounded(b[0]))
    check(0<lower and (trace["passed"] == (lower<=min(scalar(a[1]),scalar(b[1]))
                                         and bound<=scalar(BUDGETS["total_relative"]))),
          "Fourth double-trace verdict inconsistent")
    return qualifies and trace["passed"],results,trace


def report(plan_path,evidence):
    plan=validate_plan(plan_path)
    plan_sha=digest(plan_path)
    custody_path=evidence/"bank-custody.json"
    gram_path=evidence/"gram-receipt.json"
    scale_path=evidence/"scale-clarification.json"
    scale=read(scale_path)
    check(scale["parent_protocol_sha256"]==plan_sha and scale["unchanged_thresholds"]==BUDGETS
          and set(scale["array_sha256"])==set(CENTERS) and scale["formal_52_started"] is False,
          "Canonical Cholesky scale clarification changed")
    support_path=evidence/"gram-structural-support.json"
    old_decision=read(OLD/"adjudication.json")
    check(old_decision["historical_source_budget_certified"] is False
          and old_decision["may_start_formal_52"] is False
          and all(value is False for value in old_decision["original_historical_point_status"].values()),
          "Historical no-go was overwritten")
    custody=integrity=None
    gram=support=None
    if custody_path.is_file():
        custody,integrity,inventory=validate_custody(custody_path,plan,plan_sha)
        if gram_path.is_file():
            gram=validate_gram(gram_path,plan,plan_sha,inventory)
            if support_path.is_file():
                support=gram_support(support_path,gram_path)
    rows={}
    for center in CENTERS:
        unit=evidence/"canaries"/center
        bundle=evidence/"charts"/center/"A"
        inv_path=evidence/"whitening"/center/"A/combined/inverse/receipt.json"
        chart_sha=factor_sha=None
        fixed=cells=model_count=geom_ok=None
        panels={}
        if (bundle/"factor/receipt.json").is_file() and inv_path.is_file():
            chart,chart_sha,factor_sha=target(bundle,center,plan,scale["array_sha256"][center])
            inv=verified(inv_path,center=center,bank="A",target="combined",chart_sha256=chart_sha,
                         factor_sha256=factor_sha,thresholds=BUDGETS)
            check(inv["verified_against_two_limb_triangular_factor"] and inv["known_answer"]["passed"],
                  "Unqualified common-chart inverse")
            inv_sha=digest(inv_path)
            if (unit/"fixed-y.json").is_file():
                fixed,max_old=validate_fixed_y(unit/"fixed-y.json",center,plan,plan_sha,
                                               chart,chart_sha,factor_sha,inv_sha)
                panels["fixed_y"]={"sha256":digest(unit/"fixed-y.json"),"max_old_vs_new_upper_nat":max_old}
            original_cells=unit/"coordinates.json"
            fallback_cells=unit/"coordinates-tight"/"coordinates.json"
            if original_cells.is_file():
                cells,counts,trace=coordinate_panel(original_cells,center,plan,plan_sha,chart,chart_sha,factor_sha,inv_sha)
                panels["coordinates"]={"sha256":digest(original_cells),"qualified":counts,"all_source_double_trace":trace,
                                      "passed":cells}
                panels["coordinate_gate_path"]="original"
            if fallback_cells.is_file():
                check(original_cells.is_file(),"Fallback has no traceable original completed coordinate result")
                exact,counts,trace=coordinate_panel(fallback_cells,center,plan,plan_sha,chart,chart_sha,factor_sha,inv_sha,
                                                    tight=True)
                panels["coordinates_tight_fallback"]={"sha256":digest(fallback_cells),"qualified":counts,
                                                     "all_source_double_trace":trace,"passed":exact}
                if cells is not True:
                    panels["coordinate_gate_path"]="tight fallback"
                    cells=exact
            geometry=unit/"model-q.json"
            independently_computed_q=None
            if geometry.is_file():
                geom_ok,independently_computed_q=model_geometry(geometry,center,plan,plan_sha,chart,chart_sha)
                panels["geometry"]={"sha256":digest(geometry),"passed":geom_ok}
            model_count,model_rows=model_panel(evidence/"whitening",center,plan,chart_sha,factor_sha,inv_sha,
                                               independently_computed_q)
            if model_rows is not None:
                panels["models"]=model_rows
                panels["actual_vs_analytic_sha256"]=weighted_point_audit(evidence/"whitening",center)
        model_ok=None if model_count is None else model_count==24
        component={"fixed_y_passed":fixed,"all_coordinates_and_trace_passed":cells,
                   "model_endpoints_passed":model_ok,"model_geometry_passed":geom_ok,
                   "actual_vs_analytic_verified":True if panels.get("actual_vs_analytic_sha256") else None}
        status="failed" if False in component.values() else "missing" if None in component.values() else "passed"
        rows[center]={"status":status,"component_pass":component,"model_endpoint_passed_count":model_count,
                      "chart_receipt_sha256":chart_sha,"factor_receipt_sha256":factor_sha,**panels}
    counts={label:sum(row["status"]==label for row in rows.values()) for label in ("passed","failed","missing")}
    numerical_ready=custody is True and gram==7 and support is True and integrity is True and counts["passed"]==4
    preflight=evidence/"inventory-52-preflight.json"
    # Backup resume tests are distinct from an actual 52-center executor.
    dry_run=preflight.is_file()
    if dry_run:
        test=read(preflight)
        check(test["schema"]=="tdcii-v193-step065a-development-a-reference-inventory-v1"
              and test["protocol_sha256"]==plan_sha and test["bank_manifest_sha256"]==plan["bank_manifest_sha256"]
              and test["registry_sha256"]==digest(HISTORIC/"development-a-registry.json")
              and test["stage_scope"]=="development_a_fixed_y"
              and test["eligible_unit_inventory_verified"] and test["started_centers"]==test["new_random_draws"]==0
              and test["registered_support"]["centers"]==52 and test["registered_support"]["pairs"]==832
              and len(test["registered_support"]["layers"])==13
              and all(v==4 for v in test["registered_support"]["layers"].values())
              and len(test["jobs"])==52 and [row["ordinal"] for row in test["jobs"]]==list(range(52))
              and all(test[k]==v for k,v in HOLDS.items() if k!="new_observation_draws")
              and test["fixture"]["passed"] and test["fixture"]["valid_fixture_restored_exactly"]
              and test["fixture"]["fixture_only"] and not test["fixture"]["production_replay_resume_verified"]
              and set(test["fixture"]["rejected"])=={"bank_manifest_sha256","protocol_sha256","center","stream",
                                                      "raw_pair_sha256","modified_file","missing_file"},
              "Incomplete 52 inventory proof or unexpected execution")
    return {"schema":"tdcii-v193-step065a-development-reference-adjudication-v1",
            "protocol_sha256":plan_sha,"bank_manifest_sha256":plan["bank_manifest_sha256"],
            "implementation_sha256":digest(Path(__file__)),
            "custody_receipt_sha256":digest(custody_path) if custody_path.is_file() else None,
            "gram_receipt_sha256":digest(gram_path) if gram_path.is_file() else None,
            "custody_passed":custody,"seven_independent_gram_passed_count":gram,"gram_structural_zero_passed":support,
            "scale_clarification_sha256":digest(scale_path),
            "custody_rejects_and_restores_known_answers":integrity,
            "new_control_count":counts,"new_control_receipts":rows,
            "historical_point_gate_status_held":old_decision["original_historical_point_status"],
            "historical_source_forward_error_certified":False,
            "may_start_original_52":False,
            "new_dev_a_52_numerical_prerequisites_passed":numerical_ready,
            "new_dev_a_52_registry_preflight_receipt_sha256":digest(preflight) if dry_run else None,
            "new_dev_a_52_executor_launched_this_round":False,
            "new_dev_a_52_requires_separate_authorization":True,
            "new_dev_a_52_started_this_round":False,
            "scientific_06_5a_or_06_5b_qualification_evaluated":False,
            **HOLDS}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("protocol","evidence","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    args=parser.parse_args()
    result=report(args.protocol,args.evidence)
    with args.out.open("x") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write("\n")


if __name__=="__main__":
    main()
