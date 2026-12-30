#!/usr/bin/env python3
"""Audit the joint bound on frozen archival and freshly replayed witnesses."""
import argparse
from decimal import Decimal, ROUND_CEILING, localcontext
from fractions import Fraction
from hashlib import file_digest, sha256
from io import BytesIO
import json
import math
from pathlib import Path
from tarfile import open as open_tar

import numpy as np

from tdcii_v194_joint_whitening import endpoint_bound, float_upper, probe_geometry, self_check

REFERENCE = Path("results/research/route-b/v193-step065a-development-reference")
CHART_FILES = ("chart/chart.json", "factor/receipt.json", "dominance.json")
LIMITS = dict(total_relative=1e-10, whitening_relative=2e-11,
              source_relative_allocation=4e-11, arithmetic_relative_allocation=4e-11)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def decode(data):
    def unique(pairs):
        obj = {}
        for k,v in pairs:
            require(k not in obj, f"Duplicate key: {k}")
            obj[k] = v
        return obj
    return json.loads(data,object_pairs_hook=unique)


def decimal_bound(geometry, p):
    """Evaluate nonnegative numerators with a different rounding implementation."""
    with localcontext() as ctx:
        ctx.prec,ctx.rounding = 90,ROUND_CEILING

        def dec(value):
            x = Fraction(value)
            return Decimal(x.numerator)/Decimal(x.denominator)

        def root(value):
            return value.sqrt().next_plus() if value else Decimal(0)

        eps,k = dec(p["epsilon"]),dec(p["kappa"])
        h = [root(root(8*dec(x)/3)) for x in p["quartic_upper"]]
        d = [root(2*k)*eps*dec(x) for x in geometry.norm_upper]
        c = [dec(m)*(4*a**3+6*a*a*b+4*a*b*b+b**3)*3/4
             for m,a,b in zip(p["model_upper"],h,d,strict=True)]
        joint = eps*root(2*k*dec(geometry.lambda_upper)*sum(x*x for x in c))
        scalar = sum(x*y for x,y in zip(c,d,strict=True))
        q = Fraction(p["q_lower"])
        white = min(Fraction(joint),Fraction(scalar))/q+Fraction(p["solve_over_q"])
        return {"white":float_upper(white),
                "total":float_upper(white+Fraction(p["arithmetic_over_q"])+Fraction(p["source_over_q"]))}


def envelope(r, white, model_q=None):
    rad = Fraction(r["q_lower"])*(Fraction(white)+Fraction(r["arithmetic_upper_over_q"]))
    mid = Fraction(r["repaired_minus2cross_midpoint"])
    if model_q is None:
        return mid-rad,mid+rad
    return [math.nextafter(float(mid-rad+Fraction(model_q["low"])),-math.inf),
            math.nextafter(float(mid+rad+Fraction(model_q["high"])),math.inf)]


def close(a,b):
    return math.isclose(a,b,rel_tol=2e-13,abs_tol=0.0)


def bound(geometry, target, i, name, matrix=None):
    e = target["direction"][name]
    projection = target["per_projection"]
    require(all(x >= 0 for f in ("arithmetic_radius","input_map_radius") for x in projection[f]),
            "Negative projection error radius")
    q4 = [sum(map(Fraction,row)) for row in zip(
        projection["midpoint"],projection["arithmetic_radius"],projection["input_map_radius"],strict=True)]
    eps, model = target["factor_relative"],target["model_projection_upper"][i]
    if matrix:
        row = matrix["q_direction_by_model"][name]
        require(row["lower"] >= e["q_lower"], "Fresh q lower witness insufficient")
        model = list(map(max,zip(row["projection_upper"],model,strict=True)))
        eps = matrix["epsilon_direct_upper"]
    args = dict(epsilon=eps, kappa=target["foreground_ratio"], quartic_upper=q4,model_upper=model,
                q_lower=e["q_lower"],solve_over_q=e["two_limb_solve_upper_over_q"],
                arithmetic_over_q=e["arithmetic_upper_over_q"],source_over_q=0)
    out = endpoint_bound(geometry,**args)
    second = decimal_bound(geometry,args)
    require(close(out["whitening_upper_over_q"],second["white"]) and
            close(out["total_upper_over_q"],second["total"]), "Independent numerical bounds disagree")
    out["whitening_upper_over_q"] = max(out["whitening_upper_over_q"],second["white"])
    out["total_upper_over_q"] = max(out["total_upper_over_q"],second["total"])
    out["whitening_pass"] = out["whitening_upper_over_q"] <= LIMITS["whitening_relative"]
    out["total_pass"] = out["total_upper_over_q"] <= LIMITS["total_relative"]
    out["passed"] = all(out[k] for k in ("whitening_pass","total_pass","source_pass","arithmetic_pass"))
    return out,second



def panel(p, g, project_hash, read, center, controls, fresh_dir, matrix):
    prefix = "" if controls else "chart/"
    direction = "direction/" if controls else "contraction/directions/"
    names = (*[prefix + f for f in CHART_FILES], direction+"registration.json", direction+"receipt.json")
    data = [read(f) for f in names]
    chart, factor, dominance, reg, old = records = list(map(decode,data))
    hs = [sha256(x).hexdigest() for x in data]
    bank = p["rebuilt_source_manifest_sha256"]
    require(all((v["center"],v["bank"]) == (center,"A") for v in records)
            and factor["chart_receipt_sha256"] == dominance["chart_receipt_sha256"] == hs[0]
            and dominance["factor_receipt_sha256"] == hs[1]
            and reg["protocol_sha256"] == old["protocol_sha256"]
            and old["registration_sha256"] == hs[3]
            and chart["bank_manifest_sha256"] == dominance["bank_manifest_sha256"] == bank
            and chart["stationary_sha256"] == dominance["stationary_sha256"]
            and chart["array_sha256"]["probes"] == project_hash
            and chart["dimension"] == factor["dimension"] == p["dimension"]
            and chart["model_names"] == p["models"] and old["thresholds"] == reg["thresholds"] == LIMITS,
            f"{center}: archive lineage")
    if controls:
        require(reg["input_sha256"] == dict(zip(
            ("chart","factor","dominance","bank","gram"),(*hs[:3],bank,chart["fine_gram_sha256"]),strict=True)),
            "Control registration mismatch")
        q = decode((REFERENCE/"canaries"/center/"model-q.json").read_bytes())
        require(q["chart_receipt_sha256"] == hs[0], "Control q mismatch")
        model_q = {row["model"]: dict(q_lower=row["registered_q_lower"],low=row["independent_q_low"],
                                     high=row["independent_q_high"],passed=row["passed"])
                   for row in q["rows"] if row["family"] == "direction"}
    else:
        plan_sha = p["inputs_sha256"]["configs/research/route-b/v193-step065a/formal-executor.json"]
        carried_control = (center in p["control_centers"] and
                           digest(REFERENCE/"charts"/center/"A"/"chart/chart.json") == hs[0])
        require(reg["formal_plan_sha256"] == plan_sha
                and (chart["protocol_sha256"] == plan_sha or carried_control)
                and reg["source_bank_sha256"] == bank and reg["fine_gram_sha256"] == chart["fine_gram_sha256"],
                "Production registration mismatch")
        model_q = {k:v["direction"] for k,v in decode(read("contraction/model-geometry.json"))["rows"].items()}
    pd = dominance["stationary_positive_definite"]
    ref = factor["targets"]["combined"]["factor_refinement"]
    target = old["targets"]["combined"]
    require(pd["positive_definite"] is True and pd["dimension"] == p["dimension"]
            and 0 <= pd["preconditioned_covariance_residual_frobenius_upper"] < 1
            and pd["preconditioned_min_eigen_lower"] > 0
            and ref["factor_approx_error_interpretation"] ==
                "bound on ||F_ref^-1 F_exact-I||_F for F_ref=(factor_hi+factor_lo) in original scale"
            and target["factor_relative"] == ref["reference_left_relative_to_exact_factor_error_frobenius_upper"]
            and 0 <= target["inverse_left_defect"] ==
                ref["reference_inverse_preconditioner_residual_frobenius_upper"] < 1
            and target["foreground_ratio"] == dominance["certified_foreground_upper_ratio_fine"] == 1,
            "Covariance positivity, order or factor lineage failed")
    if matrix:
        raw = matrix["input_sha256"]
        require(matrix["center"] == center
                and matrix["matching_reconstructed_covariance"] is True
                and matrix["stationary_positivity"]["positive_definite"] is True
                and matrix["kappa"] == 1
                and all(raw[f] == h for f,h in zip(CHART_FILES,hs[:3],strict=True))
                and raw["chart/probes.npy"] == project_hash
                and set(matrix["q_direction_by_model"]) == set(p["models"]),
                "Independent matrix record does not bind the same factor or probe chart")
    fresh = None
    fresh_pins = None
    if fresh_dir and (fresh_dir/center/"receipt.json").exists():
        rr = fresh_dir/center/"registration.json"
        rp = fresh_dir/center/"receipt.json"
        fr = decode(rr.read_bytes())
        new = decode(rp.read_bytes())
        fresh_pins = {"registration":digest(rr),"receipt":digest(rp)}
        require(fr["input_sha256"] == dict(zip(CHART_FILES,hs[:3],strict=True))
                and new["registration_sha256"] == fresh_pins["registration"]
                and new["protocol_sha256"] == fr["protocol_sha256"] == p["sha256"]
                and new["thresholds"] == fr["thresholds"] == LIMITS
                and fr["bank_sha256"] == bank and fr["fine_gram_sha256"] == chart["fine_gram_sha256"]
                and new["center"] == fr["center"] == center, "Different fresh chart")
        fresh = new["targets"]["combined"]
        require(all(fresh[k] == target[k] for k in ("factor_relative","inverse_left_defect","foreground_ratio")),
                "Different fresh factor inputs")
    for doc in [old,*([new] if fresh else [])]:
        v = doc["targets"]["combined"]
        require(tuple(doc[k] for k in ("source_count","coefficient_batches","phase_rays","probes")) ==
                tuple(p[k] for k in ("sources","batches","phase_rays","probes"))
                and all(doc["known_answers"][k]["passed"] is True for k in ("triangular","projection"))
                and set(v["direction"]) == set(model_q) == set(p["models"])
                and len(v["model_projection_upper"]) == len(p["models"]), "Incomplete direction witness")
    rows = {}
    for i,name in enumerate(p["models"]):
        e,m = target["direction"][name],model_q[name]
        require(e["zero_increment_verified"] is True and m["passed"] is True
                and 0 < e["q_lower"] == m["q_lower"] <= m["low"] <= m["high"], "Invalid normalization")
        joint, second = bound(g,target,i,name)
        require(math.isclose(joint["factor_l1_upper_over_q"],e["factor_reference_upper_over_q"],rel_tol=1e-12)
                and e["whitening_pass"] == (e["whitening_upper_over_q"] <= LIMITS["whitening_relative"]),
                f"Original envelope did not reproduce: {center} {name}")
        row = dict(old_white=e["whitening_upper_over_q"], old_pass=e["whitening_pass"],
                   joint=joint, independent_decimal=second, signed_interval=envelope(e,joint["whitening_upper_over_q"],m))
        if fresh:
            f = fresh["direction"][name]
            require(f["q_lower"] == e["q_lower"] and f["zero_increment_verified"] is True,
                    "Fresh q or zero increment mismatch")
            a,b = [envelope(v,v["two_limb_solve_upper_over_q"]) for v in (e,f)]
            require(max(a[0],b[0]) <= min(a[1],b[1]), "Fresh contraction is disjoint")
            jj,dd = bound(g,fresh,i,name)
            row.update(local_joint=jj, local_decimal=dd, local_cross_interval_overlap=True,
                       local_signed_interval=envelope(f,jj["whitening_upper_over_q"],m))
            if matrix:
                jj,dd = bound(g,fresh,i,name,matrix)
                row.update(direct_factor_joint=jj, direct_factor_decimal=dd,
                           direct_factor_signed_interval=envelope(f,jj["whitening_upper_over_q"],m))
        rows[name]=row
    return dict(archive_receipt_sha256=hs[4], local_replay_sha256=fresh_pins, directions=rows)




def compare_terminal_intervals(ledger, staged, p):
    """Leave original receipts intact and check the subset of updated intervals."""
    require(ledger["protocol_sha256"] == p["sha256"]
            and ledger["original_thresholds"] == LIMITS, "Ledger is from a different protocol")
    archive = ledger["archived_original_snapshot"]
    originals = archive["old_terminal_model_endpoints"]
    require([x["id"] for x in archive["ledger"]] == p["frozen_centers"]
            and len(originals)*len(p["models"])*len(p["model_families"]) ==
                ledger["original_terminal_model_endpoints_verified"],
            "Incomplete or misordered terminal ledger")
    summary = {}
    for center, models in originals.items():
        q = staged[center]["directions"]
        require(set(models) == set(q) == set(p["models"]), "Wrong terminal model set")
        retained = cross_zero = 0
        for name, families in models.items():
            old = families["direction"]["old_interval"]
            lo,hi = q[name]["signed_interval"]
            require(old[0] <= lo <= hi <= old[1], "Archived signed interval was not refined")
            if "direct_factor_signed_interval" in q[name]:
                f_lo,f_hi = q[name]["direct_factor_signed_interval"]
                require(old[0] <= f_lo <= f_hi <= old[1], "Fresh interval disagrees with the old coordinate")
            retained += len(set(families)-{"direction"})
            cross_zero += lo <= 0 <= hi
        summary[center] = {
            "old_qualified_models": sum(v["old_passed"] for families in models.values() for v in families.values()),
            "recomputed_direction_intervals": len(models),
            "other_families_original_intervals_retained": retained,
            "follow_up_exact_contraction_if_unresolved": cross_zero,
            "supplemental_receipt_issued": False,
        }
    return summary


def run(args):
    p = decode(args.protocol.read_bytes())
    p["sha256"] = digest(args.protocol)
    require(p["schema"] == "tdcii-v194-step065a-joint-whitening-v1" and p["inherited_thresholds"] == LIMITS,
            "Wrong supplement protocol")
    for path, expected in p["inputs_sha256"].items():
        require(digest(Path(path)) == expected, f"Frozen input changed: {path}")
    main_protocol = Path("configs/research/route-b/v193-step065a/protocol.json")
    runner = decode(main_protocol.read_bytes())["physical_runner"]
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([
        runner["tail_projection_root"],runner["root_roles"]["diagnostic_projection"]])))
    probes = rng.standard_normal((p["probes"],p["dimension"]))[:,np.arange(p["dimension"])]
    probes /= np.linalg.norm(probes,axis=1,keepdims=True)
    buf = BytesIO()
    np.save(buf,probes,allow_pickle=False)
    probes_hash = sha256(buf.getvalue()).hexdigest()
    geometry = probe_geometry(probes)
    known = self_check()
    matrix = {}
    if args.matrix_proof:
        value = decode(args.matrix_proof.read_bytes())
        require(value["schema"] == "tdcii-v194-step065a-local-raw-matrix-verification-v1"
                and value["protocol_sha256"] == p["sha256"], "Wrong matrix proof protocol")
        for name,expected in value["implementation_sha256"].items():
            require(digest(Path("scripts/research/route-b")/name) == expected,
                    f"Matrix proof implementation changed: {name}")
        matrix = value["centers"]
    controls, staged = {}, {}
    for center in p["control_centers"]:
        def get(name):
            folder = "whitening" if name.startswith("direction/") else "charts"
            return (REFERENCE/folder/center/"A"/name).read_bytes()
        controls[center] = panel(p,geometry,probes_hash,get,center,True,args.local_replays,matrix.get(center))
    snapshot = next(n for n in p["inputs_sha256"] if n.endswith("snapshot-20261230-morning.tar.gz"))
    with open_tar(snapshot,"r:gz") as archive:
        members = archive.getnames()
        require(len(set(members)) == len(members), "Repeated archived members")
        members = set(members)
        for center in p["frozen_centers"]:
            lane = int(center[-3:])%2
            prefix = f"snapshot-20261230-morning/production/worker-{lane}/{center}/"
            def get(name):
                member = archive.getmember(prefix+name)
                require(member.isfile(), "Archived witness is not a regular file")
                return archive.extractfile(member).read()
            if prefix+"contraction/directions/receipt.json" not in members:
                continue
            for stage in ("chart","contraction"):
                c = decode(get(stage+"/checkpoint.json"))
                for name, expected in c["artifacts_sha256"].items():
                    if name.endswith(".json"):
                        require(sha256(get(stage+"/"+name)).hexdigest() == expected, "Wrong checkpoint hash")
            focus = center in p["failed_centers"]
            staged[center] = panel(p,geometry,probes_hash,get,center,False,
                                   args.local_replays if focus else None,matrix.get(center) if focus else None)
    require(set(p["failed_centers"]) <= set(staged), "Priority failures missing")
    return dict(schema="tdcii-v194-step065a-joint-whitening-direction-review-v1",
                protocol_sha256=p["sha256"], probe_sha256=probes_hash,
                spectral_row_sum_upper=float_upper(geometry.lambda_upper),known_answers=known,
                thresholds=LIMITS, controls=controls,development_a_snapshot=staged,
                missing_production_directions=sorted(set(p["frozen_centers"])-set(staged)),
                matrix_proof_sha256=digest(args.matrix_proof) if args.matrix_proof else None,
                ledger_sha256=digest(args.ledger) if args.ledger else None,
                terminal_comparison=compare_terminal_intervals(
                    decode(args.ledger.read_bytes()),staged,p) if args.ledger else None,
                expected_production_directions=6*len(p["frozen_centers"]),
                original_gate_retained=True,supplemental_receipt_issued=False,
                may_start_model_physical_retest=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--local-replays", type=Path)
    parser.add_argument("--matrix-proof", type=Path)
    parser.add_argument("--ledger", type=Path)
    args = parser.parse_args()
    result = run(args)
    with args.out.open("x") as file:
        json.dump(result,file,indent=2,allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
