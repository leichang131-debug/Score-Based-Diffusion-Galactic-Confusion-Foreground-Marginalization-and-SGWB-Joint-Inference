#!/usr/bin/env python3
"""Check a directional common-label envelope for fixed-pi fourth-tensor fitting."""

from __future__ import annotations

import argparse
from fractions import Fraction
from itertools import product
import math
from pathlib import Path
import runpy

import numpy as np

from tdcii_v194_d2_r4_common import (
    digest, load_protocol, require, rng_for, stream_key, validate_feasibility, write_json,
)


SCRIPTS = Path("scripts/research/route-b")
ROUND2 = SCRIPTS / "verify-tdcii-v194-d2-r2-gram.py"
ROUND3 = SCRIPTS / "verify-tdcii-v194-d2-r3-gram.py"
BLOCKS = SCRIPTS / "verify-tdcii-v194-d2-stability-gram.py"
ARMS = ("stratified_symmetric", "stratified_one_sided")


def fourth_roster(rank):
    weak = np.zeros(2*rank, dtype=bool)
    weak[[0, 2, rank, rank+2]] = True
    return weak, (0, 2)


def false_if_changed(checker, message):
    try:
        checker()
    except ValueError as exc:
        return {"rejected": True, "reason": str(exc)}
    raise ValueError(message)


def sqrt_upper(x, helper):
    return helper["upper_root"](x)


def normalize_tensor_block(x, radius, helper):
    sqnorm = helper["inner"](x, x)
    size = sqrt_upper(sqnorm, helper)
    require(size > 0, "Missing declared source-side fourth-tensor direction")
    multiplier = helper["exact"](radius) / helper["exact"](size)
    return tuple(multiplier*a for a in x)


def mode_atoms(atoms, mode, helper, rng):
    if mode == "common":
        return helper["combo"](atoms, (1, 1))
    if mode == "contrast":
        if atoms[0] == atoms[1]:
            return helper["atom"]((Fraction(), Fraction(1)))
        return helper["combo"](atoms, (1, -1))
    if mode == "rotated_source":
        a = float(rng.uniform(.2, 1.35))
        return helper["atom"](tuple(map(helper["exact"], (math.cos(a), math.sin(a)))))
    raise ValueError(f"Unknown source direction {mode}")


def regime_cap(protocol):
    rules = protocol["gram"]
    caps = protocol["budget"]["anisotropic_caps"]
    weak = rules["weak_scaled_coefficient_ceiling"]
    complement = rules["complement_scaled_coefficient_ceiling"]
    require(caps == {"weak":weak,"strong":complement,"other":complement},
            "Training block coefficients differ from the unilateral Gram proof")
    return float(weak),float(complement)


def envelope_radii(rules, tau):
    # Prospective synthetic source-channel radii. Do not estimate these from
    # fitted residuals or reuse this asymmetric guarantee for physical labels.
    return tuple(np.nextafter(tau*rules[name], 0.).item()
                 for name in ("weak_relative_radius", "complement_relative_radius"))


def bounded_envelope(x, pair_weak, radii, helper):
    inner, exact = helper["inner"], helper["exact"]
    norms = [sum((inner(h,h) for i,h in enumerate(x) if (i in pair_weak)==is_weak), Fraction())
             for is_weak in (True, False)]
    require(all(sq <= exact(radius)**2 for sq,radius in zip(norms,radii,strict=True)),
            "Independent source-channel radius exceeded")
    return norms


def certify_geometry(g, atoms, weak, helper):
    rank = len(weak)//2
    require(np.array_equal(weak[:rank],weak[rank:]),
            "Fourth-tensor perturbation cap requires complete two-atom blocks")
    require(np.max(np.abs(g[np.ix_(weak,~weak)])) == 0.,
            "Source-side weak/complement budget requires the registered separated fourth-tensor support")
    require(np.allclose(g,g.T,rtol=0.,atol=1e-16), "Gram is not symmetric")
    inner = helper["inner"]
    # Each support block repeats the same two exact binary64-coordinate atoms.
    # Use a rational row-norm inequality for their exact fourth Gram matrix.
    upper = max(sum((abs(inner(x,y)) for y in atoms), Fraction()) for x in atoms)
    outward = np.nextafter(float(upper),np.inf).item()
    for block in (weak,~weak):
        require(float(np.max(np.abs(g[np.ix_(block,block)]).sum(axis=1)))
                <= outward+4*np.finfo(float).eps, "Computed Gram disagrees with the exact block envelope")
    return outward,outward


def robust_energy(radii, norm_bounds, caps, helper):
    exact = helper["exact"]
    return sum(((1+exact(bound)*exact(cap))*exact(radius)**2
                for bound,cap,radius in zip(norm_bounds,caps,radii,strict=True)), Fraction())


def storage_and_observed_energy(weak, q, clean_rows, changed_rows, source, label_spill, atoms, helper):
    exact = helper["exact"]
    rank = len(weak)//2
    lifted = helper["projected_energy"](atoms, label_spill)
    exact_delta = [tuple(exact(y)-exact(x) for x,y in zip(old,new,strict=True))
                   for old,new in zip(clean_rows,changed_rows,strict=True)]
    source_delta = [helper["project"](atoms,h) for h in source]
    def label_energy(rows):
        return sum((exact(q[a])*coordinate**2
                    for i,pair in enumerate(rows) for a,coordinate in zip((i,i+rank),pair,strict=True)),
                   Fraction())
    # The contracted label representation accounts for correlated source errors
    # and for the separate error caused by storing the two label vectors.
    joint_storage = sqrt_upper(lifted + label_energy(label_spill), helper)
    actual_supported_norm_squared = helper["projected_energy"](atoms, exact_delta)
    actual_energy = sqrt_upper(actual_supported_norm_squared+label_energy(exact_delta), helper)
    exact_source_energy = sqrt_upper(sum((helper["inner"](h,h) for h in source), Fraction())
                                     + label_energy(source_delta), helper)
    return joint_storage, actual_energy, exact_source_energy


def coefficients(b0, b1, weak, caps, mode):
    floor = 1e-12
    full0, full1 = (max(float(b @ b),floor) for b in (b0,b1))
    limits = np.where(weak,caps[0],caps[1])

    def shape(b):
        weights = np.zeros_like(b)
        for mask in (weak,~weak):
            z = b[mask]**2
            local_floor = max(float(z.mean()), floor)
            weights[mask] = local_floor/np.maximum(z,local_floor)
        return weights

    raw0, raw1 = (shape(b) for b in (b0,b1))
    if mode == "fixed_W":
        weight = limits * raw0 / max(full0,full1)
        return full0*weight, full1*weight
    require(mode == "recomputed_W", "Unregistered coefficient policy")
    return raw0*limits,raw1*limits


def fit(g, cap, b, q, weak, arm, geom, probes, r3, routines, tolerance):
    rank = len(b)//2
    m = np.zeros_like(b)
    hinge = weak if arm == ARMS[1] else np.zeros_like(weak)
    for i in np.flatnonzero(np.any(b.reshape(2,rank) != 0., axis=0)):
        ix = (i,i+rank)
        m[list(ix)] = r3["pair_optimum"](g[np.ix_(ix,ix)], b[list(ix)], q[list(ix)],
                                         cap[list(ix)], hinge[list(ix)])
    require(np.all((0. <= m)&(m <= cap)), "Decimal solution outside the registered box")
    projection = g@m
    residual = projection-b
    force = q*np.where(hinge,np.maximum(residual,0.),residual)
    gradient = residual + g.T@force
    normalizer = max(float(np.max(np.abs(b))),float(np.max(np.abs(g.T)@(q*np.maximum(np.abs(projection),np.abs(b))))),1e-12)
    stationarity = np.where(m == 0., np.minimum(gradient,0.),np.where(m == cap,np.maximum(gradient,0.),gradient))
    kkt = float(np.max(np.abs(stationarity))) / normalizer
    require(kkt <= tolerance,"Rounded KKT disagreement exceeds original relative tolerance")
    tensor = routines["tensor"](geom,m)
    direct = routines["projections"](geom,tensor)
    scale = max(float(np.max(np.abs(projection))),1e-300)
    mismatch = float(np.max(np.abs(direct-projection)))/scale
    require(mismatch <= tolerance,"Direct fourth-tensor projections disagree with Gram")
    return (tensor,routines["projections"](probes,tensor),m,residual,kkt,mismatch)


def compare(protocol, case, witness, caps, policy, arm, g, weak, geom, probes,
            limits, b0, b1, label_spill, atoms, radii, tau, target, base, r3, routines):
    rules=protocol["gram"]
    q0,q1=coefficients(b0,b1,weak,caps,policy)
    coefficient_caps=np.where(weak,caps[0],caps[1])
    require(np.max(np.maximum(q0,q1)-coefficient_caps) <=
            8.*np.finfo(float).eps * max(caps), "Actual effective coefficient exceeded certified block cap")
    norm_bounds=certify_geometry(g,atoms,weak,base)
    robust=sqrt_upper(robust_energy(radii,norm_bounds,caps,base),base)
    joint_rounding, reached_energy, precise_source_energy = storage_and_observed_energy(
        weak,q1,case[0],case[1],witness,label_spill,atoms,base)
    require(joint_rounding <= rules["weighted_storage_relative_radius"]*tau,
            "Lifted correlated label-rounding radius exceeded")
    numerical_slack=rules["subspace_roundoff_fraction"]*tau
    require(reached_energy <= precise_source_energy+joint_rounding+8*np.finfo(float).eps*tau,
            "Source and rounded label energy enclosure disagreed")
    require(precise_source_energy <= robust+8*np.finfo(float).eps*tau,
            "Directional label witness exceeded deterministic block envelope")
    tolerance=protocol["d2"]["tensor_relative"]
    model0=fit(g,limits,b0,q0,weak,arm,geom,probes,r3,routines,tolerance)
    same=fit(g,limits,b0,q1,weak,arm,geom,probes,r3,routines,tolerance)
    model1=fit(g,limits,b1,q1,weak,arm,geom,probes,r3,routines,tolerance)
    norm=lambda a: float(np.linalg.norm(a))
    clean_bias=norm(model0[0]-target)
    drift=norm(same[0]-model0[0])
    observable=norm(model1[0]-model0[0])
    same_change=norm(model1[0]-same[0])
    trace=float(abs(np.sum(model1[2]-model0[2])))
    probe_diff=float(np.max(np.abs(model1[1]-model0[1])))
    robust_certificate=robust+joint_rounding+numerical_slack+drift
    box_switch=int(np.count_nonzero(((model1[2]==0)|(model1[2]==limits))!=
                                    ((model0[2]==0)|(model0[2]==limits))))
    hinge_switch=int(np.count_nonzero(weak&((model0[3]>0)!=(model1[3]>0)))) if arm==ARMS[1] else 0
    checks={
        "clean_tensor": bool(clean_bias <= numerical_slack),
        "same_metric_energy": bool(same_change <= reached_energy+numerical_slack),
        "original_budget": bool(robust_certificate <= tau and observable <= tau and probe_diff <= tau),
    }
    return {"arm":arm,"weight_policy":policy,"observable_tolerance":tau,
            "maximum_scaled_weak_coefficient":float(max(np.max(q0[weak]),np.max(q1[weak]))),
            "maximum_scaled_complement_coefficient":float(max(np.max(q0[~weak]),np.max(q1[~weak]))),
            "robust_certificate":robust_certificate,"joint_label_rounding_radius":joint_rounding,
            "observed_weight_change_drift":drift,"observable_tensor_change":observable,
            "observable_probe_change":probe_diff,"observable_double_trace_change_diagnostic":trace,
            "conditional_projected_label_energy_upper":reached_energy,
            "label_witness_energy_upper":precise_source_energy,"clean_tensor_bias":clean_bias,
            "box_switches":box_switch,"weak_hinge_switches":hinge_switch,
            "kkt_relative_error":max(x[4] for x in (model0,same,model1)),
            "direct_tensor_relative_error":max(x[5] for x in (model0,same,model1)),
            "checks":checks,"passed":all(checks.values())}


def source_witness(atoms, mode, radii, sign, helper, rng):
    assert sign in (-1,1)
    zero=tuple(Fraction() for _ in range(16))
    x=[zero for _ in range(4)]
    for block, target in (((0,2),radii[0]),((1,3),radii[1])):
        # Single recorded direction per source block. Signs are flipped in both
        # directions, preserving correlation in the input to all coefficients.
        chosen = block[0 if mode!="rotated_source" else 1]
        x[chosen] = normalize_tensor_block(mode_atoms(atoms,mode,helper,rng),sign*target,helper)
    return tuple(x)


def registered_case(protocol, name, angle, strength, face, rng, base, r3, routines):
    spec,rules=protocol["d2"],protocol["gram"]
    rank=spec["rank_per_group"]
    weak,pair_weak=fourth_roster(rank)
    cap_pair=np.array([.45,.55])*2*spec["lambda"]*np.nextafter(spec["delta_cap"],0.)**4
    cap=np.repeat(cap_pair,rank)
    values=rng.uniform(.017,.081,(4,2))
    values[list(pair_weak)] *= 1e-5
    if strength=="weak":
        values[[1,3]]=0.
    if strength=="strong":
        values[list(pair_weak)]=0.
    if face=="lower":
        values[0,0]=0.
    elif face=="upper":
        values[0,0]=cap_pair[0]
    atoms=base["block_atoms"](angle)
    exact=base["exact"]
    clean=tuple(base["combo"](atoms,tuple(map(exact,mass))) for mass in values)
    sqnorm=sum((base["inner"](k,k) for k in clean),Fraction())
    tau=max(rules["abs_limit"],np.nextafter(rules["relative_limit"]*base["lower_root"](sqnorm),0.).item())
    radii=envelope_radii(rules,tau)
    caps=regime_cap(protocol)
    flat_target = np.array([[float(q) for q in k] for k in clean])
    target = np.zeros((rank,2,2,2,2))
    target[:len(clean)] = flat_target.reshape(-1,2,2,2,2)
    reference_rounding = base["upper_root"](sum(((exact(value)-reference)**2
               for rounded_block,exact_block in zip(flat_target,clean,strict=True)
               for value,reference in zip(rounded_block,exact_block,strict=True)), Fraction()))
    require(reference_rounding <= rules["subspace_roundoff_fraction"]*tau,
            "Synthetic clean reference rounding exceeds independent arithmetic allowance")
    axes,g=base["make_frame"](rank,angle)
    orthogonality=float(np.max(np.abs(axes @ axes.transpose(0,2,1)-np.eye(rank))))
    require(orthogonality<=spec["orthogonality_abs"],"Group orthogonality changed")
    geom=routines["direct_pair_blocks"](axes.reshape(2*rank,-1),rank)
    probes=routines["probe_directions"](rng,2*rank).reshape(-1,2,rank).transpose(0,2,1)
    witnesses=[]
    for mode,sign in product(("common","contrast","rotated_source"),(-1,1)):
        h=source_witness(atoms,mode,radii,sign,base,rng)
        energy=bounded_envelope(h,pair_weak,radii,base)
        old,changed,spill=base["labels_and_roundoff"](atoms,clean,h)
        b0,b1=(base["to_solver_labels"](x,rank) for x in (old,changed))
        args=(protocol,(old,changed),h,caps)
        branches=[compare(*args,policy,arm,g,weak,geom,probes,cap,b0,b1,spill,atoms,radii,tau,
                          target,base,r3,routines)
                  for policy,arm in product(rules["normal_equation_modes"],ARMS)]
        for branch in branches:
            branch["explicit_target_storage_bound"] = reference_rounding
            branch["checks"]["clean_tensor_with_storage"] = (
                branch["clean_tensor_bias"] + reference_rounding <= rules["subspace_roundoff_fraction"]*tau)
            branch["passed"] = all(branch["checks"].values())
        witnesses.append({"mode":mode,"sign":sign,"weak_radius":radii[0],"complement_radius":radii[1],
                          "actual_source_weak_norm":sqrt_upper(energy[0],base),
                          "actual_source_complement_norm":sqrt_upper(energy[1],base),
                          "branches":branches,"passed":all(row["passed"] for row in branches)})
    return {"name":name,"angle":angle,"strength":strength,"face":face,"observable_tolerance":tau,
            "witnesses":witnesses,"passed":all(x["passed"] for x in witnesses)}


def negatives(protocol, base):
    spec,rules=protocol["d2"],protocol["gram"]
    rank=spec["rank_per_group"]
    weak,pairs=fourth_roster(rank)
    tau=rules["abs_limit"]
    radii=envelope_radii(rules,tau)
    caps=regime_cap(protocol)
    atoms=base["block_atoms"](rules["moderate_angle"])
    zero=tuple(Fraction() for _ in range(16))
    source=(normalize_tensor_block(base["combo"](atoms,(1,-1)),tau/2,base),zero,zero,zero)
    _,gram=base["make_frame"](rank,rules["moderate_angle"])
    norm_bounds=certify_geometry(gram,atoms,weak,base)
    unconstrained=robust_energy((tau/2,radii[1]),norm_bounds,caps,base)
    compromised=gram.copy()
    compromised[rank,1]=compromised[1,rank]=.125
    return {
        "historical":base["analytic_historical_failure"](rules),
        "round2_refusals":base["refusals"](rules),
        "unresolved_weak_error_refused":false_if_changed(
            lambda: bounded_envelope(source,pairs,radii,base),
            "Unresolved weak error was accepted"),
        "same_global_envelope_without_directional_certificate_refused":false_if_changed(
            lambda: require(sqrt_upper(unconstrained,base) <= tau,
                            "Unresolved weak-axis uncertainty exceeds original Gram budget at registered scaled coefficient"),
            "High weak multiplier accepted without independent accuracy certificate"),
        "overlapping_blocks_refused":false_if_changed(
            lambda: certify_geometry(compromised,atoms,weak,base),
            "Disjoint certificate left enabled on changed support"),
    }


def run(protocol):
    base=runpy.run_path(str(ROUND2))
    r3=runpy.run_path(str(ROUND3))
    routines=runpy.run_path(str(BLOCKS))
    rules=protocol["gram"]
    rng=rng_for(protocol,"gram")
    cases=[(f"{strength}_{geometry}",angle,strength,"interior")
           for (geometry,angle),strength in product(
               zip(("orthogonal","overlap","near_singular","duplicate"),rules["angles"],strict=True),
               ("weak","mixed","strong"))]
    cases.extend((("weak_overlap_lower_face",rules["moderate_angle"],"weak","lower"),
                  ("mixed_overlap_upper_face",rules["moderate_angle"],"mixed","upper")))
    rows=[registered_case(protocol,*arg,rng,base,r3,routines) for arg in cases]
    witnesses=[w for case in rows for w in case["witnesses"]]
    branches=[branch for w in witnesses for branch in w["branches"]]
    denial=negatives(protocol,base)
    faces=sum(x["box_switches"]>0 for x in branches)
    hinges=sum(x["weak_hinge_switches"]>0 for x in branches)
    require(faces and hinges,"Frozen suite did not reach box and hinge switches")
    return {"scope":"fixed_pi_directionally_certified_synthetic_inputs_only",
            "stream_key":stream_key(protocol,"gram"),"held":protocol["held"],
            "old_historical_gate_passed":False,"negative_controls":denial,
            "cases":rows,"counts":{"cases":len(rows),"witnesses":len(witnesses),"branches":len(branches),
                                   "face_switch_branches":faces,"hinge_switch_branches":hinges},
            "peak_certificate_ratio":max(x["robust_certificate"]/x["observable_tolerance"] for x in branches),
            "passed":all(row["passed"] for row in rows)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,required=True)
    parser.add_argument("--feasibility",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    protocol=load_protocol(args.protocol)
    require(args.feasibility.parent.resolve()==args.out.parent.resolve(),
            "Directional Gram must retain original budget feasibility in the same bundle")
    original=validate_feasibility(args.feasibility,protocol,"original")
    require(original["effective_weak_budget_sufficient"] is False,
            "The original budget is adequate, so the conditional directional Gram stream stays sealed")
    answer=run(protocol)
    answer["original_feasibility_sha256"]=digest(args.feasibility)
    answer["physics_labels_certified"]=False
    answer["protocol_sha256"]=digest(args.protocol)
    answer["implementation_sha256"]=digest(Path(__file__))
    write_json(args.out,answer)


if __name__=="__main__":
    main()
