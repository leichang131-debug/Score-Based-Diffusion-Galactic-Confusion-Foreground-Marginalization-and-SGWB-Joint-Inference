#!/usr/bin/env python3
"""Independently replay projection gates and all informative tail denominator rows."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr


DEFAULT = Path("configs/research/route-b/v193-step064/protocol.json")
PARENT = Path("results/research/route-b/v193-step063/independent-verification.json")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def audit(protocol,numerical,physical):
    cfg = read(protocol)
    limits = cfg["acceptance"]
    design,physical_design = (read(path/"projection-design.json") for path in (numerical,physical))
    require(design == physical_design and design["protocol_sha256"]==digest(protocol),
            "The projection controls used different exact inputs")
    numerical_receipt = read(numerical/"projection.json")
    physical_receipt = read(physical/"projection-physical.json")
    parent = read(PARENT)
    p_hash = digest(protocol)
    slots = list(parent["centers"])
    require(numerical_receipt["protocol_sha256"]==p_hash==physical_receipt["protocol_sha256"],
            "Frozen projection protocol changed")
    require(list(numerical_receipt["centers"])==slots==list(physical_receipt["centers"]),
            "Missing inherited dense projection center")
    require(numerical_receipt["design_sha256"]==digest(numerical/"projection-design.json")
            ==physical_receipt["design_sha256"]==digest(physical/"projection-design.json"),
            "Projection design witness changed")
    module = Path(__file__).with_name("tdcii_v193_step064_projection.py")
    runner = Path(__file__).with_name("verify-tdcii-v193-step064-projection.py")
    require(numerical_receipt["projection_module_sha256"] == digest(module)
            == physical_receipt["projection_module_sha256"]
            and numerical_receipt["script_sha256"]==digest(runner)==physical_receipt["script_sha256"],
            "Projection implementation differs from the evidence")
    a,b = numerical/"projection-witness.npz",physical/"projection-physical-witness.npz"
    require(numerical_receipt["witness_sha256"]==digest(a) and physical_receipt["witness_sha256"]==digest(b),
            "Projection raw witness changed")
    require(numerical_receipt["numerical_control"]==physical_receipt["numerical_control"],
            "Synthetic normalization control differs")
    toy = numerical_receipt["numerical_control"]
    abs_gap=np.max(np.abs(np.subtract(toy["quadrature_moments_0_through_4"],toy["exact_moments"])))
    require(abs_gap<=limits["normalized_small_quadrature_abs_max"] and toy["passed"],
            "Synthetic projected marginal did not integrate/moment-match")
    compact = {}
    with np.load(a,allow_pickle=False) as current,np.load(b,allow_pickle=False) as forward:
        for slot in slots:
            key=slot+"__"
            projected=current[key+"density_projected"]
            conditional=current[key+"density_conditional"]
            grad=current[key+"ACC_gradient"]
            fd=current[key+"ACC_gradient_finite_difference"]
            gap=float(np.max(np.abs(projected-conditional)))
            gradient=float(np.max(np.abs(fd-grad[None,:])))
            numeric=numerical_receipt["centers"][slot]
            require(gap==numeric["independent_schur_joint_nat_max"]
                    and numeric["zero_correction_exact"] and numeric["passed"]
                    and np.isfinite(projected).all() and projected.shape==(numeric["fixed_raw_y_obs_count"],)
                    and fd.shape==(2,len(projected))
                    and gradient<=limits["fixed_y_derivative_abs_nat_per_u_max"]
                    and gap<=limits["zero_correction_nat_max"],
                    f"{slot} exact Schur density or fixed-y derivative does not pass")
            h0,hs,hr,hcross=forward[key+"H_decomposition"]
            stats=physical_receipt["centers"][slot]
            require(abs(h0-hs-hr-2*hcross)<=limits["tensor_contraction_relative_max"]*abs(h0)
                    and np.min([hs,hr,hcross])>=0 and np.isclose(stats["ideal_retained_H_fraction"],hs/h0)
                    and stats["passed"],f"{slot} projection cumulant decomposition does not close")
            gauss=forward[key+"contrast_covariance"]
            require(np.max(np.abs(gauss.diagonal()-1)) <= limits["moment_relative_max"],
                    f"{slot} contrast normalization failed")
            counts={}
            pairs=(("tail_D","tail_D"),("tail_qproj","tail_executable_doublet_projection"),
                   ("tail_P","tail_physical_P"),("tail_Pideal","tail_ideal_physical_marginal_lift"))
            for keyarray,report_key in pairs:
                draws = forward[key+keyarray]
                expected = cfg["projection"]["physical_tail_draws"] if keyarray in ("tail_P","tail_Pideal") else cfg["projection"]["tail_draws"]
                require(draws.shape==(expected,len(gauss)) and np.isfinite(draws).all(),
                        f"{slot}/{keyarray} tail denominator changed")
                counts[keyarray]={}
                for p in cfg["projection"]["tail_probs"]:
                    registered=stats[report_key][str(p)]
                    z=registered["gaussian_threshold"]
                    n=np.sum(np.abs(draws)>z,axis=0)
                    require(abs(2*ndtr(z)-(1+p))<=1e-12 and np.array_equal(n,registered["count"])
                            and np.array_equal(n/expected,registered["probability"])
                            and registered["draws"]==expected,
                            f"{slot}/{keyarray} tail threshold or count changed")
                    counts[keyarray][str(p)]={"draws":expected,"event_count_all_24":int(n.sum())}
            compact[slot]={"schur_difference_nat":gap,"fixed_y_gradient_error_nat":gradient,
                           "ideal_retained_H_fraction":float(hs/h0),"binomial_tail_denominators":counts}
    return {"passed":True,"projection_numerical_sha256":digest(numerical/"projection.json"),
            "projection_physical_sha256":digest(physical/"projection-physical.json"),
            "checked_center_count":len(slots),"center_checks":compact}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=DEFAULT)
    parser.add_argument("--numerical",type=Path,required=True)
    parser.add_argument("--physical",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    opts=parser.parse_args()
    value=audit(opts.protocol,opts.numerical,opts.physical)
    with opts.out.open("x") as f:
        json.dump(value,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
