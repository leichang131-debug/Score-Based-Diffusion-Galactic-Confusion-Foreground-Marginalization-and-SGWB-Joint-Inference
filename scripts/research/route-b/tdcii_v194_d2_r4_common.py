"""Stage binding and fixed per-block budget arithmetic for synthetic D2 round four."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from tdcii_v194_d2_r2_common import adam_bounds, digest, read_json, require, write_json


PROTOCOL_SHA256 = "3ab7e9cd467d5a179f2be76df3677ef56157fc8ead6965df47c1bab446904f82"
FILES = {
    "feasible": "verify-tdcii-v194-d2-r4-feasible.py",
    "gram": "verify-tdcii-v194-d2-r4-gram.py",
    "runner": "verify-tdcii-v194-d2-r4-runner.py",
    "selection": "tdcii_v194_d2_r4_selection.py",
}
ARMS = ("stratified_symmetric", "stratified_one_sided")


def load_protocol(path):
    require(digest(path) == PROTOCOL_SHA256, "D2 round four protocol fingerprint differs")
    protocol = read_json(path)
    for name, fingerprint in protocol["input_sha256"].items():
        require(digest(name) == fingerprint, f"Changed D2 round four input {name}")
    return protocol


def stream_key(protocol, role):
    require(role in ("gram", "development", "confirmation"), "Unregistered D2 round four stream")
    return [protocol["streams"]["root"], protocol["streams"][role]]


def rng_for(protocol, role):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(stream_key(protocol,role))))


def block_budget(q, b, masks, target, raw_norm, caps):
    """Match each fit-only block once, under its own scaled coefficient ceiling."""
    blocks = {"weak","strong","other"}
    require(all(set(m)==blocks for m in (masks,target,raw_norm,caps)), "Incomplete budget partition")
    q, b = np.asarray(q,dtype=np.float64), np.asarray(b,dtype=np.float64)
    require(q.shape==b.shape and q.ndim==2 and q.shape[1]==256 and np.isfinite(q).all()
            and np.isfinite(b).all() and (q>=0).all(), "Invalid fit budget rows")
    require(all(m.dtype==np.bool_ and m.shape==(256,) for m in masks.values())
            and np.all(np.stack(list(masks.values())).sum(0)==1), "Overlapping budget masks")
    center=np.maximum(np.square(b).sum(1,keepdims=True),1.e-12)
    out={}
    for block, mark in masks.items():
        wanted, actual, cap=(float(v[block]) for v in (target,raw_norm,caps))
        require(all(math.isfinite(v) and v>=0. for v in (wanted,actual,cap)), "Nonfinite budget arguments")
        maximum=float(np.max(center*q[:,mark])) if mark.any() else 0.
        ask=wanted/actual if actual else 0.
        allowable=float(np.nextafter(cap/maximum,0.)) if maximum else 0.
        scale=min(ask,allowable)
        require(scale*maximum<=cap*(1.+8*np.finfo(float).eps), "Block exceeds its frozen cap")
        out[block]={"scale":scale,"requested_scale":ask,"maximum_scale":allowable,
                    "cap_limited":ask>allowable,"initial_gradient_norm":scale*actual,
                    "reference_gradient_norm":wanted,"raw_gradient_norm":actual,
                    "zero_raw_gradient_could_not_match":actual==0. and wanted>0.,
                    "fit_scale_q_max":scale*maximum}
    return out


def bound_receipt(path, protocol, kind):
    data=read_json(path)
    require(data["protocol_sha256"]==PROTOCOL_SHA256 and data["held"]==protocol["held"]
            and data["implementation_sha256"]==digest(Path(__file__).parent/FILES[kind])
            and data["passed"] is True, f"Invalid {kind} receipt")
    return data


def validate_feasibility(path, protocol, policy):
    data=bound_receipt(path,protocol,"feasible")
    require(data["policy"]==policy and isinstance(data["effective_weak_budget_sufficient"],bool),
            "Wrong D2 feasibility policy")
    eligible=data["eligible_arms"]
    require(len(set(eligible))==len(eligible) and set(eligible)<=set(ARMS)
            and bool(eligible)==data["effective_weak_budget_sufficient"], "Inconsistent weak readiness arm list")
    if policy=="original":
        require(data["gram_sha256"] is None, "Original coefficient test must precede Gram expansion")
    return data


def validate_gram(path, protocol):
    path=Path(path)
    before_path=path.parent/"original.json"
    before=validate_feasibility(before_path,protocol,"original")
    require(before["effective_weak_budget_sufficient"] is False, "Gram expansion not required")
    data=bound_receipt(path,protocol,"gram")
    require(data["stream_key"]==stream_key(protocol,"gram")
            and data["original_feasibility_sha256"]==digest(before_path)
            and data["old_historical_gate_passed"] is False, "Changed Gram scope or previous verdict")
    return data


def advance_record(protocol, bundle):
    bundle=Path(bundle)
    first=validate_feasibility(bundle/"original.json",protocol,"original")
    policy="original"
    effective=first
    matches={"original.json":digest(bundle/"original.json")}
    if not first["effective_weak_budget_sufficient"]:
        policy="anisotropic"
        validate_gram(bundle/"gram.json",protocol)
        effective=validate_feasibility(bundle/"anisotropic.json",protocol,policy)
        matches.update({name:digest(bundle/name) for name in ("gram.json","anisotropic.json")})
        require(effective["gram_sha256"]==matches["gram.json"], "Expanded budget is unbound")
    require(effective["effective_weak_budget_sufficient"] is True, "Weak block update gate failed; development sealed")
    pins={name:digest(Path(__file__).parent/name) for name in (FILES["runner"],FILES["selection"],Path(__file__).name)}
    return {"schema":"tdcii-v194-d2-round4-advance-v1","protocol_sha256":PROTOCOL_SHA256,"policy":policy,
            "caps":protocol["budget"][f"{policy}_caps"],"bound_receipts":matches,
            "eligible_arms":effective["eligible_arms"],"code_sha256":pins,"held":protocol["held"]}


def validate_advance(path, protocol):
    path=Path(path)
    saved=read_json(path)
    require(saved==advance_record(protocol,path.parent),"Changed D2 round four development advance")
    return saved


def validate_selection(path, protocol, advance):
    from tdcii_v194_d2_r4_selection import selection_record
    path, advance=Path(path),Path(advance)
    selected=read_json(path)
    require(path.parent.resolve()==advance.parent.resolve() and selected==selection_record(protocol,advance),
            "Changed D2 round four candidate lock")
    require(selected["confirmation_allowed"] is True, "Independent synthetic confirmation remains sealed")
    return selected
