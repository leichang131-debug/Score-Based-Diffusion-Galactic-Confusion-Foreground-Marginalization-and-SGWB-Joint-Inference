"""Independently verify emitted source rows and observed A/B differences."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def verify(plan_path,baseline_path,replacement,partition_roots,node_registration):
    plan=read(plan_path)
    baseline=read(baseline_path)
    base_by_file={r["file"]:r for r in baseline["rows"]}
    frozen=set(plan["frozen_replacement_files"])
    node_reference=read(node_registration)["delay_node_verification"]
    reference_pins=tuple((r["file"],r["source_count"]) for r in baseline["rows"])
    assert {k for k,_ in reference_pins}==frozen
    assert len(partition_roots)==6
    assert node_reference["scalar_delay_values"]==6144 and node_reference["nodes"]==3072
    assert sum(d["scalar_values_checked"] for d in node_reference["days"])==6144
    max_node_bound=max(d["split_error_outward_s"] for d in node_reference["days"])
    assert max_node_bound<=plan["implementation"]["delay_nodes"]["node_packing_limit_s"]
    bands={}
    whole_ids=set()
    whole_files=set()
    scalars=[]
    partitions={}
    controls=0
    for root in partition_roots:
        registration_path=root/"partition-registration.json"
        result_path=root/"partition-result.json"
        registration=read(registration_path)
        result=read(result_path)
        assert registration["protocol_sha256"]==result["protocol_sha256"]==digest(plan_path)
        assert registration["delay_node_verification"]==node_reference
        assert result["registration_sha256"]==digest(registration_path)
        assert result["delay_node_sha256"]==node_reference["packed_delay_sha256"]
        assert registration["legacy_sampling"]==plan["legacy_sampling"] and registration["sealed_streams"]==plan["sealed_streams"]
        partitions[root.name]={"registration_sha256":digest(registration_path),"result_sha256":digest(result_path)}
        for row in result["rows"]:
            name=row["file"]
            assert name in frozen and name not in whole_files
            whole_files.add(name)
            a,b=(root/f"producer-{side}"/name for side in ("a","b"))
            assert digest(a)==row["stable_a_sha256"] and digest(b)==row["stable_b_sha256"]
            with (
                np.load(replacement/"path-a"/name,allow_pickle=False) as prior,
                np.load(a,allow_pickle=False) as left,
                np.load(b,allow_pickle=False) as right,
            ):
                for key in ("source_ids","source_rows","columns"):
                    assert np.array_equal(left[key],right[key]) and np.array_equal(left[key],prior[key])
                source_ids=left["source_ids"]
                assert len(source_ids)==row["source_count"]==base_by_file[name]["source_count"]
                assert np.unique(source_ids).size==source_ids.size and not whole_ids.intersection(source_ids.tolist())
                whole_ids.update(source_ids.tolist())
                left_parts=np.concatenate((left["cosine"],left["sine"]),axis=1)
                right_parts=np.concatenate((right["cosine"],right["sine"]),axis=1)
            # Scale each row by its largest coefficient before norms to make
            # the verification insensitive to the very small strain units.
            magnitude=np.max(abs(right_parts),axis=1)
            assert np.all((magnitude>0) & np.isfinite(magnitude))
            numerator=np.linalg.norm((left_parts-right_parts)/magnitude[:,None],axis=1)
            denominator=np.linalg.norm(right_parts/magnitude[:,None],axis=1)
            delta=numerator/denominator
            observed=float(delta.max())
            from_report=row["max_geometry_difference_joint_relative"]
            assert abs(observed-from_report)<=64*np.finfo(float).eps*max(observed,from_report)
            gate=plan["validation"]["positive_scale_and_fallback"]["relative_gate"]
            bad=int(np.count_nonzero(delta>gate))
            assert bad==row["geometry_source_failures"]
            band=bands.setdefault(str(row["band_index"]),{"batches":0,"sources":0,"failed_sources":0,
                                                        "maximum_relative":0.,"worst_source_id":None})
            band["batches"]+=1
            band["sources"]+=len(source_ids)
            band["failed_sources"]+=bad
            if observed>band["maximum_relative"]:
                band["maximum_relative"]=observed
                band["worst_source_id"]=int(source_ids[int(delta.argmax())])
            controls+=len(row["scalar_reference_controls"])
            scalars.extend(x["compiled_vs_scalar_mp100_relative"] for x in row["scalar_reference_controls"])
    assert whole_files==frozen and len(whole_ids)==57251 and controls==len(scalars)==988
    return {"schema":"tdcii-v193-step065a-precise-delay-independent-source-files-v1",
            "independent_script_sha256":digest(Path(__file__)),"protocol_sha256":digest(plan_path),
            "node_reference_sha256":digest(node_registration),
            "partition_receipts":partitions,"all_batches":len(whole_files),"all_unique_sources":len(whole_ids),
            "by_band":dict(sorted(bands.items())),"scalar_mp_controls":controls,
            "reported_max_scalar_mp_relative":max(scalars),"all_worker_delay_nodes_identical":True,
            "max_packed_delay_upper_error_s":max_node_bound,"original_sha256_gate_passed":False,
            "held_out_physical_confirmation_opened":False,"new_observation_draws":0,
            "sealed_streams":plan["sealed_streams"],"legacy_sampling":plan["legacy_sampling"]}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan",type=Path,required=True)
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--replacement",type=Path,required=True)
    p.add_argument("--partition",type=Path,required=True,nargs="+")
    p.add_argument("--node-registration",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    r=verify(a.plan,a.baseline,a.replacement,a.partition,a.node_registration)
    with a.out.open("x") as f:
        json.dump(r,f,indent=2,allow_nan=False)
        f.write("\n")
