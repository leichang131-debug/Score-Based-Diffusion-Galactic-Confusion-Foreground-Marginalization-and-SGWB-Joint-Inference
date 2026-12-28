#!/usr/bin/env python3
"""Replay frozen 00/01 exchange records with split spatial and delay geometry."""
import argparse
from pathlib import Path
import platform
import runpy
import subprocess
from time import perf_counter

import mpmath as mp
import numpy as np
from Triangle.Constants import C

from tdcii_precise_spatial_nodes import PreciseSpatialFiniteArm, oracle_terms, spatial_snapshot


SCRIPTS = Path("scripts/research/route-b")
PROTOCOL = Path("configs/research/route-b/v193-step065a/spatial-whitening-recheck.json")
PRIOR = Path("results/research/route-b/v193-step065a-precise-delay")
DEFAULT_BANKS = Path("data/processed/tdcii/v193-065a-precise-delay-reference")
LEGACY = Path("results/research/route-b/v193-step065a-rebuilt-equivalence/independent-coefficients.json")
SPATIAL_ORACLE = SCRIPTS/"audit-tdcii-v193-step065a-historical-spatial.py"
BASE = runpy.run_path(str(SCRIPTS/"rebuild-tdcii-v193-step065a-stable-response.py"))
ARCHIVE,REFERENCE = BASE["ARCHIVE"],BASE["REFERENCE"]
digest,load,write,require = (BASE[x] for x in ("digest","load","write","require"))
mp_operator,Projector,relative = (BASE[x] for x in ("mp_operator","Projector","relative"))


def git_bytes(*args):
    return subprocess.check_output(["git",*args])


def sealed_inputs():
    policy = load(PROTOCOL)
    require(policy["schema"]=="tdcii-v193-step065a-spatial-whitening-recheck-v1"
            and not policy["new_observation_draws"] and not policy["held_out_physical_confirmation_opened"]
            and not policy["original_sha256_gate_passed"],"Spatial work must stay in development")
    require(policy["validation"]["positive_scale_and_fallback"]["relative_gate"]==1e-10,
            "Frozen positive-scale gate changed")
    for name, pin in policy["pinned_files"].items():
        require(digest(name)==pin, "Changed historical input " + name)
    commit = git_bytes("log","-1","--format=%H","--",str(PROTOCOL)).decode().strip()
    require(git_bytes("show",f"{commit}:{PROTOCOL}")==PROTOCOL.read_bytes(),
            "Spatial protocol must be committed before replay")
    directory = Path(__file__).resolve().parent
    code = (Path(__file__).resolve(),directory/"tdcii_precise_spatial_nodes.py",
            directory/"tdcii_precise_spatial_finite_arm.c")
    code_commit = git_bytes("rev-parse","HEAD").decode().strip()
    for target in code:
        require(git_bytes("show",f"{code_commit}:{SCRIPTS/target.name}")==target.read_bytes(),
                f"Changed or uncommitted replay implementation: {target.name}")
    return policy,commit,code_commit,{x.name:digest(x) for x in code}


def compile_binaries(out, compiler):
    flag = "-dynamiclib" if platform.system()=="Darwin" else "-shared"
    suffix = ".dylib" if platform.system()=="Darwin" else ".so"
    flags = ["-O3","-std=c99","-fPIC","-ffp-contract=off","-fno-fast-math","-Wall","-Wextra","-Werror",flag]
    src = Path(__file__).resolve().parent
    files = [out/("tdcii_precise_spatial_finite_arm"+suffix),out/("tdcii_stable_projection"+suffix)]
    sources = [src/"tdcii_precise_spatial_finite_arm.c",SCRIPTS/"tdcii_stable_projection.c"]
    for path,source in zip(files,sources,strict=True):
        subprocess.run([compiler,*flags,"-I",str(SCRIPTS),str(source),"-lm","-o",str(path)],check=True)
    return files,flags


def compare_float_rows(left,right,axis=None):
    return relative(left,right,axis=axis)


def frozen_batches(policy,archive):
    records = archive["coefficient_files"]
    scope = policy["spatial_render"]
    bands = set(scope["target_bands"])
    all_missing = set(policy["frozen_replacement_files"])
    missing = {i for i,r in enumerate(records) if r["file"] in all_missing and r["band_index"] in bands}
    controls = []
    for b in sorted(bands):
        matched = [i for i,r in enumerate(records) if r["band_index"]==b and r["file"] not in all_missing]
        controls.extend([matched[0],matched[(len(matched)-1)//2],matched[-1]])
    require(len(missing)==111 and missing=={x["ordinal"] for x in scope["replacement_rows"]}
            and all({**records[x["ordinal"]],"ordinal":x["ordinal"]}==x for x in scope["replacement_rows"])
            and controls==scope["matched_control_ordinals"] and len(set(controls))==6,
            "Frozen diagnostic batch selection changed")
    require(sum(records[i]["count"] for i in missing)==scope["expected_replacement_sources"]
            and sum(records[i]["count"] for i in controls)==scope["expected_matched_control_sources"],
            "Frozen diagnostic denominators changed")
    return missing,set(controls)


def packed_reference(reference,envelope,prepared,delays,times,start,source,bins,nfft,dt,harmonics):
    waveform = envelope(prepared,times,start,source,delays)
    fit = reference["harmonic_fit"](waveform,harmonics[1])
    return np.asarray([float(x) for x in
                       reference["packed_reference"](fit,source[1],dt,bins,harmonics[0],nfft)])


def batch_inputs(banks,metadata,archive_entry,*,control):
    root_a,root_b=banks
    name = archive_entry["file"]
    paths = (root_a/name,root_b/name)
    pins = tuple(record["sha256"] for record in metadata)
    require(all({k:v for k,v in x.items() if k!="sha256"}
                =={k:v for k,v in archive_entry.items() if k!="sha256"} for x in metadata)
            and tuple(digest(path) for path in paths)==pins, "Changed frozen parent coefficients")
    if control:
        require(pins==(archive_entry["sha256"],)*2,"Diagnostic control is not SHA-matched")
    with np.load(paths[0],allow_pickle=False) as a,np.load(paths[1],allow_pickle=False) as b:
        key=("columns","source_rows","source_ids")
        require(all(np.array_equal(a[k],b[k]) for k in key),"Changed sparse metadata between frozen paths")
        packed=[np.stack([x["cosine"],x["sine"]],axis=1) for x in (a,b)]
        return [a[k].copy() for k in key],packed,pins


def run(args):
    start_wall=perf_counter()
    policy,freeze,code_commit,code_hashes=sealed_inputs()
    scope=policy["spatial_render"]
    archive=load(ARCHIVE)
    missing,controls=frozen_batches(policy,archive)
    selection=sorted(missing|controls) if args.ordinals is None else args.ordinals
    require(selection and set(selection)<=missing|controls and len(selection)==len(set(selection)),
            "Invalid spatial replay partition")
    manifests=(args.bank_a/"source-bank.json",args.bank_b/"source-bank.json")
    parents=[load(x) for x in manifests]
    require(all(digest(x)==policy["frozen_bank_manifests"][label] for label,x in zip("ab",manifests,strict=True))
            and all(len(x["coefficient_files"])==720 and x["source_count"]==218547 for x in parents),
            "Wrong or incomplete frozen precise-delay parents")
    roster=(args.bank_a/archive["source_ids_file"]["file"])
    require(digest(roster)==archive["source_ids_file"]["sha256"], "Frozen source-ID book changed")
    reference=runpy.run_path(str(REFERENCE))
    envelope=runpy.run_path(str(SPATIAL_ORACLE))["envelope"]
    _,dim,all_bins,ids,sources,nfft,dt,harmonics,nodes,starts,paths,old,providers=reference["setup"]()
    require(dim==4740 and len(ids)==218547 and len(nodes)==16 and tuple(harmonics)==tuple(range(-3,4))
            and np.array_equal(ids,np.load(roster,allow_pickle=False)), "Spatial frozen coordinate changed")
    times=[x.times for x in providers]
    require(all(np.array_equal(shape.sparse_times[:len(grid)],grid) for shape,grid in zip(old,times,strict=True)),
            "Frozen node charts differ")
    orbit=old[0].orbit_object
    terms,geometry,refs,spatial=spatial_snapshot(orbit,paths,times,C,
        split_gate=scope["spatial_split_absolute_component_target"],
        basis_gate=scope["independent_basis_agreement_absolute_target"])
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    libraries,flags=compile_binaries(out,args.compiler)
    scalars=tuple(tuple(tuple(oracle_terms(terms,ref[side]) for side in range(2)) for ref in day) for day in refs)
    digits=tuple(scope["precision_decimal_digits"])
    require(digits==(70,100), "Unexpected reference arithmetic schedule")
    oracle_operators=[]
    for d in digits:
        with mp.workdps(d):
            oracle_operators.append(reference["harmonic_operator"](16,harmonics))
    fit_operators=[mp_operator(reference,d,harmonics) for d in digits]
    operator_difference=float(np.linalg.norm(fit_operators[0]-fit_operators[1]))
    require(operator_difference<=1e-58,"Reference fit operator no longer rounds to same limbs")
    project=Projector(libraries[1],fit_operators[1],harmonics,nfft,dt)
    renderer=[[PreciseSpatialFiniteArm(libraries[0],terms,grid,begin,geometry[side,day])
               for day,(grid,begin) in enumerate(zip(times,starts,strict=True))] for side in range(2)]
    registration={"schema":"tdcii-v193-step065a-spatial-whitening-replay-registration-v1",
                  "protocol_sha256":digest(PROTOCOL),"freeze_commit":freeze,
                  "code_committed_as":code_commit,"runner_sha256":digest(Path(__file__)),
                  "source_sha256":code_hashes,"compiled_sha256":{x.name:digest(x) for x in libraries},
                  "scientific_dependency_sha256":{
                      str(x):digest(x) for x in (SPATIAL_ORACLE,REFERENCE,SCRIPTS/"tdcii_precise_delay_nodes.py",
                                                 SCRIPTS/"tdcii_dd.h",SCRIPTS/"tdcii_stable_projection.c",
                                                 SCRIPTS/"tdcii_stable_finite_arm.py")},
                  "compiler_flags":flags,"compiler_version":subprocess.check_output([args.compiler,"--version"],text=True).splitlines()[0],
                  "platform":platform.platform(),"numpy":np.__version__,"mpmath":mp.__version__,
                  "spatial_node_sha256":spatial["spatial_node_sha256"],"spatial_node_verification":spatial,
                  "operator_70_vs_100_limbs_abs":operator_difference,
                  "parents_sha256":list(map(digest,manifests)),"ordinals":selection,
                  "matched_control_ordinals":[i for i in selection if i in controls],
                  "replacement_ordinals":[i for i in selection if i in missing],
                  "oracle_selection":"First and last catalogue rows per batch and the previous registered worst when it failed",
                  "original_sha256_gate_passed":False,"held_out_physical_confirmation_opened":False,
                  "new_observation_draws":0,"sealed_streams":policy["sealed_streams"],
                  "legacy_sampling":policy["legacy_sampling"]}
    registration_path=out/"partition-registration.json"
    write(registration_path,registration)
    if args.nodes_only:
        return
    old_checks={x["file"]:x for x in load(LEGACY)["rows"]}
    replacement_rows,control_rows=[],[]
    gate=policy["validation"]["positive_scale_and_fallback"]["relative_gate"]
    print("Registered spatial replay:", len(selection),"batches",flush=True)
    for ordinal in selection:
        item=archive["coefficient_files"][ordinal]
        name=item["file"]
        control=ordinal in controls
        topology,previous,parent_pins=batch_inputs((args.bank_a,args.bank_b),
            [v["coefficient_files"][ordinal] for v in parents],item,control=control)
        support,indices,source_ids=topology
        require(np.array_equal(source_ids,ids[indices]) and len(indices)==item["count"],
                "Changed frozen source order")
        group=sources[indices]
        day_cols=support[support<dim//2]
        require(len(day_cols)*2==len(support) and np.array_equal(day_cols+dim//2,support[len(day_cols):])
                and len(day_cols)%6==0,"Changed frozen coordinate support")
        bins=all_bins[(day_cols//6)[::6]]
        cases={0,len(indices)-1}
        if not control and not old_checks[name]["raw_gate_passed"]:
            matches=np.flatnonzero(source_ids==old_checks[name]["worst_source_id"])
            require(len(matches)==1,"Registered worst source missing")
            cases.add(int(matches[0]))
        packed,validations=[],[]
        for day in range(2):
            projected=project.project(np.stack([side[day].render(group) for side in renderer]),
                                      group[:,1],bins)
            packed.append(projected)
            for local in sorted(cases):
                for side in range(2):
                    scores=[]
                    for i,d in enumerate(digits):
                        with mp.workdps(d):
                            scores.append(packed_reference(reference,envelope,scalars[day][i][side],
                                refs[day][i][side,:,:,6:8],times[day],starts[day],group[local],
                                bins,nfft,dt,(harmonics,oracle_operators[i])))
                    validations.append({"source_id":int(source_ids[local]),"day":day+1,"geometry":"AB"[side],
                        "mp_70_vs_100_relative_binary64_projection":float(compare_float_rows(*scores)),
                        "compiled_vs_scalar_mp100_relative":float(compare_float_rows(
                            projected[side,local].ravel(),scores[1]))})
        native=np.concatenate(packed,axis=-1)
        flat=native.reshape(2,len(indices),-1)
        effect=compare_float_rows(flat[0],flat[1],axis=1)
        old_gaps=[compare_float_rows(flat[i],previous[i].reshape(len(indices),-1),axis=1) for i in range(2)]
        quality={**item,"ordinal":ordinal,"role":"sha_matched_control_only" if control else "replacement",
                 "source_count":len(indices),"parent_precise_delay_payload_sha256":list(parent_pins),
                 "max_geometry_difference_joint_relative":float(effect.max()),
                 "worst_source_id":int(source_ids[effect.argmax()]),
                 "geometry_source_failures":int(np.count_nonzero(effect>gate)),
                 "full_batch_geometry_relative":float(relative(flat[0],flat[1])),
                 "same_geometry_vs_previous_max":[float(a.max()) for a in old_gaps],
                 "same_geometry_vs_previous_count_above_gate":[int(np.count_nonzero(a>gate)) for a in old_gaps],
                 "scalar_reference_controls":validations,
                 "scalar_mp100_max_relative":max(x["compiled_vs_scalar_mp100_relative"] for x in validations)}
        for i,side in enumerate("ab"):
            target=out/f"producer-{side}"/name
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open("xb") as data:
                np.savez(data,columns=support,source_rows=indices,source_ids=source_ids,
                         cosine=native[i,:,0],sine=native[i,:,1])
            quality[f"stable_{side}_sha256"]=digest(target)
        (control_rows if control else replacement_rows).append(quality)
        print(f"{ordinal}: n={len(indices)}, A/B={float(effect.max()):.5g}, "
              f"MP100={quality['scalar_mp100_max_relative']:.3g}",flush=True)
    write(out/"partition-result.json",{
        "schema":"tdcii-v193-step065a-spatial-whitening-replay-partition-v1",
        "protocol_sha256":digest(PROTOCOL),"registration_sha256":digest(registration_path),
        "runner_sha256":digest(Path(__file__)),"spatial_node_sha256":spatial["spatial_node_sha256"],
        "rows":replacement_rows,"control_rows":control_rows,
        "sources":sum(x["source_count"] for x in replacement_rows),"batches":len(replacement_rows),
        "matched_control_sources":sum(x["source_count"] for x in control_rows),"matched_control_batches":len(control_rows),
        "wall_seconds":perf_counter()-start_wall,"original_sha256_gate_passed":False,
        "new_observation_draws":0,"held_out_physical_confirmation_opened":False,
        "control_outputs_admissible_for_replacement":False,
    })


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--bank-a",type=Path,default=DEFAULT_BANKS/"path-a")
    cli.add_argument("--bank-b",type=Path,default=DEFAULT_BANKS/"path-b")
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--compiler",default="clang")
    cli.add_argument("--nodes-only",action="store_true")
    cli.add_argument("--ordinals",type=int,nargs="+")
    run(cli.parse_args())
