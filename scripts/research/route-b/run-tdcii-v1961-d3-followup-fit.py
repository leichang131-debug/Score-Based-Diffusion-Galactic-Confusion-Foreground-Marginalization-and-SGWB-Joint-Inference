#!/usr/bin/env python3
"""Train and evaluate the preregistered D3 fixed-axis crossover."""
import argparse
import io
import math
from pathlib import Path
import runpy
from time import perf_counter, process_time

import numpy as np
from scipy.special import expit, log_softmax
import torch

from tdcii_v1961_d3_tensor import label_arrays, load_center, require

SCRIPTS = Path("scripts/research/route-b")
WORK = Path("results/research/route-b/v1961-d3-followup")
COHORT = WORK / "cohort"
PLAN = Path("configs/research/route-b/v1961-d3-followup/protocol.json")
FRAMES = WORK.with_name("v193-step064") / "frames.npz"
ORIGINAL = SCRIPTS / "run-tdcii-v1961-d3-physical-fit.py"
TRAINER = SCRIPTS / "train-tdcii-v193-step064-grouped.py"
FIT_SCHEMA = "tdcii-v1961-d3-followup-fit-v1"
LOCK_SCHEMA = "tdcii-v1961-d3-followup-selection-lock-v1"
ROLES = ("fit", "selection", "independent_retest")
ARMS = ("baseline", "existing", "group", "stratified", "combined")
PRIORITY = ("combined", "stratified", "group")
SIGNED = {"stratified", "combined"}
SHIFTED = {"group", "combined"}
SEEDS = (19616101, 19616103)
STATE_KEYS = ("hidden_in", "hidden_bias", "hidden_out", "output_bias")
COLUMNS = (
    "tensor", "double_trace", "clean_nll", "dsm", "weak_excess", "weak_low", "strong",
    "aux_loss", "total_loss", "base_gradient_norm", "sum_base_norms", "aux_gradient_norm",
    "aux_coefficient", "aux_ratio", "total_gradient_norm", "weak_bias_adam_step_norm",
    "other_bias_adam_step_norm", "shift_adam_step_norm", "weak_bias_ema_step_norm",
)


class ConditionalHead(torch.nn.Module):
    def __init__(self, initial, shift):
        super().__init__()
        self.shift = shift
        for key in STATE_KEYS:
            self.register_parameter(key, torch.nn.Parameter(torch.as_tensor(initial[key]).clone()))
        if shift:
            self.group_shift = torch.nn.Parameter(torch.zeros((6, 2), dtype=torch.float64))

    def forward(self, q):
        logits = self.output_bias + torch.tanh(q @ self.hidden_in + self.hidden_bias) @ self.hidden_out
        if self.shift:
            a, b, c = q[:, self.shift["features"]].unbind(dim=-1)
            f = torch.stack((a, b, c, a*b, a*c, b*c), dim=-1)
            offset = self.shift["bound"] * torch.tanh(f @ self.group_shift)
            logits = torch.cat((logits[:, :2], logits[:, 2:] + offset.repeat_interleave(128, dim=-1)), dim=-1)
        return logits


def deployment_head(engine, shift):
    def head(theta, state, bounds, delta_cap, directions=None):
        if "group_shift" not in state:
            return engine["group_head"](theta, state, bounds, delta_cap, directions)
        q = engine["features"](np.asarray(theta), bounds)
        dq = 2*(np.eye(len(q)) if directions is None else np.atleast_2d(directions))/np.ptp(bounds, axis=1)
        hidden = np.tanh(q @ state["hidden_in"] + state["hidden_bias"])
        logits = state["output_bias"] + hidden @ state["hidden_out"]
        d_logits = ((dq @ state["hidden_in"]) * (1-hidden**2)) @ state["hidden_out"]
        a, b, c = q[shift["features"]]
        da, db, dc = dq[:,shift["features"]].T
        f = np.array([a, b, c, a*b, a*c, b*c])
        df = np.column_stack((da, db, dc, da*b+a*db, da*c+a*dc, db*c+b*dc))
        bounded = np.tanh(f @ state["group_shift"])
        offset = shift["bound"] * bounded
        d_offset = shift["bound"]*(1-bounded**2)*(df @ state["group_shift"])
        p = expit(logits[2:].reshape(2,128) + offset[:,None])
        delta = np.nextafter(delta_cap,0.)*p**.25
        log_pi = log_softmax(logits[:2])
        d_log_pi = d_logits[:,:2] - (d_logits[:,:2] @ np.exp(log_pi))[:,None]
        d_delta = .25*(d_logits[:,2:].reshape(-1,2,128) + d_offset[:,:,None])*delta*(1-p)
        return delta, log_pi, d_delta, d_log_pi
    return head


def fit_schedule(engine, seed, cfg, rows):
    updates, size, draws = (cfg[k] for k in ("updates", "batch_size", "draws_per_center"))
    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault(row["layer"], []).append(index)
    rng = engine["rng"](seed, cfg["random_keys"]["batch"])
    layers = sorted(groups)
    order = rng.permutation(len(layers))
    queues = [rng.permutation(groups[layer]) for layer in layers]
    positions = []
    for start in range(0, updates*size, len(layers)):
        visit = start//len(layers)
        positions.extend(queues[i][visit%len(queues[i])] for i in rng.permutation(order[:updates*size-start]))
    indices = (np.asarray(positions)*draws + rng.integers(draws,size=updates*size)).reshape(updates,size)
    return (indices, *engine["schedule"](seed,cfg,len(rows)*draws,256,len(rows))[1:])


def auxiliaries(residual, labels, weak, strong, cfg):
    wr, sr = residual[:,weak], residual[:,strong]
    wd = labels[:,weak].square().sum(dim=1).clamp_min(cfg["norm_floor"])
    sd = labels[:,strong].square().sum(dim=1).clamp_min(cfg["norm_floor"])
    excess = (wr.relu().square().sum(1)/wd).mean()
    low = ((-wr).relu().square().sum(1)/wd).mean()
    strong_loss = (sr.square().sum(1)/sd).mean()
    return excess, low, strong_loss, .5*(cfg["weak_excess"]*excess+cfg["weak_low"]*low+strong_loss)


def train(engine, plan, arm, arrays, initial, schedule, weights, weak, split_at=None):
    cfg = plan["training"]
    opt = cfg["optimizer"]
    q, obs, labels, traces, gram, overlaps, position = arrays
    shift = plan["model"]["group_shift"] if arm in SHIFTED else None
    model = ConditionalHead(initial, shift)
    opt_args = dict(lr=opt["lr"], betas=tuple(opt["betas"]), eps=opt["eps"], foreach=False)
    optimizer = torch.optim.Adam(model.parameters(), **opt_args)
    ema = {k:v.detach().clone() for k,v in model.named_parameters()}
    strong = np.setdiff1d(np.arange(256),weak)
    coeffs = engine["torch_value"]([cfg["base_loss"][name] for name in engine["LOSS_LABELS"]])
    cap = np.nextafter(plan["model"]["delta_cap"],0.)
    lam = plan["model"]["lambda"]
    indices,times,alphas,sigmas,noise = schedule
    ledger = []
    wall,cpu = perf_counter(),process_time()
    for i,batch in enumerate(indices):
        optimizer.zero_grad(set_to_none=True)
        centers = position[batch]
        alpha,sigma,eps = (engine["torch_value"](x[i]) for x in (alphas,sigmas,noise))
        loss = engine["grouped_losses"](model,q,obs[batch],centers,labels,traces,gram,overlaps,
                                        cap,lam,alpha,sigma,eps,overlaps.shape[-1])
        weighted = coeffs*loss
        base_loss = weighted.sum()
        base_norm = float(np.linalg.norm(engine["gradient_vector"](base_loss,model)))
        sum_norm = math.fsum(float(np.linalg.norm(engine["gradient_vector"](v,model))) for v in weighted)
        delta,log_pi = engine["evaluate_distribution"](model(q[centers]),(2,128),cap)
        mass = (2*lam*log_pi.exp()[...,None]*delta**4).flatten(1)
        target = labels[centers].flatten(1)
        residual = mass@gram-target
        excess,low,strong_loss,signed = auxiliaries(residual,target,weak,strong,cfg["signed_loss"])
        aux = signed if arm in SIGNED else (residual.square()*weights).sum(1).mean()
        aux_norm = float(np.linalg.norm(engine["gradient_vector"](aux,model)))
        coefficient = 0.
        if arm != "baseline":
            budget = cfg["aux_gradient_ratio_cap"]*sum_norm
            coefficient = min(1.,budget/aux_norm) if aux_norm else 1.
            if coefficient*aux_norm > budget:
                coefficient = math.nextafter(coefficient,0.)
        ratio = coefficient*aux_norm/sum_norm if sum_norm else 0.
        total = base_loss+coefficient*aux
        total.backward()
        gradient = math.sqrt(math.fsum(float(p.grad.square().sum()) for p in model.parameters()))
        require(torch.isfinite(total).item() and np.isfinite(gradient)
                and gradient<=cfg["gradient_absolute_cap"] and ratio<=cfg["aux_gradient_ratio_cap"],
                f"Numerical or auxiliary gradient limit failed at step {i+1}")
        with torch.no_grad():
            bias = model.output_bias[2:].clone()
            shift_before = model.group_shift.clone() if shift else None
            ema_bias = ema["output_bias"][2:].clone()
            optimizer.step()
            for key,value in model.named_parameters():
                ema[key].lerp_(value,1-opt["ema_decay"])
            update = (model.output_bias[2:]-bias).numpy()
            ema_update = (ema["output_bias"][2:]-ema_bias).numpy()
            shift_step = float(torch.linalg.vector_norm(model.group_shift-shift_before)) if shift else 0.
        require(all(torch.isfinite(p).all().item() for p in model.parameters()), f"Nonfinite head at step {i+1}")
        ledger.append([*loss.detach().numpy(),float(excess.detach()),float(low.detach()),float(strong_loss.detach()),
                       float(aux.detach()),float(total.detach()),base_norm,sum_norm,aux_norm,coefficient,ratio,gradient,
                       np.linalg.norm(update[weak]),np.linalg.norm(update[strong]),shift_step,np.linalg.norm(ema_update[weak])])
        if i+1 == split_at:
            buffer = io.BytesIO()
            torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),ema=ema,next_step=i+1),buffer)
            buffer.seek(0)
            replay = torch.load(buffer,weights_only=True)
            require(replay["next_step"]==i+1,"Wrong restored schedule cursor")
            model = ConditionalHead(initial,shift)
            model.load_state_dict(replay["model"])
            optimizer = torch.optim.Adam(model.parameters(),**opt_args)
            optimizer.load_state_dict(replay["optimizer"])
            ema = replay["ema"]
    state = {k:v.numpy().copy() for k,v in ema.items()}
    visits = np.bincount(position[indices].ravel(),minlength=len(q))
    timing = dict(wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu,updates=len(indices),
                  batch_sha256=engine["hash_arrays"](indices),vp_sha256=engine["hash_arrays"](times,alphas,sigmas,noise),
                  initial_state_sha256=engine["hash_arrays"](*initial.values()),initial_group_shift_zero=bool(shift),
                  updates_per_center=visits.tolist(),state_sha256=engine["hash_arrays"](*state.values()),
                  parameter_count=sum(p.numel() for p in model.parameters()))
    return state,np.asarray(ledger),timing


def validate_plan(plan):
    cfg = plan["training"]
    require(tuple(cfg["arms"])==ARMS and tuple(cfg["selection_priority"])==PRIORITY
            and tuple(plan["model"]["seeds"])==SEEDS,"Changed candidate, seed, or selection priority")
    require(cfg["updates"]==192 and cfg["batch_size"]==cfg["draws_per_center"]==16
            and cfg["aux_gradient_ratio_cap"]==.25 and all(plan["held"].values()),"Changed training or held stream")
    require(plan["model"]["axes_per_group"]==128 and plan["model"]["groups"]==2
            and plan["model"]["dimension"]==4740 and plan["model"]["lambda"]==.5
            and plan["model"]["delta_cap"]==.97 and plan["model"]["width"]==16
            and plan["model"]["group_shift"]=={"features":[0,6,7],"bound":4.},"Changed grouped model")
    require(cfg["signed_loss"]=={"weak_excess":2/3,"weak_low":1/3,"norm_floor":1e-12},"Changed signed objective")
    require(plan["d4_gap_gate"]=={"minimum_mean_oracle_gain":.001,"max_gap_ratio":.25,
                                  "max_small_gap_absolute":.00025},"Changed amplitude gap gate")


def execution(plan, old):
    sha = old["sha"]
    paths = (PLAN,SCRIPTS/Path(__file__).name,ORIGINAL,TRAINER,FRAMES,SCRIPTS/"tdcii_v1961_d3_tensor.py",
             SCRIPTS/"tdcii_v1961_d3_feasible.py")
    for path,digest in plan["input_sha256"].items():
        require(sha(path)==digest,f"Changed frozen input {path}")
    return {"schema":"tdcii-v1961-d3-followup-execution-v1","protocol_sha256":sha(PLAN),
            "input_sha256":{str(p):sha(p) for p in paths},"held":plan["held"]}


def load_panel(plan, old, registry, role, authorization):
    sha,read = old["sha"],old["read"]
    rows = [row for row in registry["centers"] if row["role"]==role]
    folder = WORK/"panel"
    source = COHORT/"axes"
    proof = read(source/"formal-axis-audit.json")
    preparation = read(folder/f"{role}-preparation.json")
    require(preparation["role"]==role and preparation["authorization_sha256"]==authorization
            and preparation["n_centers"]==len(rows) and preparation["n_G_P_pairs"]==16*len(rows)
            and set(preparation["centers_sha256"])=={r["id"] for r in rows}
            and preparation["held"]==plan["held"],"Invalid panel preparation")
    for row in rows:
        name = row["id"]
        receipt,values = (folder/f"{name}.{suffix}" for suffix in ("json","npz"))
        axis = source/f"{name}-axes.npz"
        axes_sha = sha(axis)
        require(axes_sha==proof["centers"][name]["axis_file_sha256"],f"Axis archive changed for {name}")
        sidecar = read(receipt)
        value_sha,receipt_sha = sha(values),sha(receipt)
        require(sidecar["center"]==row and sidecar["npz_sha256"]==value_sha and sidecar["closed"]
                and sidecar["signed_axis_payload_sha256"]==axes_sha
                and sidecar["authorization_sha256"]==authorization
                and sidecar["panel_lock_sha256"]==preparation["panel_lock_sha256"]
                and preparation["centers_sha256"][name]==receipt_sha,f"Changed panel {name}")
        with np.load(values,allow_pickle=False) as archive:
            extra = {k:archive[k] for k in (("active_GP","H") if role=="fit" else archive.files)}
        require(extra["active_GP"].shape==(2,16,256) and np.isfinite(extra["active_GP"]).all()
                and np.isfinite(extra["H"]) and 0<float(extra["H"]),f"Invalid panel {name}")
        extra["custody"] = {"panel_receipt_sha256":receipt_sha,"panel_sha256":value_sha,"axes_sha256":axes_sha}
        yield row,load_center(axis),extra


def fit_arrays(plan, engine, old, values, overlap):
    rows = [row for row,_,_ in values]
    theta = np.asarray([row["theta"] for row in rows])
    b,radius = (np.asarray(x) for x in zip(*(label_arrays(pack) for _,pack,_ in values),strict=True))
    traces = np.asarray([float(extra["H"]) for _,_,extra in values])
    obs = np.concatenate([extra["active_GP"][1] for _,_,extra in values])
    gram = values[0][1]["gram"]
    require(all(np.array_equal(pack["gram"],gram) for _,pack,_ in values),"Axis Gram changed by center")
    proofs = [old["feasible"](pack) for _,pack,_ in values]
    bias = old["init_bias"](plan,proofs)
    weak,weights = old["axis_weights"](b,radius,plan["training"]["weak_axis_count"])
    positions = np.repeat(np.arange(len(theta)),plan["training"]["draws_per_center"])
    features = engine["features"](theta,np.asarray(plan["prior_bounds"]))
    arrays = tuple(engine["torch_value"](v) for v in (features,obs,b.reshape(-1,2,128),traces,gram,overlap))
    return rows,proofs,bias,weak,engine["torch_value"](weights),(*arrays,positions)


def joint_token(old, weak):
    sha,read = old["sha"],old["read"]
    path = WORK/"joint-feasible-token.json"
    token = read(path)
    require(token["schema"]=="tdcii-v1961-d3-followup-feasible-token-v1"
            and token["verified_centers"]==token["passed_centers"]==48 and token["fully_passed"]
            and token["weak_axes"]==weak.tolist()
            and token["result_sha256"]==sha(WORK/"joint-feasible.json")
            and token["input_sha256"]==sha(COHORT/"feasible-input.json")
            and token["independent_sha256"]==sha(WORK/"joint-feasible-independent.json"),
            "Joint amplitude feasibility was not independently signed on all 48 centers")
    return sha(path)


def save_npz(old, path, **arrays):
    with path.open("xb") as stream:
        np.savez_compressed(stream,**arrays)
    return {"file":str(path.relative_to(WORK)),"sha256":old["sha"](path)}


def fit(plan, engine, old, registry, axis, overlap):
    sha,read,write = (old[name] for name in ("sha","read","write"))
    values = list(load_panel(plan,old,registry,"fit",sha(PLAN)))
    rows,proofs,bias,weak,weights,arrays = fit_arrays(plan,engine,old,values,overlap)
    token = joint_token(old,weak)
    lock = {"schema":"tdcii-v1961-d3-followup-input-v1","role":"fit","protocol_sha256":sha(PLAN),
            "fit_centers":[r["id"] for r in rows],"joint_feasibility_token_sha256":token,
            "engineering_sha256":sha(WORK/"fit-engineering.json"),
            "fit_panel_custody":{row["id"]:extra["custody"] for row,_,extra in values},
            "weak_axes":weak.tolist(),"existing_loss_axis_weights":weights.numpy().tolist(),
            "fitting_draws":16*len(rows),"held":plan["held"]}
    input_path = WORK/"fit-input.json"
    if input_path.exists():
        require(read(input_path)==lock,"Attempted rerun with a different fit input")
    else:
        write(input_path,lock)
    fit_input_hash = sha(input_path)
    execution_hash = sha(WORK/"execution-lock.json")
    models,records = {},{}
    model_dir = WORK/"models"
    model_dir.mkdir(exist_ok=True)
    for seed in SEEDS:
        initial = engine["initial_head"](seed,plan["model"]["width"],258,bias)
        schedule = fit_schedule(engine,seed,plan["training"],rows)
        for arm in ARMS:
            key = f"{arm}_{seed}"
            model = model_dir/f"{key}.npz"
            trajectory = model_dir/f"{key}-training.npz"
            status = model_dir/f"{key}-complete.json"
            if status.exists():
                saved = read(status)
                require(saved["fit_input_sha256"]==fit_input_hash and saved["execution_lock_sha256"]==execution_hash
                        and saved["state"]["sha256"]==sha(model)
                        and saved["record"]["trajectory"]["sha256"]==sha(trajectory),f"Corrupt saved arm {key}")
                models[key],records[key] = saved["state"],saved["record"]
                continue
            require(not model.exists() and not trajectory.exists(),f"Partial uncommitted arm payload at {key}")
            state,ledger,timing = train(engine,plan,arm,arrays,initial,schedule,weights,weak)
            models[key] = save_npz(old,model,**state,axis_shape=np.asarray(axis.shape))
            records[key] = {**timing,"trajectory":save_npz(old,trajectory,trajectory=ledger)}
            write(status,{"fit_input_sha256":fit_input_hash,"execution_lock_sha256":execution_hash,
                          "state":models[key],"record":records[key]})
            print(f"{key} trained {timing['updates']} updates",flush=True)
    require(all(len({records[f"{arm}_{seed}"][field] for arm in ARMS})==1
                for seed in SEEDS for field in ("batch_sha256","vp_sha256","initial_state_sha256")),
            "Paired arms differ in registered initialization or schedule")
    write(WORK/"fit.json",{"schema":FIT_SCHEMA,"role":"fit","protocol_sha256":sha(PLAN),
          "fit_input_sha256":fit_input_hash,"execution_lock_sha256":execution_hash,
          "model_states":models,"records":records,"weak_axes":weak.tolist(),
          "feasible_fit_bounds":dict(zip(lock["fit_centers"],proofs,strict=True)),
          "trajectory_columns":list(COLUMNS),"paired_updates":len(ARMS)*len(SEEDS)*192,"held":plan["held"]})


def load_fit(old):
    sha = old["sha"]
    receipt = old["read"](WORK/"fit.json")
    require(receipt["schema"]==FIT_SCHEMA and receipt["role"]=="fit"
            and receipt["protocol_sha256"]==sha(PLAN) and receipt["fit_input_sha256"]==sha(WORK/"fit-input.json")
            and receipt["execution_lock_sha256"]==sha(WORK/"execution-lock.json")
            and receipt["paired_updates"]==192*len(ARMS)*len(SEEDS)
            and set(receipt["model_states"])=={f"{a}_{s}" for a in ARMS for s in SEEDS},"The fit receipt changed")
    states = {}
    for key,info in receipt["model_states"].items():
        path = WORK/info["file"]
        require(path==WORK/"models"/f"{key}.npz" and sha(path)==info["sha256"],f"Changed model {key}")
        with np.load(path,allow_pickle=False) as archive:
            states[key] = {k:archive[k] for k in archive.files}
    return receipt,states


def interval_mean(rows, endpoint, equal_strata=True):
    count = {}
    for row in rows:
        count[row["layer"]] = count.get(row["layer"],0)+1
    terms = []
    for row in rows:
        weight = 1/(len(count)*count[row["layer"]]) if equal_strata else 1/len(rows)
        lo,hi = endpoint(row)
        terms.append((weight*lo,weight*hi))
    lo = math.fsum(x[0] for x in terms)
    hi = math.fsum(x[1] for x in terms)
    error = 16*2.**-53*math.fsum(max(abs(x),abs(y)) for x,y in terms)
    return [math.nextafter(lo-error,-math.inf),math.nextafter(hi+error,math.inf)]


def outcome(plan,rows,arm,seed,equal_strata=True):
    limit = plan["weak_risk"]
    baseline,candidate = f"baseline_{seed}",f"{arm}_{seed}"

    def metric(row,key):
        return row["models"][key]["metrics"]

    result = {"centers":len(rows),"weighting":"equal_strata" if equal_strata else "equal_centers"}
    result["tensor_delta"] = interval_mean(rows,lambda row:metric(row,candidate)["tensor"]["delta_interval"],equal_strata)
    result["strict_tensor_improvement"] = result["tensor_delta"][1]<0
    result["weak"] = {}
    for sign in ("excess","undershoot"):
        b_lo,b_hi = interval_mean(rows,lambda row:metric(row,baseline)["weak"][sign]["interval"],equal_strata)
        a_lo,a_hi = interval_mean(rows,lambda row:metric(row,candidate)["weak"][sign]["interval"],equal_strata)
        bound = math.nextafter(b_lo+max(limit["absolute_noninferiority"],limit["relative_noninferiority"]*b_lo),-math.inf)
        result["weak"][sign] = {"baseline_interval":[b_lo,b_hi],"candidate_interval":[a_lo,a_hi],
                               "upper_limit":bound,"passed":a_hi<=bound}
    gain = interval_mean(rows,lambda r:[-r["joint_feasible"]["upper"],-r["joint_feasible"]["lower"]],equal_strata)
    gap = interval_mean(rows,lambda r:metric(r,candidate)["gap_to_joint_feasible"],equal_strata)
    gate = plan["d4_gap_gate"]
    ratio = math.nextafter(gap[1]/gain[0],math.inf) if gain[0]>0 else None
    gap_pass = (ratio<=gate["max_gap_ratio"] if gain[0]>=gate["minimum_mean_oracle_gain"]
                else gap[1]<=gate["max_small_gap_absolute"])
    result["D4_amplitude_gap"] = {"oracle_gain_interval":gain,"head_gap_interval":gap,
                                  "conservative_ratio":ratio,"passed":gap_pass}
    result["passed"] = result["strict_tensor_improvement"] and all(v["passed"] for v in result["weak"].values())
    return result


def summarize(plan,rows):
    focal = plan["focal_layers"]
    cases = {"all":rows,"pressure":[r for r in rows if r["layer"] in plan["pressure_layers"]]}
    cases.update({layer:[r for r in rows if r["layer"]==layer] for layer in focal})
    require(all(cases.values()),"Missing registered stratum")
    summary = {}
    for arm in ARMS:
        states = {}
        for seed in SEEDS:
            groups = {name:outcome(plan,subset,arm,seed) for name,subset in cases.items()}
            for name in ("all","pressure"):
                groups[f"{name}_equal_centers"] = outcome(plan,cases[name],arm,seed,equal_strata=False)
            original = all(groups[k]["passed"] for k in ("all","all_equal_centers"))
            original &= all(groups[k]["strict_tensor_improvement"] for k in ("pressure","pressure_equal_centers"))
            local = all(groups[layer]["passed"] for layer in focal)
            amplitude = all(groups[name]["D4_amplitude_gap"]["passed"] for name in ("all","all_equal_centers",*focal))
            states[str(seed)] = {"original_gates_passed":original,"focal_gates_passed":local,
                                 "D4_amplitude_gates_passed":amplitude,"passed":original and local,"cohorts":groups}
        summary[arm] = {"seeds":states,"passed":all(row["passed"] for row in states.values()),
                        "D4_amplitude_gates_passed":all(row["D4_amplitude_gates_passed"] for row in states.values())}
    return summary


def evaluate(plan,engine,old,registry,axis,overlap,role):
    read,sha,write = (old[name] for name in ("read","sha","write"))
    receipt,states = load_fit(old)
    fit_sha = sha(WORK/"fit.json")
    lock_path = WORK/"selection-lock.json"
    authorization = fit_sha
    if role=="independent_retest":
        lock = read(lock_path)
        selected = read(WORK/"selection.json")
        locked = next((arm for arm in PRIORITY if selected["summary"][arm]["passed"]),None)
        require(lock["schema"]==LOCK_SCHEMA and lock["fit_sha256"]==fit_sha
                and lock["selection_sha256"]==sha(WORK/"selection.json")
                and lock["model_states"]==receipt["model_states"] and lock["locked_candidate"]==locked,
                "Retest must use the immutable selection and final weights")
        authorization = sha(lock_path)
    eval_engine = {**engine,"group_head":deployment_head(engine,plan["model"]["group_shift"])}
    weak = np.asarray(receipt["weak_axes"])
    require(joint_token(old,weak)==read(WORK/"fit-input.json")["joint_feasibility_token_sha256"],
            "Joint feasibility token changed")
    witnesses = read(WORK/"joint-feasible.json")["centers"]
    records = []
    start = perf_counter()
    for row,pack,extra in load_panel(plan,old,registry,role,authorization):
        checked = witnesses[row["id"]]
        joint = {"lower":checked["lower"],"upper":checked["upper"],**checked["witness"]}
        proof = old["feasible"](pack)
        models = {key:old["evaluate_one"](plan,np.asarray(row["theta"]),pack,extra,axis,overlap,weak,state,proof,
                                          eval_engine) for key,state in states.items()}
        b,_ = label_arrays(pack)
        for value in models.values():
            m = np.asarray(value["mass"])
            metrics = value["metrics"]
            lo,hi = metrics["tensor"]["delta_interval"]
            # A model can be below the constrained lower bound only when it
            # violates at least one of the constraints on the witness class.
            metrics["gap_to_joint_feasible"] = [max(0.,math.nextafter(lo-joint["upper"],-math.inf)),
                                                max(0.,math.nextafter(hi-joint["lower"],math.inf))]
            weak_bound = plan["joint_feasibility"]["risk_limit"]
            metrics["in_joint_weak_domain"] = all(
                metrics["weak"][side]["interval"][1] <= weak_bound for side in ("excess","undershoot"))
            res = (pack["gram"]@m-b)[weak]
            metrics["weak_excess_numerator"] = float(np.maximum(res,0.)@np.maximum(res,0.))
            metrics["weak_label_sum_squared"] = float(b[weak]@b[weak])
        records.append({**{k:row[k] for k in ("id","role","layer","theta")},"models":models,
                        "feasible":proof,"joint_feasible":joint,"custody":extra["custody"]})
        print(role,row["id"],flush=True)
    summary = summarize(plan,records)
    candidate = (next((arm for arm in PRIORITY if summary[arm]["passed"]),None)
                 if role=="selection" else lock["locked_candidate"])
    result = {"schema":"tdcii-v1961-d3-followup-role-v1","role":role,"protocol_sha256":sha(PLAN),
              "fit_sha256":fit_sha,"authorization_sha256":authorization,
              "selection_lock_sha256":authorization if role=="independent_retest" else None,
              "wall_seconds":perf_counter()-start,
              "centers":records,"summary":summary,"locked_candidate":candidate,
              "passed":candidate is not None and summary[candidate]["passed"],
              "D4_amplitude_passed":candidate is not None and summary[candidate]["D4_amplitude_gates_passed"],
              "may_start_D4":False,"D4_directional_residual_confirmed":False,"held":plan["held"]}
    name = "independent-retest.json" if role=="independent_retest" else "selection.json"
    write(WORK/name,result)
    if role=="selection":
        write(lock_path,{"schema":LOCK_SCHEMA,"protocol_sha256":sha(PLAN),
                         "selection_sha256":sha(WORK/name),"fit_sha256":fit_sha,
                         "model_states":receipt["model_states"],"locked_candidate":candidate,
                         "independent_diagnostic_always_registered":True,
                         "locked_utc":old["utc"](),"held":plan["held"]})


def verify_engineering(plan, engine, old):
    stable = np.random.default_rng(1961627199)
    q = stable.uniform(-1,1,(16,10))
    obs = stable.standard_normal((16*16,256))
    labels = stable.uniform(.001,.03,(16,2,128))
    traces = labels.sum(axis=(1,2))*1.5
    gram = np.eye(256)
    overlap = gram.reshape(2,128,256)
    arrays = tuple(engine["torch_value"](a) for a in (q,obs,labels,traces,gram,overlap))
    arrays += (np.repeat(np.arange(16),16),)
    rows = [{"layer":f"case-{i%13}"} for i in range(16)]
    schedule = fit_schedule(engine,SEEDS[0],plan["training"],rows)
    weak = np.arange(64)
    weighting = engine["torch_value"](np.ones(256)/256)
    initial = engine["initial_head"](SEEDS[0],16,258,np.r_[np.zeros(2),np.full(256,-4.)])
    bounds = np.asarray(plan["prior_bounds"])
    theta = bounds[:,0]+(q[0]+1)*np.ptp(bounds,axis=1)/2
    shifted_head = deployment_head(engine,plan["model"]["group_shift"])
    config = plan["model"]["group_shift"]
    with torch.no_grad():
        torch_input = engine["torch_value"](q)
        u = ConditionalHead(initial,None)(torch_input)
        v = ConditionalHead(initial,config)(torch_input)
        require(torch.equal(u,v),"Zero group shift did not match original head at initialization")
    checks = {}
    for arm in ARMS:
        state,original,_ = train(engine,plan,arm,arrays,initial,schedule,weighting,weak)
        resumed,replayed,_ = train(engine,plan,arm,arrays,initial,schedule,weighting,weak,split_at=137)
        require(np.array_equal(original,replayed) and all(np.array_equal(a,resumed[k]) for k,a in state.items()),
                f"Exact restart failed for {arm}")
        state["axis_shape"] = np.array([2,128,4740])
        cap = plan["model"]["delta_cap"]
        directions = np.diag(np.ptp(bounds,axis=1)/2)
        _,_,d_delta,d_log_pi = shifted_head(theta,state,bounds,cap,directions)
        num_delta,num_log_pi = [],[]
        step = 1e-5
        for direction in directions:
            up = shifted_head(theta+step*direction,state,bounds,cap)[0:2]
            down = shifted_head(theta-step*direction,state,bounds,cap)[0:2]
            num_delta.append((up[0]-down[0])/(2*step))
            num_log_pi.append((up[1]-down[1])/(2*step))
        max_delta = float(np.max(np.abs(np.asarray(num_delta)-d_delta)))
        max_log_pi = float(np.max(np.abs(np.asarray(num_log_pi)-d_log_pi)))
        require(max(max_delta,max_log_pi)<=1e-6,f"Head derivative mismatch at {arm}")
        checks[arm] = {"exact_step_137_adam_ema_resume":True,"derivative_delta_max_abs":max_delta,
                       "derivative_log_pi_max_abs":max_log_pi}
    return {"schema":"tdcii-v1961-d3-followup-engineering-v1","protocol_sha256":old["sha"](PLAN),
            "execution_lock_sha256":old["sha"](WORK/"execution-lock.json"),
            "scope":"Deterministic synthetic fixture with 256 unit-Gram directions, no physical access",
            "arms":checks,"same_initial_group_logits":True,"passed":True,"held":plan["held"]}


def verify_prerequisites(plan,old):
    read,sha = old["read"],old["sha"]
    test = read(WORK/"fit-engineering.json")
    require(test["schema"]=="tdcii-v1961-d3-followup-engineering-v1" and test["passed"]
            and test["protocol_sha256"]==sha(PLAN) and test["execution_lock_sha256"]==sha(WORK/"execution-lock.json")
            and test["held"]==plan["held"],"Frozen engineering replay is missing")
    audit_path = COHORT/"axes"/"formal-axis-audit.json"
    audit = read(audit_path)
    numeric = read(COHORT/"axes"/"independent-bounds.json")
    isolation = read(COHORT/"isolation.json")
    require(audit["formal_axis_condition_passed"] and audit["axes_passed"]==48*256
            and audit["registry_sha256"]==sha(COHORT/"registry.json")
            and audit["protocol_sha256"]==numeric["protocol_sha256"]==isolation["protocol_sha256"]==sha(PLAN)
            and numeric["formal_axis_audit_sha256"]==sha(audit_path) and numeric["exact_rational_replay_passed"]
            and numeric["n_axes"]==48*256 and numeric["n_centers"]==48
            and isolation["passed"] and isolation["registry_sha256"]==sha(COHORT/"registry.json"),
            "Numerical or isolation handoff is incomplete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","engineering",*ROLES))
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    old = runpy.run_path(str(ORIGINAL))
    plan = old["read"](PLAN)
    validate_plan(plan)
    lock_path = WORK/"execution-lock.json"
    lock = execution(plan,old)
    if args.stage=="freeze":
        WORK.mkdir(parents=True,exist_ok=True)
        old["write"](lock_path,lock)
        return
    require(old["read"](lock_path)==lock,"Code or protocol differs from the implementation lock")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    engine = runpy.run_path(str(TRAINER))
    if args.stage=="engineering":
        old["write"](args.output or WORK/"fit-engineering.json",verify_engineering(plan,engine,old))
        return
    names = {"fit":"fit.json","selection":"selection.json","independent_retest":"independent-retest.json"}
    require(not (WORK/names[args.stage]).exists(),"Refusing to overwrite a completed stage")
    verify_prerequisites(plan,old)
    registry = old["read"](COHORT/"registry.json")
    require(all(sum(row["role"]==role for row in registry["centers"])==16 for role in ROLES)
            and len(registry["centers"])==48,"Registry changed role denominators")
    with np.load(FRAMES,allow_pickle=False) as frames:
        axis,overlap = frames["f395-0__axis"],frames["f395-0__overlap"]
    require(axis.shape==(2,128,4740) and overlap.shape==(2,128,256),"Inherited basis changed")
    if args.stage=="fit":
        fit(plan,engine,old,registry,axis,overlap)
    else:
        evaluate(plan,engine,old,registry,axis,overlap,args.stage)


if __name__=="__main__":
    main()
