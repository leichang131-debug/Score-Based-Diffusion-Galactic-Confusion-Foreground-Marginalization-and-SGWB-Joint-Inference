"""Matched float64 CPU training and diagnostics for item 02.8."""

from hashlib import sha256
from math import isfinite
from time import perf_counter

import numpy as np
import torch

from sgwb_diffusion.models.vp import VPSchedule
from tdcii_budget_model import ConditionalProduct, GaussianLinear, gaussian_ratio, torch_ratio

LOSS_NAMES = ("dsm", "nll", "parameter", "diag", "mixed", "projection", "tensor")


def _digest_state(state):
    result = sha256()
    for name in sorted(state):
        result.update(name.encode("ascii")+b"\0")
        result.update(np.ascontiguousarray(state[name], dtype="<f8").tobytes())
    return result.hexdigest()


def _rms(array, axis=None):
    return np.sqrt(np.mean(np.asarray(array)**2, axis=axis))


def fit_scales(dataset, parameter_floor, moment_floor, physical_tensor_sq):
    """Estimate and freeze scales using the fitting partition only.

    physical_tensor_sq indexes unique fitting centers in center order.
    Other moment quantities are repeated equally for each center.
    """
    if min(parameter_floor, moment_floor) <= 0:
        raise ValueError("Training-only scale floors must be positive")
    d = dataset["z"].shape[1]
    i,j = np.triu_indices(d, 1)
    K = dataset["physical_K"]
    scales = dict(
        parameter=np.maximum(parameter_floor, _rms(dataset["score_residual_target"], 0)).tolist(),
        diag=float(max(moment_floor, _rms(K.diagonal(axis1=-2, axis2=-1)))),
        mixed=float(max(moment_floor, _rms(K[:,i,j]))),
        projection=float(max(moment_floor, _rms(dataset["physical_k4"]))),
        tensor=float(max(moment_floor, np.sqrt(np.mean(physical_tensor_sq)))),
    )
    if not all(np.isfinite(v).all() for v in scales.values()):
        raise ValueError("Nonfinite development scale")
    return scales


def _prepare(dataset, axes, training_directions, scales):
    z = np.asarray(dataset["z"], dtype=float)
    n, dim = z.shape
    features = np.asarray(dataset["features"])
    targets = np.asarray(dataset["score_residual_target"])
    tangent = np.asarray(dataset["feature_tangents"])
    dz = np.asarray(dataset["z_tangent"])
    physical = np.asarray(dataset["physical_K"])
    axes = np.asarray(axes)
    directions = np.asarray(training_directions)
    if not (axes.ndim == 2 and axes.shape[0] == dim and directions.ndim == 2
            and directions.shape[1] == dim):
        raise ValueError("Training and output axes disagree with observation dimensions")
    rank = axes.shape[1]
    shape_ok = (
        features.shape == (n,10) and targets.shape == (n,3) and
        tangent.shape in {(3,10),(n,3,10)} and dz.shape == (n,3,dim) and
        physical.shape == (n,dim,dim) and dataset["physical_k4"].shape == (n,len(directions)) and
        dataset["physical_own_k4"].shape == (n,rank)
    )
    if not shape_ok:
        raise ValueError("Expected matching 10-parameter, three-direction development rows")
    np.testing.assert_allclose(axes.T@axes, np.eye(rank), atol=1e-13, rtol=0.)
    np.testing.assert_allclose(np.linalg.norm(directions, axis=1), 1., atol=1e-13, rtol=0.)
    i,j = np.triu_indices(dim,1)
    squares = axes**2
    rows = np.ones(n) if "row_weights" not in dataset else np.asarray(dataset["row_weights"])
    if rows.shape != (n,) or np.any(rows <= 0) or not np.isfinite(rows.sum()):
        raise ValueError("Invalid observation weights")
    prepared = {
        "features":features, "dx":np.broadcast_to(tangent,(n,3,10)),
        "projected":z@axes, "dz":dz@axes, "targets":targets,
        "diag":physical.diagonal(axis1=-2,axis2=-1)/scales["diag"],
        "mixed":physical[:,i,j]/scales["mixed"],
        "projection":dataset["physical_k4"]/scales["projection"],
        "own":dataset["physical_own_k4"]/scales["tensor"]**2,
        "rows":rows/rows.mean(),
        "diag_map":squares**2/scales["diag"],
        "mixed_map":squares[i]*squares[j]/scales["mixed"],
        "projection_map":(directions@axes)**4/scales["projection"],
        "parameter_scale":np.broadcast_to(scales["parameter"],(3,)),
    }
    if any(not np.isfinite(value).all() for value in prepared.values()):
        raise ValueError("Nonfinite training observation or scale")
    return {name:torch.from_numpy(np.array(value, dtype=np.float64, copy=True))
            for name,value in prepared.items()}


def _losses(model, prepared, index, alpha, noise_sd, projected_noise, gaussian_complement, dim, scales):
    f = prepared["features"][index]
    dz, dx = prepared["dz"][index], prepared["dx"][index]
    z = prepared["projected"][index]
    noisy = alpha*z+noise_sd*projected_noise
    logratio, score = model.evaluate(z,f,dz,dx)
    if isinstance(model, GaussianLinear):
        var, _ = model.distribution(f)
        _, ds, _ = gaussian_ratio(noisy, 1+alpha**2*(var-1))
        strengths = torch.zeros_like(z)
    else:
        delta, _ = model.displacement(f)
        _, ds, _ = torch_ratio(noisy, alpha*delta, model.lambda_value)
        strengths = 2*model.lambda_value*delta**4
    relative = projected_noise + noise_sd*(-noisy+ds)
    # The projected score correction vanishes in the orthogonal complement.
    # Add the exact squared Gaussian residual in those remaining coordinates.
    dsm = (relative.square().sum(dim=1)+gaussian_complement.clamp_min(0))/dim
    parameter = ((score-prepared["targets"][index])/prepared["parameter_scale"]).square().mean(dim=1)
    errors = [(strengths @ prepared[name+"_map"].T + prepared[name][index]).square().mean(dim=1)
              for name in ("diag","mixed","projection")]
    tensor = (strengths*(strengths/scales["tensor"]**2+2*prepared["own"][index])).sum(dim=1)
    loss_by_row = torch.stack((dsm, -logratio, parameter, *errors, tensor), dim=1)
    return (loss_by_row * prepared["rows"][index,None]).mean(dim=0)


def fit(config, method, seed, dataset, axes, training_directions, weights, scales):
    """Train one registered terminal-EMA arm and return safe weights and audit trace.

    batch_key and noise_key are domain-specific integers, shared by all methods
    and both seeds. Replay records hash every used batch and VP perturbation.
    """
    if method not in {"L","B","B_noDSM"}:
        raise ValueError(f"Unknown training arm {method}")
    if set(weights) != set(LOSS_NAMES) or set(scales) != set(LOSS_NAMES[2:]):
        raise ValueError("Incorrect loss or development scaling keys")
    if any(w <= 0 or not isfinite(w) for w in weights.values()):
        raise ValueError("Frozen weights must be finite and positive before deleting DSM")
    for scale in scales.values():
        if not np.all(np.isfinite(scale)) or np.any(np.asarray(scale) <= 0):
            raise ValueError("Frozen scales must be finite and positive")
    start = perf_counter()
    scales = dict(scales)
    weights = dict(weights)
    if method == "B_noDSM":
        weights["dsm"] = 0.
    n,d = dataset["z"].shape
    rank = axes.shape[1]
    model = GaussianLinear(rank,seed) if method == "L" else ConditionalProduct(
        rank, config["hidden"], config["lambda_value"], config["delta_cap"],
        initial_delta=config["initial_delta"], seed=seed)
    initial = _digest_state(model.state_arrays())
    initial_tensors = {k:v.detach().clone() for k,v in model.named_parameters()}
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], foreach=False)
    coeff = torch.tensor([weights[k] for k in LOSS_NAMES], dtype=torch.float64)
    prepared = _prepare(dataset,axes,training_directions,scales)
    full_z = np.asarray(dataset["z"], dtype=np.float64)
    batch_rng = np.random.Generator(np.random.PCG64(config["batch_key"]))
    noise_rng = np.random.Generator(np.random.PCG64(config["noise_key"]))
    schedule = VPSchedule(config["beta_start"],config["beta_end"])
    if not 0 <= config["time_min"] < 1:
        raise ValueError("DSM time floor must be in [0,1)")
    batch_hash = sha256()
    noise_hash = sha256()
    losses = []
    running_ema = {k:v.clone() for k,v in initial_tensors.items()}
    for step in range(config["steps"]):
        batch = batch_rng.integers(n, size=config["batch_size"], dtype=np.int64)
        time = noise_rng.uniform(config["time_min"],1.,len(batch))
        eps = noise_rng.standard_normal((len(batch),d))
        rates = [schedule.coefficients(t) for t in time]
        alpha = np.array([rate.alpha for rate in rates])[:,None]
        sigma = np.sqrt([rate.noise_variance for rate in rates])[:,None]
        alpha_t = torch.from_numpy(alpha)
        noise_sd = torch.from_numpy(sigma)
        # Orthogonal complement of the state-score residual is exactly Gaussian.
        noise_gaussian = (alpha**2)*eps - (sigma*alpha)*full_z[batch]
        projected_noise = eps@axes
        complement = np.sum(noise_gaussian**2,axis=1) - np.sum((noise_gaussian@axes)**2,axis=1)
        batch_hash.update(np.ascontiguousarray(batch,dtype="<i8").tobytes())
        for arr in (time,eps):
            noise_hash.update(np.ascontiguousarray(arr,dtype="<f8").tobytes())
        optimizer.zero_grad(set_to_none=True)
        parts = _losses(model, prepared, batch, alpha_t, noise_sd, torch.from_numpy(projected_noise),
                        torch.from_numpy(complement), d, scales)
        loss = coeff@parts
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite training at update {step+1}")
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            for key,param in model.named_parameters():
                running_ema[key].lerp_(param,1-config["ema"])
        losses.append([float(loss.detach()),*parts.detach().tolist()])
    model.load_arrays({k:v.numpy() for k,v in running_ema.items()})
    model.eval()
    return model, dict(
        loss_names=["weighted_total",*LOSS_NAMES], losses=losses,
        updates=config["steps"], wall_seconds=perf_counter()-start,
        initial_sha256=initial, ema_sha256=_digest_state(model.state_arrays()),
        batch_sha256=batch_hash.hexdigest(), perturbations_sha256=noise_hash.hexdigest(),
        train_rows=n, parameter_count=sum(v.numel() for v in model.parameters()),
        weights=weights, scales=scales)
