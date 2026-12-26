#!/usr/bin/env python3
"""Stream full-grid foreground actions and replay the archived 60D covariance."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from Triangle.Constants import C

from sgwb_diffusion.physics.tdcii_cw_response import EqualArmCW
from sgwb_diffusion.physics.tdcii_convergence import windowed_branches
from sgwb_diffusion.physics.tdcii_detector import xyz2_p_strings

from sgwb_diffusion.physics.foreground import target_band_power
from sgwb_diffusion.physics.tdcii_coherent_foreground import source_coefficients


ROOT = Path("results/research/route-b")
SCRIPTS = Path("scripts/research/route-b")
CTX = SCRIPTS/"run-tdcii-p6-pn.py"
HISTORICAL = ROOT/"p66-tdcii-lc57/kernel/kernel.npz"
FRESH = Path("configs/research/route-b/tdcii-p5-fresh-pair.json")
PROTOCOL = Path("configs/research/route-b/v193-step0602/protocol.json")
PHYSICAL = ROOT.parent/"route-a/p2-tdcii-calibration/controlled.json"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def array_sha(a, dtype):
    return hashlib.sha256(np.ascontiguousarray(a,dtype=dtype)).hexdigest()


def require(condition, label):
    if not condition:
        raise ValueError(label)


def rel(a, b):
    norm = np.linalg.norm(b)
    return float(np.linalg.norm(a-b) / norm) if norm else float(np.any(a != b))


def build_context(protocol):
    context = runpy.run_path(str(CTX))["load_context"](point_index=1)
    references = runpy.run_path(str(SCRIPTS/"verify-tdcii-v19-step02.py"))
    with np.load(HISTORICAL, allow_pickle=False) as raw:
        kernel = {name: raw[name] for name in raw.files}
    layout = context[2]
    registered = protocol["observational_layout"]
    n = registered["full_real_dimension"]
    h = registered["projection_real_dimension"]
    full = layout["rfft_bin_indices"]
    mini = np.array(registered["positions"])
    require(len(full)*2*6 == n and len(mini)*2*6 == h, "Observation coordinate system changed")
    paths = json.loads(FRESH.read_text())
    bank_path = Path(paths["convergence_archive_path"])
    require(sha(bank_path) == paths["convergence_archive_sha256"], "Convergence archive")
    with np.load(bank_path, allow_pickle=False) as bank:
        ids = bank["recommended_guarded_row_ids"]
    scope = protocol["canonical_guard_pool"]
    require(array_sha(ids, "<i8") == scope["source_ids_sha256"] and len(set(ids)) == len(ids)
            == scope["row_count"] == len(context[7]), "Official catalogue row ID order changed")
    return context, references, kernel, n, h, full, mini, ids


def retarded_response_batches(context, kernel, batch_sources):
    """Yield all physical sources with sequential-delay envelopes and native phase."""
    _, _, layout, _, driver, orbit, _, rows, _, engine, _, _, _ = context
    bins = layout["rfft_bin_indices"]
    count = layout["raw_samples_per_segment"]
    nfft, dt = layout["fft_samples"], layout["cadence_s"]
    crop = (count - nfft) // 2
    duration = nfft*dt
    centers = np.rint(rows[:, 1]*duration).astype(int)
    bands = np.searchsorted(kernel["band_edges_hz"],rows[:,1],side="right")-1
    bands = np.searchsorted(kernel["populated_band_indices"],bands)
    # Evaluate the same sparse nodes and integration basis as the guard scan.
    # One factor of 1/2 converts the analytic wave to its two real branches.
    points = engine["envelope_samples"]
    nodes = np.arange(points)/points
    harmonics = np.arange(-engine["half_period_harmonics"],engine["half_period_harmonics"]+1)
    transform = np.linalg.pinv(np.exp(1j*np.pi*nodes[:,None]*harmonics)).T
    starts = driver.time_tcb_s[np.arange(2)*count+crop]
    paths = xyz2_p_strings()
    response = [EqualArmCW(orbit,paths,t0+duration*nodes,C) for t0 in starts]
    columns = np.arange(2*len(bins)*6).reshape(2,len(bins),6)
    order = np.lexsort((bands,centers))
    boundary = np.flatnonzero(np.any(np.diff(np.column_stack(
        (centers[order],bands[order])),axis=0),axis=1))+1
    for group in np.split(order,boundary):
        active = np.flatnonzero(abs(bins-centers[group[0]])<=engine["radius_bins"])
        if not len(active):
            continue
        for start in range(0,len(group),batch_sources):
            ix = group[start:start+batch_sources]
            carriers = rows[ix,1]
            parts = []
            for t0,operator in zip(starts,response,strict=True):
                values = operator.envelope(rows[ix]).transpose(2,0,1)
                values *= (.5*np.exp(2j*np.pi*carriers*t0))[None,:,None]
                fit = values@transform
                parts.append(windowed_branches(fit,carriers,bins[active][None],
                                                harmonics,nfft,dt))
            pos,neg = (np.stack(side,axis=1) for side in zip(*parts,strict=True))
            yield bands[ix[0]],ix,columns[:,active].ravel(),pos,neg


def streamed_population(protocol, output, reverse=False, retarded=False):
    now = perf_counter()
    ctx, old, kernel, n, h, bins, mini, ids = build_context(protocol)
    packed_columns = np.arange(n).reshape(2, len(bins), 6)[:, mini].ravel()
    mini_reverse = np.full(n, -1, dtype=np.int64)
    mini_reverse[packed_columns] = np.arange(h)
    root = protocol["randomness"]["development_root"]
    key = [root, protocol["randomness"]["geometry_key"], protocol["randomness"]["parameter_center_key"]]
    pairs = protocol["randomness"]["realization_keys"]
    draws = [source_coefficients(ids, [*key, pair]) for pair in pairs]
    coefficient = np.asarray([(g,np.exp(1j*p)) for p,g in draws]).transpose(1, 0, 2)
    historical_archive = np.load(HISTORICAL, allow_pickle=False)
    bands = historical_archive["populated_band_indices"]
    names = ("figure_8_injection", "box_midpoint", "max_target_box_corner")
    calibration = json.loads(PHYSICAL.read_text())["physical_points"]
    theta = np.array([calibration[name]["theta_gb"] for name in names])
    power = target_band_power(kernel["band_edges_hz"], theta,
                             kernel["hubble_si"].item(), kernel["reference_frequency_hz"].item(),
                             order=kernel["quadrature_order"].item())[:, bands]
    ratio = power / kernel["uncut_catalogue_power"]
    probes = np.random.default_rng(np.random.SeedSequence([*key, 602, 9])).standard_normal((3, n))
    view = probes.reshape(3, 2, len(bins), 6)
    view[1, 1, :, :] = 0.
    cut = int(np.searchsorted(bins, 285))
    view[2, :, cut:, :] = 0.
    actions = np.zeros((len(bands), len(probes), n))
    wide = np.zeros((len(theta), 2, len(pairs), n))
    compact = np.zeros_like(historical_archive["band_covariance"])
    touched = np.zeros(len(ids), dtype=np.int16)
    diagonal = np.zeros((len(bands), n))
    count = 0
    band_fingerprints = [hashlib.sha256() for _ in bands]
    generator = old["coefficient_batches"]
    # Reuse the already qualified Triangle + analytical Hann engine. The
    # historical helper kept DIM=60; set dimension in its isolated namespace.
    generator.__globals__["DIM"] = n
    pack = old["pack"]
    feed = generator(ctx, kernel, np.arange(len(bins)))
    if retarded:
        feed = retarded_response_batches(ctx,kernel,ctx[9]["batch_size"])
    for band, ix, columns, pos, neg in feed:
        touched[ix] += 1
        count += 1
        if reverse:
            ix, pos, neg = ix[::-1], pos[::-1], neg[::-1]
        line = coefficient[..., ix]
        cos, sin = (pack(x).reshape(len(ix), -1) for x in (pos+neg, 1j*(pos-neg)))
        # Every group's support lies on its original rFFT bins. Keep the group
        # unsplit across days for the inner product, including negative phase.
        v = probes[:, columns]
        actions[band][:, columns] += .5*((v@cos.T)@cos + (v@sin.T)@sin)
        diagonal[band, columns] += .5*(np.square(cos).sum(axis=0) + np.square(sin).sum(axis=0))
        summed = line.real @ cos + line.imag @ sin
        wide[..., columns] += np.sqrt(ratio[:,band,None,None,None])*summed
        mini_cols = mini_reverse[columns]
        keep = mini_cols >= 0
        if keep.any():
            q = mini_cols[keep]
            co, si = cos[:,keep], sin[:,keep]
            compact[band][np.ix_(q,q)] += .5*(co.T@co+si.T@si)
        for a, dtype in ((ids[ix], "<i8"), (columns, "<i8"), (cos, "<f8"), (sin, "<f8")):
            band_fingerprints[band].update(np.ascontiguousarray(a,dtype=dtype))
        if count % 125 == 0:
            print(f"Checked {count} groups ({touched.sum()} sources) in {perf_counter()-now:.1f}s", flush=True)
    require(np.all(touched==1), "Per-source global support or duplicate response")
    old_diag = historical_archive["band_covariance"]
    errors = [rel(new, prior) for new,prior in zip(compact,old_diag,strict=True)]
    limit = protocol["acceptance"]["same_support_reorder_max_relative"]
    require(max(errors) <= limit, f"Five-bin archival covariance differs: {errors}")
    covariance_actions = np.einsum("cb,bvd->cvd",ratio,actions)
    cross_day = [float(np.linalg.norm(a[1,n//2:])) for a in actions]
    cross_core = [float(np.linalg.norm(a[2].reshape(2, len(bins), 6)[:,cut:])) for a in actions]
    require(max(cross_day)>0 and max(cross_core)>0, "Missing wide cross-day or cross-core contribution")
    artifact = output/"streamed-actions.npz"
    with artifact.open("xb") as f:
        np.savez_compressed(f, covariance_actions=covariance_actions, moments_by_band=actions,
                            diagonal_by_band=diagonal, raw_projected_covariance=compact,
                            observations=wide, probes=probes, bins=bins, projection=packed_columns,
                            source_count_per_band=np.bincount(np.searchsorted(bands,
                                np.searchsorted(kernel["band_edges_hz"],ctx[7][:,1],side="right")-1),
                                minlength=len(bands)), source_band_indices=bands, theta_gb=theta, power_ratio=ratio)
    return dict(passed=True,
                scope=("Full 395-bin two-day population with retarded-time 16-sample envelope "
                       "and exact analytical Hann projection." if retarded else
                       "Full 395-bin two-day population with the published 16-sample harmonic response."),
                renderer="sequential_retardation" if retarded else "archived_Triangle",
                source_count=len(ids), source_ids_sha256=array_sha(ids,"<i8"), groups=count,
                source_writes_min=int(touched.min()),source_writes_max=int(touched.max()),
                coefficients_G_sha256=array_sha(coefficient[0],"<c16"),
                coefficients_P_sha256=array_sha(coefficient[1],"<c16"),
                added_full_covariance_dense_matrices=0,
                observation_dimensions=n, projection_dimensions=h,
                archived_projected_kernel_sha256=sha(HISTORICAL),
                archived_projected_kernel_relative_l2_by_band=errors,
                max_archived_projected_kernel_relative_l2=max(errors),
                populations_and_phase_epoch_tcb_s=0,
                cross_day_action_norm_by_band=cross_day,
                cross_core_action_norm_by_band=cross_core,
                unweighted_band_factor_fingerprints=[x.hexdigest() for x in band_fingerprints],
                artifact_sha256=sha(artifact), wall_seconds=perf_counter()-now)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--protocol",type=Path,default=PROTOCOL)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--reverse",action="store_true")
    cli.add_argument("--retarded",action="store_true")
    opts = cli.parse_args()
    opts.output.mkdir(parents=True,exist_ok=True)
    result = streamed_population(json.loads(opts.protocol.read_text()),opts.output,opts.reverse,opts.retarded)
    result["protocol_sha256"] = sha(opts.protocol)
    with (opts.output/"streamed-actions.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
    print("PASS full population covariance action and archived 60D overlap",flush=True)
