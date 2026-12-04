"""Batched P/G draws for the registered finite-window TDC II model."""

import numpy as np

from .tdcii_convergence import complex_envelope, windowed_branches
from .tdcii_gb import tdifly_parameters


def rng_for(root, stream, point, realization):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([root, stream, point, realization])))


def population_ensemble(make, rows, weights, layout, times, engine, seeds, probes, *, full_pseudo=False):
    """Compute source responses once and propagate independent phase/Gaussian draws."""
    nb = len(layout["rfft_bin_indices"])
    bins = layout["rfft_bin_indices"]
    nf = layout["fft_samples"]
    dt = layout["cadence_s"]
    count = layout["raw_samples_per_segment"]
    crop = (count - nf) // 2
    harmonic = np.arange(-engine["half_period_harmonics"], engine["half_period_harmonics"] + 1)
    centers = np.rint(rows[:, 1] * nf * dt).astype(int)
    order = np.argsort(centers, kind="stable")
    blocks = np.split(order, np.flatnonzero(np.diff(centers[order])) + 1)
    ns, nr = len(seeds), len(seeds[0])
    totals = np.zeros((2, ns, nr, 2, nb, 3), dtype=complex)
    csd = np.zeros((ns, 2, nb, 3, 3), dtype=complex)
    pseudo_blocks = np.zeros_like(csd) if full_pseudo else None
    a_probe = np.zeros((len(rows), 2, len(probes), 3), dtype=complex)
    b_probe = np.zeros_like(a_probe)
    for day in range(2):
        # Reset every stream to the same initial state across both days.
        p_rng = [rng_for(*x[0]) for point in seeds for x in point]
        g_rng = [rng_for(*x[1]) for point in seeds for x in point]
        first = day * count + crop
        gen = make(times[first:first + nf], engine["envelope_samples"])
        for group in blocks:
            center = centers[group[0]]
            local = bins[np.abs(bins - center) <= engine["radius_bins"]]
            pos = local - bins[0]
            for idx in np.array_split(group, 1 + (len(group) - 1) // engine["batch_size"]):
                n = len(idx)
                phi = np.stack([r.uniform(0, 2 * np.pi, n) for r in p_rng])
                normals = np.stack([r.standard_normal((n, 2)) for r in g_rng])
                if not len(local):
                    continue
                subset = rows[idx]
                analytic = gen(tdifly_parameters(subset), domain="frequency")
                env = complex_envelope(analytic, gen, subset[:, 1], harmonic)
                a, b = windowed_branches(env, subset[:, 1], local[None], harmonic, nf, dt)
                scaling = np.repeat(weights[:, idx], nr, axis=0)
                pg = np.exp(1j * phi) * scaling
                gg = (normals[..., 0] + 1j * normals[..., 1]) * (scaling / np.sqrt(2))
                flat_a, flat_b = a.reshape(n, -1), b.reshape(n, -1)
                for law, z in enumerate((gg, pg)):
                    draw = (z @ flat_a + z.conj() @ flat_b).reshape(ns, nr, len(local), 3)
                    totals[law, :, :, day][:, :, pos, :] += draw
                w2 = weights[:, idx]**2
                m = (a.conj()[..., :, None]*a[..., None, :]
                     + b.conj()[..., :, None]*b[..., None, :])
                csd[:, day][:, pos] += np.einsum("pn,nkij->pkij", w2, m)
                if full_pseudo:
                    p = a[..., :, None] * b[..., None, :] + b[..., :, None] * a[..., None, :]
                    pseudo_blocks[:, day][:, pos] += np.einsum("pn,nkij->pkij", w2, p)
                for j, probe in enumerate(probes):
                    match = np.flatnonzero(pos == probe)
                    if len(match):
                        a_probe[idx, day, j] = a[:, match[0]]
                        b_probe[idx, day, j] = b[:, match[0]]
    probe_moments = []
    a = a_probe.reshape(len(rows), -1)
    b = b_probe.reshape(len(rows), -1)
    for point, w in enumerate(weights):
        ap, bp = a*w[:, None], b*w[:, None]
        covariance = ap.conj().T @ ap + bp.conj().T @ bp
        pseudo = ap.T @ bp + bp.T @ ap
        individual_power = np.abs(ap)**2 + np.abs(bp)**2
        squared_power = np.sum(individual_power**2, axis=0)
        fourth_cumulant_deficit = squared_power + 2*np.sum(np.abs(ap*bp)**2, axis=0)
        power = np.diag(covariance).real
        gaussian_power_variance = power**2 + np.abs(np.diag(pseudo))**2
        probe_moments.append({
            "covariance": covariance, "pseudo": pseudo,
            "effective_source_counts": power**2 / squared_power,
            "analytic_population_over_gaussian_power_variance": 1 - fourth_cumulant_deficit/gaussian_power_variance,
        })
        if full_pseudo:
            probe_moments[-1]["pseudo_blocks"] = pseudo_blocks[point]
    return totals, csd, probe_moments
