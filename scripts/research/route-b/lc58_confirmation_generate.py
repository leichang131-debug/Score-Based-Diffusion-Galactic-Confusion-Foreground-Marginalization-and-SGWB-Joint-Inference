"""Materialize one registered block of projected TDC II observations."""
from pathlib import Path
import runpy

import numpy as np


def make_generator(P, s, namespaces):
    """Prepare the existing TDC II simulator and return a bounded block callable."""
    from sgwb_diffusion.physics.tdcii_finite_window import complex_to_real
    from sgwb_diffusion.likelihoods.tdcii_null_basis import XYZ_BASIS

    read, arrays, digest, check = (P[k] for k in ("read", "arrays", "digest", "check"))
    src, prep = P["L"], P["EVIDENCE"]
    cfg = s["cfg"]
    check(set(namespaces) == {"G", "P"} and len(set(namespaces.values())) == 2,
          "Separate G/P namespaces")
    check(cfg["historical_sealed_namespace"] not in namespaces.values(), "Historical seal")
    prep_spans = {law: set() for law in namespaces}
    for benchmark in read(prep/"chunk-benchmark.json")["source_blocks"]:
        law = benchmark["law"]
        if namespaces[law] == cfg["dev_namespaces"][law]:
            first = benchmark["replicate_start"]
            prep_spans[law].update((1, i) for i in range(first, first + benchmark["n"]))

    hash_fields = ("noise_hash", "foreground_hash", "observation_hash")
    history = {name: set() for name in hash_fields}
    for collection in P["S"]["prior_sets"]():
        for name in hash_fields:
            history[name].update(collection[name])
    old = P["SCREEN"]/"physical/observations.npz"
    check(digest(old) == read(P["SCREEN"]/"screen-decision.json")["physical_sha256"],
          "LC5.7 cohort identity")
    pilot = prep/"pilot.npz"
    check(digest(pilot) == read(prep/"pilot.json")["archive_sha256"], "LC5.8 pilot identity")
    for archive in (old, pilot):
        with np.load(archive, allow_pickle=False) as observed:
            for name in hash_fields:
                history[name].update(observed[name])
            if archive == pilot:
                for law, center, replica in zip(observed["law"], observed["center"],
                                                observed["replicate"], strict=True):
                    if namespaces[law] == cfg["dev_namespaces"][law]:
                        prep_spans[law].add((int(center), int(replica)))

    context = runpy.run_path(str(P["SCRIPTS"]/"run-tdcii-p6-pn.py"))["load_context"](point_index=1)
    check(len(context[7]) == 218547 and len(context[3]) == 395, "Frozen physical catalogue")
    cache_root = P["R"]["ARCHIVE"].parent/"route-a/p3-tdcii-correlated"
    cache_path = cache_root/"finite-window-cache.npz"
    check(digest(cache_path) == read(cache_root/"verification.json")["cache_sha256"],
          "Frozen finite-window cache")
    cache = arrays(cache_path)
    psds, project, frequency = src["M"]["stationary_setup"](context)
    online = P["kernel"]()
    positions = np.asarray(cfg["positions"])
    dim = cfg["dimension"]
    prior_cov = complex_to_real(cache["galactic_left"], cache["galactic_pseudo"])
    order = np.arange(dim).reshape(2, 2, len(positions), 3).transpose(1, 2, 0, 3).ravel()
    transform = np.kron(np.eye(dim//3), XYZ_BASIS)[order]*np.tile([1, 1, 1, -1, -1, -1], dim//6)[:, None]
    prior_cov = transform@prior_cov@transform.T
    laws = {"G": "G_control", "P": "ten_test"}
    physical = {**s["phys"], "namespaces": {kind: namespaces[law] for law, kind in laws.items()}}
    tags = physical["phase_and_component_tags"]
    rng = P["LC3"]["rng"]
    joint = P["J"]
    relative_peak = src["M"]["LC5"]["relative_peak"]

    def generate(center, law, start, stop):
        check(0 <= center < len(s["centers"]) and law in laws and
              0 <= start < stop <= 2**32 and stop-start <= cfg["chunk_rows"],
              "Registered physical block")
        replicas = np.arange(start, stop, dtype=np.int64)
        check(not any((center, i) in prep_spans[law] for i in replicas), "Development stream overlap")
        keys = [(laws[law], center, int(i)) for i in replicas]
        quadratures, band = src["phase_library"](context, cache, physical, keys, positions)
        band_error = relative_peak(band, prior_cov)
        check(np.isfinite(band_error) and band_error < 1e-10, "DWD cached moments")
        theta = s["centers"][center]
        weights, _, parts, _, covariance, derivative = src["center_moments"](
            theta, cache, band, project, psds, frequency, positions
        )
        factor = joint.covariance_factor(covariance)
        projection_error = np.max(np.abs(joint.whiten_covariance(online(theta)-covariance, *factor)))
        check(np.isfinite(projection_error) and projection_error < 1e-7,
              "Independent projection/online overlap")
        foreground = np.einsum("b,bnd->nd", weights, quadratures)
        noise = np.zeros_like(foreground)
        for name, part in zip(("ACC", "OMS", "AST", "SW"), parts, strict=True):
            chol, scale = joint.covariance_factor(part)
            draws = np.stack([rng(namespaces[law], center, tags[name], int(i)).standard_normal(dim)
                              for i in replicas])
            noise += (draws@chol.T)*scale
        y = foreground + noise
        scores = src["einsum_cov"](s["dirs"], derivative)
        check(y.shape == (len(replicas), dim) and covariance.shape == (dim, dim) and
              scores.shape == (3, dim, dim) and
              all(np.isfinite(x).all() for x in (y, foreground, noise, covariance, scores)),
              "Finite projected observation and covariance")
        hashes = {}
        for field, values in zip(hash_fields, (noise, foreground, y), strict=True):
            hashed = np.asarray([joint.row_hash(row) for row in values])
            unique = set(hashed)
            check(len(unique) == len(replicas) and not unique.intersection(history[field]),
                  f"Reused physical {field}")
            hashes[field] = hashed
        return dict(y=y, C=covariance, C_score=scores, replicate=replicas, **hashes,
                    band_cov_relative_error=np.asarray(band_error),
                    projection_online_whitened_error=np.asarray(projection_error))

    return generate
