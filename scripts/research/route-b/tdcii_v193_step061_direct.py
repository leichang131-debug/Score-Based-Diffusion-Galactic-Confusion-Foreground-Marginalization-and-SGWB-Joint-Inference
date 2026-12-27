"""Direct selected-bin foreground reconstruction for v1.9.3 step 06.1."""

from collections import defaultdict
from hashlib import sha256
from time import perf_counter

import numpy as np

from sgwb_diffusion.physics.foreground import target_band_power
from sgwb_diffusion.physics.tdcii_convergence import complex_envelope
from sgwb_diffusion.physics.tdcii_detector import xyz2_p_strings
from sgwb_diffusion.physics.tdcii_gb import tdifly_parameters


def array_sha(values, dtype):
    return sha256(np.ascontiguousarray(values, dtype=dtype)).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def phase_coefficients(ids, randomness):
    """Recreate all archived phase streams without day or bin in any key."""
    root = [randomness[key] for key in ("development_root", "geometry_key", "parameter_center_key")]
    keys = [[*root, realization] for realization in randomness["realization_keys"]]
    gaussian, phases = [], []
    for key in keys:
        p, g = np.empty(len(ids)), np.empty((len(ids), 2))
        for position, source in enumerate(ids):
            base = [*key, 5, int(source)]
            p[position] = np.random.Generator(np.random.PCG64(np.random.SeedSequence(base))).uniform(0, 2*np.pi)
            base[-2] = 6
            g[position] = np.random.Generator(np.random.PCG64(np.random.SeedSequence(base))).standard_normal(2)
        gaussian.append((g[:, 0] + 1j*g[:, 1]) / np.sqrt(2))
        phases.append(p)
    gaussian = np.asarray(gaussian)
    phases = np.asarray(phases)
    unit = np.exp(1j*phases)
    return np.stack((gaussian[0], unit[0])), {
        "seed_keys_without_source_id": keys,
        "fixed_gaussian_coefficients_sha256": array_sha(gaussian[0], "<c16"),
        "fixed_uniform_phases_sha256": array_sha(phases[0], "<f8"),
        "fixed_unit_phase_coefficients_sha256": array_sha(unit[0], "<c16"),
        "archived_G_coefficient_array_sha256": array_sha(gaussian, "<c16"),
        "archived_P_coefficient_array_sha256": array_sha(unit, "<c16"),
        "phase_epoch_tcb_s": 0,
    }


def geometric_sum(cycles, length):
    """Finite complex exponential sum parametrized by cycles over the interval."""
    rate = cycles / length
    return length * np.sinc(cycles) / np.sinc(rate) * np.exp(1j*np.pi*(cycles-rate))


def hann_kernel(cycles, length):
    spacing = length/(length-1)
    return (0.5 * geometric_sum(cycles, length)
            - 0.25 * (geometric_sum(cycles-spacing, length) + geometric_sum(cycles+spacing, length)))


def selected_branches(envelope, frequencies, bins, harmonics, length, dt):
    """Construct requested RFFT rows directly from the fitted carrier envelope.

    Evaluate the finite Hann series in bin units. The rank-one term subtracts
    the unwindowed mean before the window is applied. The positive and negative
    carrier branches are built independently for real time-domain signals.
    """
    window_dft = hann_kernel(-bins, length)
    carrier_bins = frequencies * (dt*length)
    outputs = []
    for sign, amplitude in ((1, envelope), (-1, envelope.conj())):
        value = np.zeros((len(frequencies), len(bins), 3), dtype=np.complex128)
        for index, harmonic in enumerate(harmonics):
            cycles = sign*(carrier_bins + harmonic/2)
            response = hann_kernel(cycles[:, None] - bins, length)
            response -= geometric_sum(cycles, length)[:, None] * window_dft / length
            value += response[..., None] * amplitude[:, :, index].T[:, None, :]
        outputs.append(value)
    return outputs


def source_renderer(context, kind, frozen_layout):
    """Reuse frozen response physics, retaining the separate pair and D renderers."""
    _, _, layout, _, driver, orbit, _, _, _, engine, pilot, _, _ = context
    count = frozen_layout["raw_samples_per_day"]
    nfft, dt = frozen_layout["fft_samples"], frozen_layout["cadence_s"]
    days, crop = frozen_layout["days"], frozen_layout["crop_each_side"]
    require((layout["raw_samples_per_segment"], layout["fft_samples"], layout["cadence_s"]) == (count,nfft,dt),
            "Selected response window disagrees with original waveform input")
    sample_starts = np.arange(days)*count + crop
    files = driver.time_tcb_s
    np.testing.assert_array_equal(files[sample_starts] - crop*dt, frozen_layout["raw_day_starts_tcb_s"])
    harmonics = np.arange(-engine["half_period_harmonics"], engine["half_period_harmonics"]+1)
    links = xyz2_p_strings()
    sparse_samples = engine["envelope_samples"]
    if kind == "observation":
        from Triangle.Constants import C
        from sgwb_diffusion.physics.tdcii_cw_response import EqualArmCW

        sample_nodes = np.arange(sparse_samples)/sparse_samples
        fourier_design = np.exp(1j*np.pi*sample_nodes[:, None]*harmonics)
        inverse = np.linalg.pinv(fourier_design).T
        times = files[sample_starts]
        renderer = [EqualArmCW(orbit, links, t+nfft*dt*sample_nodes, C) for t in times]

        def fitted(rows):
            for start, simulator in zip(times, renderer, strict=True):
                values = simulator.envelope(rows).transpose(2,0,1)
                values *= (.5*np.exp(2j*np.pi*rows[:, 1]*start))[None,:,None]
                yield values @ inverse

        name = "06.0.2 sequential retarded response, frozen sparse envelopes"
    else:
        from Triangle.TDIFly import TDIFlyGB

        renderer = [TDIFlyGB(orbit, links, files[start:start+nfft], Nsparse=sparse_samples,
                            drop_points=pilot["waveform_drop_points"]) for start in sample_starts]

        def fitted(rows):
            theta = tdifly_parameters(rows)
            for simulator in renderer:
                response = simulator(theta, domain="frequency")
                yield complex_envelope(response, simulator, rows[:, 1], harmonics)

        name = "06.0.4 historical Triangle harmonic covariance"
    return fitted, harmonics, name


def sparse_groups(frequencies, edges, populated, nfft, dt):
    carrier = np.rint(frequencies*(nfft*dt)).astype(np.int64)
    source_band = np.digitize(frequencies, edges) - 1
    condensed = dict((band, slot) for slot, band in enumerate(populated))
    groups = defaultdict(list)
    for row, (band, nearest) in enumerate(zip(source_band,carrier,strict=True)):
        require(band in condensed, f"Source row {row} in an unregistered frequency band")
        groups[(condensed[band],int(nearest))].append(row)
    return carrier, groups


def selected_support(bins, radius, carrier):
    """Reference interval count per source by independently walking the bin axis."""
    # An interval around the carrier intersects a registered bin exactly when
    # that bin lies between the two sorted-interval endpoints.
    start = np.searchsorted(bins, carrier-radius, side="left")
    end = np.searchsorted(bins, carrier+radius, side="right")
    return end-start


def pack(block, basis):
    channels = block @ basis.T
    return np.stack((channels.real,-channels.imag),axis=-2).reshape(*channels.shape[:-1],6)


def coordinate_indices(bin_indices, n_bins, days):
    return (6*(np.arange(days)[:,None,None]*n_bins + bin_indices[None,:,None])
            + np.arange(6)[None,None,:]).ravel()


def direct_foreground(context, _old, kernel, ids, selections, cfg0602, theta_gb, kind):
    """Assemble each selected foreground vector or covariance without full-array slicing.

    Shared fitted waveforms at a carrier are evaluated only once on the union
    of active requested bins. Each layout accumulates its own selected data or
    weighted source products, retaining contributions between both days and
    any selected bins covered by the same source.
    """
    require(kind in {"observation", "covariance"}, "Unknown foreground mode")
    begin = perf_counter()
    frozen = cfg0602["observational_layout"]
    roster = cfg0602["canonical_guard_pool"]
    ids = np.asarray(ids, dtype=np.int64)
    require(len(ids) == roster["row_count"] == len(np.unique(ids)) == len(context[7])
            and array_sha(ids, "<i8") == roster["source_ids_sha256"], "Frozen ordered source IDs differ")
    nfft, dt = frozen["fft_samples"], frozen["cadence_s"]
    days = frozen["days"]
    lower, upper = frozen["full_fft_bin_inclusive"]
    selections = {name: np.asarray(selected) for name, selected in selections.items()}
    require(selections and all(bins.ndim == 1 and bins.size and bins.dtype.kind in "iu"
                              and np.all(np.diff(bins)>0) and lower <= bins[0] <= bins[-1] <= upper
                              for bins in selections.values()), "Invalid directly requested frequency bins")
    union = np.unique(np.concatenate(list(selections.values())))
    np.testing.assert_array_equal(union, np.arange(lower, upper+1))
    radius = context[9]["radius_bins"]
    batch_size = context[9]["batch_size"]
    basis = np.asarray(frozen["basis"])
    rows = context[7]
    carrier, groups = sparse_groups(rows[:,1],kernel["band_edges_hz"],kernel["populated_band_indices"],nfft,dt)
    theta = np.asarray(theta_gb, dtype=np.float64)
    if kind == "observation":
        require(theta.shape == (4,), "Use the frozen injection point for direct foreground observations")
        coefficient, phase_proof = phase_coefficients(ids, cfg0602["randomness"])
    else:
        require(theta.ndim in (1,2) and theta.shape[-1:] == (4,), "Expected one or more Galactic parameters")
        phase_proof = None
    power = target_band_power(kernel["band_edges_hz"],np.atleast_2d(theta),kernel["hubble_si"].item(),
                              kernel["reference_frequency_hz"].item(),order=kernel["quadrature_order"].item())
    ratio = power[:, kernel["populated_band_indices"]] / kernel["uncut_catalogue_power"]
    expected = {name: selected_support(bins,radius,carrier) for name,bins in selections.items()}
    used = {name: np.zeros(len(ids),dtype=np.int16) for name in selections}
    visited = np.zeros(len(ids),dtype=np.int8)
    dimensions = {name: days*6*len(bins) for name,bins in selections.items()}
    results = {name: np.zeros((len(ratio), d,d) if kind == "covariance" else (2,d))
               for name,d in dimensions.items()}
    if kind == "covariance":
        unweighted = {name: np.zeros((d,d)) for name,d in dimensions.items()}

        def add_band(band):
            for name, gram in unweighted.items():
                destination = results[name]
                # Bound scratch space with row slabs for multi-node full band.
                for lo in range(0,len(gram),256):
                    block = gram[lo:lo+256]
                    destination[:,lo:lo+len(block),:] += ratio[:,band,None,None]*block
                gram.fill(0.)

    build, harmonics, renderer = source_renderer(context,kind,frozen)
    previous_band, n_batches = None, 0
    for (band, center), members in sorted(groups.items()):
        if kind == "covariance" and previous_band is not None and band != previous_band:
            add_band(previous_band)
        previous_band = band
        first, last = np.searchsorted(union,[center-radius, center+radius+1])
        support = union[first:last]
        require(support.size > 0, "Frozen full roster includes an out-of-band source")
        # Determine incidence separately for each arbitrary requested layout.
        active = {}
        for name,bins in selections.items():
            retained = np.flatnonzero((center-radius <= bins) & (bins <= center+radius))
            if retained.size:
                columns = coordinate_indices(retained, len(bins), days)
                slots = np.searchsorted(support, bins[retained])
                np.testing.assert_array_equal(support[slots],bins[retained])
                active[name] = columns, slots
        source_rows = np.asarray(members,dtype=np.int64)
        visited[source_rows] += 1
        for name, (_, slots) in active.items():
            used[name][source_rows] = len(slots)
        for offset in range(0,len(members),batch_size):
            batch = source_rows[offset:offset+batch_size]
            source_frequency = rows[batch,1]
            branches = [selected_branches(fitted,source_frequency,support,harmonics,nfft,dt)
                        for fitted in build(rows[batch])]
            plus, minus = (np.stack(branch,axis=1) for branch in zip(*branches,strict=True))
            if kind == "covariance":
                cosine, sine = (pack(side,basis) for side in (plus+minus,1j*(plus-minus)))
                for name,(columns,slots) in active.items():
                    x, y = (arr[:,:,slots].reshape(len(batch),-1) for arr in (cosine,sine))
                    unweighted[name][np.ix_(columns,columns)] += (x.T@x+y.T@y)*.5
            else:
                # Evaluate P and G with the complex branch/conjugate expression,
                # separate from the archived real cosine/sine accumulation.
                value = coefficient[:,batch] * np.sqrt(ratio[0,band])
                accumulated = (value@plus.reshape(len(batch),-1)+value.conj()@minus.reshape(len(batch),-1))
                packed = pack(accumulated.reshape(2,days,-1,3),basis)
                for name,(columns,slots) in active.items():
                    results[name][:,columns] += packed[:,:,slots].reshape(2,-1)
            n_batches += 1
    if kind == "covariance":
        add_band(previous_band)
    require(np.all(visited==1), "Source group enumeration omitted or duplicated a row")
    coverage = {}
    for name,bins in selections.items():
        hit = used[name]
        np.testing.assert_array_equal(hit,expected[name])
        coverage[name] = {
            "bins_per_day": len(bins), "nonempty_source_count": int(np.count_nonzero(hit)),
            "nonempty_source_ids_sha256": array_sha(ids[hit>0],"<i8"),
            "selected_bins_per_ordered_source_sha256": array_sha(hit,"<i8"),
            "source_bin_incidences_per_day": int(hit.sum()),
            "source_bin_incidences_across_days": int(days*hit.sum()),
            "source_ids_counted_by_response_mask": True,
            "sources_in_multiple_selected_bins": int(np.count_nonzero(hit>1))
        }
    if kind == "covariance" and theta.ndim == 1:
        results = {name:value[0] for name,value in results.items()}
    return results, {
        "kind": kind, "renderer": renderer, "independent_selected_kernel": "finite Hann DFT series in bin units",
        "source_ids_sha256": array_sha(ids,"<i8"), "source_count": len(ids),
        "source_visits_min": int(visited.min()), "source_visits_max": int(visited.max()),
        "groups": len(groups), "batches": n_batches, "phase_identity": phase_proof,
        "foreground_parameters": theta.tolist(), "selections": coverage,
        "elapsed_seconds": perf_counter()-begin
    }


def closure_relative(got, expected):
    denominator = np.linalg.norm(expected)
    return float(np.linalg.norm(got-expected)/denominator) if denominator else float(np.any(got != expected))


def crossing_source_controls(context, ids, protocol0602, controls):
    """Test real two-source response over a registered spectral and day boundary."""
    from Triangle.Constants import C
    from sgwb_diffusion.physics.tdcii_cw_response import EqualArmCW

    limit = 1e-10
    layout = protocol0602["observational_layout"]
    radius = context[9]["radius_bins"]
    days, nraw = (layout[key] for key in ("days", "raw_samples_per_day"))
    nfft, dt, crop = (layout[key] for key in ("fft_samples", "cadence_s", "crop_each_side"))
    bases = np.asarray(layout["basis"])
    split = controls["split_fft_bin"]
    bins = np.arange(split-3,split+3)
    lower, upper = layout["full_fft_bin_inclusive"]
    require(lower <= bins[0] < bins[-1] <= upper, "Crossing test needs bins on both sides of the frozen seam")
    source_ids = np.asarray(controls["paired_source_ids"], dtype=np.int64)
    require(len(source_ids)==2 and source_ids[0]==controls["single_source_id"] and source_ids[0]!=source_ids[1],
            "Frozen single and paired controls disagree")
    mapping = {int(tag):slot for slot,tag in enumerate(ids)}
    roster_slots = np.array([mapping[int(tag)] for tag in source_ids])
    rows = context[7][roster_slots]
    carriers = rows[:,1]
    require(np.all(abs(np.rint(carriers*(nfft*dt))[:,None]-bins)<=radius),
            "Both controls must have response support on both sides of the spectral seam")

    build, harmonics, _ = source_renderer(context,"observation",layout)
    envelope = list(build(rows))

    def render_selected(selection):
        branches = [selected_branches(day,carriers,selection,harmonics,nfft,dt) for day in envelope]
        a,b = (np.stack(branch,axis=1) for branch in zip(*branches,strict=True))
        return tuple(pack(x,bases) for x in (a+b,1j*(a-b)))

    joined = render_selected(bins)
    left, right = render_selected(bins[:3]), render_selected(bins[3:])
    merged = tuple(np.concatenate((lo,hi),axis=2) for lo,hi in zip(left,right,strict=True))
    fft_split = max(closure_relative(x,y) for x,y in zip(merged,joined,strict=True))

    # Materialize sampled waveforms on the actual crop, with phase inherited
    # from the common TCB epoch; numpy's FFT is independent of the finite sum.
    local_phase = np.arange(nfft)/nfft
    chart = np.exp(1j*np.pi*harmonics[:,None]*local_phase)
    waves = np.stack([2*((day @ chart).transpose(1,2,0)
                        * np.exp(2j*np.pi*carriers[:,None]*dt*np.arange(nfft))[...,None])
                       for day in envelope],axis=1)

    def fft_pack(values):
        demeaned = values-values.mean(axis=-2,keepdims=True)
        return pack(np.fft.rfft(demeaned*np.hanning(nfft)[None,None,:,None],axis=-2)[:,:,bins],bases)

    brute_a, brute_b = fft_pack(waves.real), fft_pack(-waves.imag)
    fft_sample = max(closure_relative(a,b) for a,b in zip(joined,(brute_a,brute_b),strict=True))
    root = [protocol0602["randomness"][name] for name in ("development_root","geometry_key","parameter_center_key")]
    pair = protocol0602["randomness"]["realization_keys"][0]
    phase = np.array([np.random.Generator(np.random.PCG64(
        np.random.SeedSequence([*root,pair,5,int(row)]))).uniform(0,2*np.pi) for row in source_ids])
    source_projection = (np.cos(phase)[:,None,None,None]*merged[0]
                         +np.sin(phase)[:,None,None,None]*merged[1])
    phase_wave = (waves*np.exp(1j*phase)[:,None,None,None]).real
    reference_per_source = fft_pack(phase_wave)
    summed_direct = fft_pack(phase_wave.sum(axis=0,keepdims=True))[0]
    single_error = closure_relative(source_projection[0],reference_per_source[0])
    pair_error = closure_relative(source_projection.sum(axis=0),summed_direct)
    missing_source = closure_relative(source_projection[0],summed_direct)

    # An eight-angle quadrature gives the phase covariance independently of the
    # cosine/sine Gram. Never zero products between the two frequency sides.
    modes_a,modes_b = [part.reshape(2,-1) for part in merged]
    d = days*6*len(bins)
    gram = np.zeros((d,d))
    gp_quad = np.zeros((d,d))
    gauss_angles = np.arange(8)*np.pi/4
    for mode_a,mode_b in zip(modes_a,modes_b,strict=True):
        gram += (np.outer(mode_a,mode_a)+np.outer(mode_b,mode_b))/2
    for a,b in zip(brute_a.reshape(2,-1),brute_b.reshape(2,-1),strict=True):
        for angle in gauss_angles:
            vector = np.cos(angle)*a + np.sin(angle)*b
            gp_quad += np.outer(vector,vector)/len(gauss_angles)
    cross_covariance_error = closure_relative(gram,gp_quad)
    left_columns = coordinate_indices(np.arange(3),len(bins),days)
    right_columns = coordinate_indices(np.arange(3,len(bins)),len(bins),days)
    cross_frequency = float(np.linalg.norm(gram[np.ix_(left_columns,right_columns)]))
    cross_day = float(np.linalg.norm(gram[:d//2,d//2:]))

    driver, orbit = context[4:6]
    sample_times = driver.time_tcb_s
    midpoint_errors = {}
    for label,time in (("civil_midnight_tcb_s",controls["civil_midnight_tcb_s"]),
                       ("day_join_tcb_s",controls["day_join_tcb_s"])):
        in_range = sample_times[(time-3*dt<=sample_times)&(sample_times<=time+3*dt)]
        require(len(in_range)==7 and in_range[3]==time, "Expected registered physical samples across time seam")
        whole = EqualArmCW(orbit,xyz2_p_strings(),in_range,C)
        source_whole = whole.remodulate(whole.envelope(rows),carriers,in_range)
        split_wave = []
        for time_slice in (in_range[:3],in_range[3:]):
            local = EqualArmCW(orbit,xyz2_p_strings(),time_slice,C)
            split_wave.append(local.remodulate(local.envelope(rows),carriers,time_slice))
        # Physical time-domain seam control uses the exact response at the
        # sampled points, avoiding any cross-day reset or interpolation.
        joined_time = np.concatenate(split_wave,axis=1)
        midpoint_errors[label] = closure_relative(joined_time,source_whole)
    gate_checks = (fft_split,fft_sample,single_error,pair_error,cross_covariance_error,*midpoint_errors.values())
    require(max(gate_checks)<=limit and cross_frequency>0 and cross_day>0 and missing_source>limit,
            f"Frequency/time crossing or omitted-source diagnostic failed: {gate_checks}, {missing_source}")
    return {
        "single_source_id": int(source_ids[0]), "paired_source_ids": source_ids.tolist(),
        "fft_bins": bins.tolist(), "split_fft_bin": split,
        "source_epoch_tcb_s": 0, "phase_key_without_source_id_or_role": [*root,pair],
        "phase_sha256": array_sha(phase,"<f8"),
        "direct_split_vs_union_l2": fft_split, "literal_fft_vs_finite_sum_l2": fft_sample,
        "single_source_l2": single_error, "pair_additivity_l2": pair_error,
        "per_source_phase_quadrature_vs_gram_frobenius": cross_covariance_error,
        "nonzero_cross_frequency_covariance_frobenius": cross_frequency,
        "nonzero_cross_day_covariance_frobenius": cross_day,
        "raw_time_seam_relative": midpoint_errors, "relative_gate": limit,
        "drop_source_control_rejected": missing_source>limit, "drop_source_relative_mismatch": missing_source,
        "both_sources_reach_both_days_and_frequency_sides": True, "passed": True
    }
