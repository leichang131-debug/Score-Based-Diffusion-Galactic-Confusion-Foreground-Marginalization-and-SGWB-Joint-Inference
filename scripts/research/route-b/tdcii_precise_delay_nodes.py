"""Compute and independently check XYZ2 delay nodes on the frozen spline data."""

from bisect import bisect_right
import ctypes
from hashlib import sha256
from pathlib import Path

import mpmath as mp
import numpy as np

from tdcii_stable_finite_arm import StableFiniteArm


def as_binary64(number):
    return mp.mpf(float(number))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fingerprint(array):
    values = np.ascontiguousarray(array, dtype="<f8")
    return sha256(values.tobytes()).hexdigest()


def spline_table(orbit):
    tables = {}
    for name, spline in orbit.LTTfunctions().items():
        knots, coefficients, degree = spline._eval_args
        require(degree == 5, "Changed frozen FITPACK degree")
        knots, coefficients = map(lambda a: np.asarray(a, dtype=np.float64),
                                  (knots, coefficients))
        require(np.isfinite(knots).all() and np.isfinite(coefficients).all()
                and np.all(np.diff(knots) >= 0) and len(coefficients) == len(knots),
                "Invalid FITPACK representation")
        tables[name] = (knots, coefficients, degree)
    require(set(tables) == {"12", "13", "21", "23", "31", "32"}, "Wrong light links")
    return tables


def as_mp_table(table):
    t, c, d = table
    return tuple(map(as_binary64, t)), tuple(map(as_binary64, c)), d


def span(ts, d, x):
    require(ts[d] <= x < ts[-d-1], "Retarded query outside frozen half-open knot domain")
    return bisect_right(ts, x) - 1


def de_boor(table, x):
    """Local degree-d de Boor with a checked span and active knot denominators."""
    ts, cs, d = table
    knot = span(ts, d, x)
    active = list(cs[knot-d:knot+1])
    for depth in range(1, d+1):
        for j in range(d, depth-1, -1):
            i = knot-d+j
            low, high = ts[i], ts[i+d+1-depth]
            require(high > low, "Non-positive active knot width")
            fraction = (x-low)/(high-low)
            active[j] = (1-fraction)*active[j-1]+fraction*active[j]
    return active[-1]


def cox_basis(table, x):
    """Independent sum of the active B-spline basis weights times the coefficients."""
    ts, cs, d = table
    knot = span(ts, d, x)
    values = {knot: mp.mpf(1)}
    for degree in range(1, d+1):
        current = {}
        for i in range(knot-degree, knot+1):
            left = ts[i+degree]-ts[i]
            right = ts[i+degree+1]-ts[i+1]
            current[i] = ((x-ts[i])*values[i]/left if i in values and left else mp.mpf(0))
            if i+1 in values and right:
                current[i] += (ts[i+degree+1]-x)*values[i+1]/right
        values = current
    return mp.fsum(basis*cs[i] for i,basis in values.items())


def delayed_pair(tables, path, link, epoch, evaluate):
    """Production additive A and recursively retarded B delay nodes."""
    a = mp.fsum(evaluate(tables[label], epoch) for label in path)
    b = mp.mpf(0)
    for label in path:
        b += evaluate(tables[label], epoch-b)
    return (a, a+evaluate(tables[link], epoch-a)), (b, b+evaluate(tables[link], epoch-b))


def independent_pair(tables, path, link, epoch):
    """Use explicit emission epochs for the independent recursive accumulation."""
    a = mp.fsum(cox_basis(tables[label], epoch) for label in path)
    reception = epoch-a
    a_total = a+cox_basis(tables[link], reception)
    reception = epoch
    for label in path:
        reception -= cox_basis(tables[label], reception)
    b = epoch-reception
    emission = reception-cox_basis(tables[link], reception)
    return (a, a_total), (b, epoch-emission)


def interval_splines(tables):
    return {name:(ts, tuple(mp.iv.mpf(float(t)) for t in ts),
                  tuple(mp.iv.mpf(float(c)) for c in cs), degree)
            for name,(ts,cs,degree) in tables.items()}


def interval_de_boor(table, x):
    """Outward de Boor enclosure on exact spline data, splitting at an enclosed knot."""
    binary_knots, knots, cs, d = table
    lo = mp.make_mpf(x.a._mpi_[0])
    hi = mp.make_mpf(x.b._mpi_[1])
    a, b = (span(binary_knots, d, p) for p in (lo, hi))
    outcomes = []
    for knot in range(a, b+1):
        left = max(lo, as_binary64(binary_knots[knot]))
        right = min(hi, as_binary64(binary_knots[knot+1]))
        if right < left or binary_knots[knot] == binary_knots[knot+1]:
            continue
        active = list(cs[knot-d:knot+1])
        target = mp.iv.mpf([left, right])
        for depth in range(1, d+1):
            for j in range(d, depth-1, -1):
                i = knot-d+j
                low, high = knots[i], knots[i+d+1-depth]
                require(high > low, "Non-positive interval active knot width")
                fraction = (target-low)/(high-low)
                active[j] = (1-fraction)*active[j-1]+fraction*active[j]
        outcomes.append(active[-1])
    require(bool(outcomes), "Unenclosed retarded spline evaluation")
    low = min(mp.make_mpf(value.a._mpi_[0]) for value in outcomes)
    high = max(mp.make_mpf(value.b._mpi_[1]) for value in outcomes)
    return mp.iv.mpf([low, high])


def interval_pair(tables, path, link, epoch):
    t = mp.iv.mpf(float(epoch))
    a = sum((interval_de_boor(tables[label],t) for label in path),mp.iv.mpf(0))
    b = mp.iv.mpf(0)
    for label in path:
        b += interval_de_boor(tables[label],t-b)
    return (a, a+interval_de_boor(tables[link],t-a)), (b, b+interval_de_boor(tables[link],t-b))


def node_values(tables, terms, times, digits, mode):
    shape = (2, len(terms), len(times), 2)
    values = np.empty(shape, dtype=object)
    with mp.workdps(digits+20 if mode == "interval" else digits):
        if mode == "interval":
            interval_precision = mp.iv.dps
            mp.iv.dps = digits
        try:
            source = interval_splines(tables) if mode == "interval" else {
                name: as_mp_table(table) for name,table in tables.items()}
            for i, (link, path) in enumerate(terms):
                for j, time in enumerate(times):
                    t = as_binary64(time)
                    if mode == "interval":
                        result = interval_pair(source,path,link,t)
                    elif mode == "independent":
                        result = independent_pair(source,path,link,t)
                    else:
                        result = delayed_pair(source,path,link,t,de_boor)
                    values[:,i,j,:] = np.asarray(result,dtype=object)
        finally:
            if mode == "interval":
                mp.iv.dps = interval_precision
    return values


def snapshot_nodes(orbit, paths, builders, times, policy):
    """Return packed DD array, independent scalar tables and a JSON-safe certificate."""
    tabs = spline_table(orbit)
    order = [(link,tuple(path)) for channel in paths for link, branches in channel.items()
             for _,path in branches]
    term_keys = [(index,float(sign)) for index,channel in enumerate(paths)
                 for branches in channel.values() for sign,_ in branches]
    require(len(order)==48 and all(link in tabs and all(item in tabs for item in terms)
                                   for link,terms in order), "A/B optical path changed")
    require(len(builders)==len(times)==2, "Incorrect A/B/daily geometry input")
    per_day = []
    exact_reference = []
    limbs_by_day = []
    total_checked = 0
    for day, epochs in enumerate(times):
        require(len(epochs)==16, "Unexpected daily envelope nodes")
        for tracks in builders:
            require([(term.channel,term.sign) for term in tracks[day]] == term_keys,
                    "Response term order changed")
        produced = node_values(tabs,order,epochs,100,"production")
        ref70 = node_values(tabs,order,epochs,70,"independent")
        ref100 = node_values(tabs,order,epochs,100,"independent")
        intervals = node_values(tabs,order,epochs,85,"interval")
        limbs = np.empty(produced.shape+(2,), dtype=np.float64)
        with mp.workdps(110):
            audit = {"produced_vs_independent_100_s":mp.mpf(0),
                     "independent_70_vs_100_s":mp.mpf(0),
                     "interval_width_s":mp.mpf(0),
                     "split_error_outward_s":mp.mpf(0),
                     "old_A_vs_new_A_s":mp.mpf(0),
                     "old_B_vs_new_B_s":mp.mpf(0),
                     "high_only_fails_packing_target":0}
            for ix in np.ndindex(produced.shape):
                side, k, j, transmit = ix
                location = builders[side][day][k]
                old = (location.sender_delay if transmit else location.receiver_delay)[j]
                value = produced[ix]
                hi = float(value)
                lo = float(value-as_binary64(hi))
                require(abs(lo) <= np.spacing(hi)*0.5 or hi==lo==0., "Overlapping delay limbs")
                limbs[ix] = hi,lo
                lo_bound = mp.make_mpf(intervals[ix].a._mpi_[0])
                hi_bound = mp.make_mpf(intervals[ix].b._mpi_[1])
                require(lo_bound <= value <= hi_bound and lo_bound <= ref100[ix] <= hi_bound,
                        "Interval does not contain spline evaluations")
                split = as_binary64(hi)+as_binary64(lo)
                audit["produced_vs_independent_100_s"] = max(
                    audit["produced_vs_independent_100_s"],abs(value-ref100[ix]))
                audit["independent_70_vs_100_s"] = max(
                    audit["independent_70_vs_100_s"],abs(ref70[ix]-ref100[ix]))
                audit["interval_width_s"] = max(audit["interval_width_s"],hi_bound-lo_bound)
                audit["split_error_outward_s"] = max(audit["split_error_outward_s"],
                     abs(split-lo_bound),abs(split-hi_bound))
                digit = "AB"[side]
                old_shift = f"old_{digit}_vs_new_{digit}_s"
                audit[old_shift] = max(audit[old_shift],abs(value-as_binary64(old)))
                if abs(as_binary64(hi)-value)>policy["node_packing_limit_s"]:
                    audit["high_only_fails_packing_target"] += 1
            require(max(audit["produced_vs_independent_100_s"],audit["independent_70_vs_100_s"])
                    <= policy["basis_crosscheck_limit_s"],"Multiprecision basis evaluation changed")
            require(audit["split_error_outward_s"] <= policy["node_packing_limit_s"],
                    "Outward split error above frozen target")
            audit["A_vs_B_s"] = max(abs(x-y) for x,y in zip(produced[0].flat,produced[1].flat,strict=True))
        audit = {k: (float(np.nextafter(float(v),np.inf)) if v else 0.)
                 if isinstance(v,mp.mpf) else v for k,v in audit.items()}
        audit["packed_delay_sha256"] = [fingerprint(limbs[i]) for i in range(2)]
        audit["snapshot_times_sha256"] = fingerprint(epochs)
        audit["scalar_values_checked"] = int(produced.size)
        audit["day"] = day+1
        total_checked += produced.size
        per_day.append(audit)
        exact_reference.append((ref70,ref100))
        limbs_by_day.append(limbs)
    limbs = np.stack(limbs_by_day,axis=1)
    require(total_checked == 6144,"Incorrect total scalar delay count")
    receipt = {"nodes":total_checked//2, "scalar_delay_values":total_checked,
               "axes":{"days":len(times),"geometry_paths":len(builders),"terms_per_day":len(order),
                       "nodes_per_term":len(times[0]),"delays_per_node":2,"limbs_per_delay":2},
               "days":per_day,
               "spline_table":{link:{"knot_sha256":fingerprint(t),"coefficients_sha256":fingerprint(c),
                                     "degree":d} for link,(t,c,d) in sorted(tabs.items())},
               "packed_delay_sha256":fingerprint(limbs),
               "production_decimal_digits":100,"independent_decimal_digits":[70,100],
               "interval_decimal_digits":85,"upstream_spline_coefficients_certified":False,
               "retarded_spatial_coordinates_recomputed":False}
    return limbs,exact_reference,receipt


class PreciseDelayFiniteArm(StableFiniteArm):
    """Render stable half-angle responses with the two retained limbs of each delay."""

    def __init__(self, library, terms, times, start, limbs):
        self.library = ctypes.CDLL(str(Path(library).resolve()))
        self.evaluate = self.library.tdcii_render_precise_delay_dd
        double_ptr = ctypes.POINTER(ctypes.c_double)
        self.evaluate.argtypes = [
            double_ptr, ctypes.c_size_t, double_ptr, ctypes.c_size_t, ctypes.c_double,
            double_ptr, ctypes.POINTER(ctypes.c_int), double_ptr, ctypes.c_size_t, double_ptr,
        ]
        self.evaluate.restype = ctypes.c_int
        self.times = np.ascontiguousarray(times,dtype=np.float64)
        self.start = float(start)
        require(limbs.shape == (len(terms),len(times),2,2), "Invalid delay limb layout")
        self.geometry = np.ascontiguousarray([
            np.column_stack((term.arm,term.polarization_arm,limbs[k].reshape(len(times),4),
                             term.receiver_position_s,term.sender_position_s))
            for k,term in enumerate(terms)
        ],dtype=np.float64)
        self.channels = np.ascontiguousarray([term.channel for term in terms],dtype=np.intc)
        self.signs = np.ascontiguousarray([term.sign for term in terms],dtype=np.float64)
        require(self.times.shape==(16,) and len(terms)==48 and self.geometry.shape==(48,16,16)
                and np.isfinite(self.geometry).all() and np.isfinite(self.times).all()
                and np.isfinite(self.start),"Invalid two-limb native geometry")


def precise_reference_envelope(terms, times, start, source, scalar_delays):
    """Scalar MP response with separate complex exponentials and an independent delay array."""
    amp,f,fdot,_,incl,phase,longitude,latitude,psi=map(as_binary64,source)
    fddot=11*fdot**2/(3*f)
    wave=(-mp.cos(latitude)*mp.cos(longitude),-mp.cos(latitude)*mp.sin(longitude),-mp.sin(latitude))
    u=(mp.sin(longitude),-mp.cos(longitude),mp.mpf(0))
    v=(-mp.sin(latitude)*mp.cos(longitude),-mp.sin(latitude)*mp.sin(longitude),mp.cos(latitude))
    mu=mp.cos(incl)
    pplus=(1+mu**2)/2
    pcross=-1j*mu
    cp,sp=mp.cos(2*psi),mp.sin(2*psi)
    output=[[] for _ in range(3)]

    def dot(left,right):
        return mp.fsum(a*as_binary64(b) for a,b in zip(left,right,strict=True))

    for j,time in enumerate(map(as_binary64,times)):
        first=-mp.pi*(2*(f+fdot*time)+fddot*time**2)
        second=mp.pi*(fdot+fddot*time)
        third=-mp.pi*fddot/3

        def offset(delay):
            return delay*(first+delay*(second+delay*third))

        channel_terms=[[] for _ in range(3)]
        for i,term in enumerate(terms):
            polar=term.polarization_arm[j]
            un,vn=dot(u,polar),dot(v,polar)
            lp,lx=un**2-vn**2,2*un*vn
            antenna=pplus*(cp*lp+sp*lx)+pcross*(cp*lx-sp*lp)
            denominator=1-dot(wave,term.arm[j])
            require(abs(denominator)>mp.mpf("1e-12"),"Antenna denominator out of frozen scope")
            receive=scalar_delays[i,j,0]+dot(wave,term.receiver_position_s[j])
            send=scalar_delays[i,j,1]+dot(wave,term.sender_position_s[j])
            difference=mp.exp(1j*offset(send))-mp.exp(1j*offset(receive))
            channel_terms[term.channel].append(as_binary64(term.sign)*antenna*difference/denominator)
        vslow=2*mp.pi*f*as_binary64(start)+mp.pi*(fdot*time**2+fddot*time**3/3)+phase
        common=amp*mp.exp(1j*vslow)/2
        for sums,out in zip(channel_terms,output,strict=True):
            out.append(common*mp.fsum(sums))
    return output
