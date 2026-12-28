"""High-precision delay and spatial nodes for the fixed 06.5a source chart."""
import ctypes
from pathlib import Path
from types import SimpleNamespace

import mpmath as mp
import numpy as np

from tdcii_precise_delay_nodes import (
    as_binary64,
    as_mp_table,
    cox_basis,
    de_boor,
    delayed_pair,
    fingerprint,
    independent_pair,
    interval_de_boor,
    interval_pair,
    interval_splines,
    spline_table,
)
from tdcii_stable_finite_arm import StableFiniteArm


FIELD_SLICES = {
    "arm": slice(0, 3),
    "polarization_arm": slice(3, 6),
    "delay": slice(6, 8),
    "receiver_position_s": slice(8, 11),
    "sender_position_s": slice(11, 14),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def spatial_tables(orbit):
    """Extract exact binary64 data of the fitted SciPy cubic B-splines."""
    result = {}
    for kind, providers in (("arm", orbit.ArmVectorfunctions()),
                            ("position", orbit.Positionfunctions())):
        for label, provider in providers.items():
            spline = provider._spline
            require(spline.k == 3 and spline.c.ndim == 2 and spline.c.shape[1] == 3
                    and len(spline.t) == len(spline.c) + spline.k + 1
                    and np.isfinite(spline.t).all() and np.isfinite(spline.c).all(),
                    "Unexpected spatial spline")
            for component, coefficients in enumerate(spline.c.T):
                result[kind, label, component] = spline.t, coefficients, spline.k
    require(set(k[1] for k in result if k[0] == "position") == {"1", "2", "3"}
            and set(k[1] for k in result if k[0] == "arm") == {"12", "13", "21", "23", "31", "32"},
            "Missing fixed spatial tracks")
    return result


def path_terms(paths):
    terms = [(channel, float(sign), link, tuple(branch))
             for channel, links in enumerate(paths)
             for link, branches in links.items() for sign, branch in branches]
    require(len(terms) == 48, "Unexpected XYZ2 term count")
    return terms


def evaluated_nodes(times, terms, light_tables, space_tables, speed, *, digits, mode):
    """Evaluate both delay paths and the exact decoded cubic spatial tables."""
    shape = (2, len(terms), len(times), 14)
    result = np.empty(shape, dtype=object)
    with mp.workdps(digits + 22 if mode == "interval" else digits):
        if mode == "interval":
            iv_digits = mp.iv.dps
            mp.iv.dps = digits
        try:
            if mode == "interval":
                scalar = lambda x: mp.iv.mpf(float(x))
                delays = interval_splines(light_tables)
                spatial = interval_splines(space_tables)
                interp = interval_de_boor
                light_path = interval_pair
            elif mode in {"production", "basis"}:
                scalar = as_binary64
                delays = {key: as_mp_table(value) for key, value in light_tables.items()}
                spatial = {key: as_mp_table(value) for key, value in space_tables.items()}
                interp = de_boor if mode == "production" else cox_basis
                light_path = (
                    lambda tables, branch, link, epoch: delayed_pair(tables,branch,link,epoch,de_boor)
                ) if mode == "production" else independent_pair
            else:
                raise ValueError("Unknown spatial evaluation path")

            def vector(kind, label, epoch):
                return [interp(spatial[kind,label,i], epoch) for i in range(3)]

            for term, (_, _, link, branch) in enumerate(terms):
                partner = link if link in {"12","23","31"} else link[::-1]
                for node, sample in enumerate(times):
                    epoch = scalar(sample)
                    arm = vector("arm", link, epoch)
                    polar = vector("arm", partner, epoch)
                    for side, (receiver_delay,sender_delay) in enumerate(
                            light_path(delays,branch,link,epoch)):
                        # Both positions use the original delayed reception epoch.
                        # The extra link flight time is already in sender_delay.
                        reception = epoch-receiver_delay
                        receiver = [x/scalar(speed) for x in vector("position",link[0],reception)]
                        sender = [x/scalar(speed) for x in vector("position",link[1],reception)]
                        result[side,term,node] = [
                            *arm,*polar,receiver_delay,sender_delay,*receiver,*sender,
                        ]
        finally:
            if mode == "interval":
                mp.iv.dps = iv_digits
    return result


def upward_float(value):
    return float(np.nextafter(float(value), np.inf)) if value else 0.


def geometry_precision(received, basis70, basis100, intervals, *, split_gate, basis_gate):
    limbs = np.empty(received.shape + (2,), dtype=np.float64)
    fields = {k: dict(basis_gap=mp.mpf(0), convergence_gap=mp.mpf(0),
                      interval_width=mp.mpf(0), split_radius=mp.mpf(0), entries=0)
              for k in FIELD_SLICES}
    with mp.workdps(120):
        for idx in np.ndindex(received.shape):
            key = next(k for k,s in FIELD_SLICES.items() if s.start <= idx[-1] < s.stop)
            x, p, q, interval = received[idx], basis70[idx], basis100[idx], intervals[idx]
            lo, hi = mp.make_mpf(interval.a._mpi_[0]), mp.make_mpf(interval.b._mpi_[1])
            require(lo <= x <= hi and lo <= q <= hi, "Decoded-table interval containment failed")
            high = float(x)
            low = float(x - as_binary64(high))
            split = as_binary64(high)+as_binary64(low)
            require(abs(low) <= abs(np.spacing(high))*.5 or high == low == 0.,
                    "Overlapping spatial limbs")
            limbs[idx] = high, low
            values = fields[key]
            values["entries"] += 1
            for path, delta in (
                ("basis_gap",abs(x-q)), ("convergence_gap",abs(p-q)),
                ("interval_width",hi-lo), ("split_radius",max(abs(split-lo),abs(split-hi))),
            ):
                values[path] = max(values[path], delta)
        for key, values in fields.items():
            require(values["split_radius"] <= split_gate, f"{key} packed interval exceeds target")
            require(max(values["basis_gap"], values["convergence_gap"]) <= basis_gate,
                    f"{key} independent spline evaluation exceeded target")
        summary = {k:{n:upward_float(x) if isinstance(x,mp.mpf) else x for n,x in d.items()}
                   for k,d in fields.items()}
        return limbs, summary


def spatial_snapshot(orbit, paths, times, speed, *, split_gate, basis_gate):
    """Check native high/low limbs against independent basis and outward intervals."""
    terms = path_terms(paths)
    light = spline_table(orbit)
    tables = spatial_tables(orbit)
    packed, references, receipts = [], [], []
    for day, epochs in enumerate(times, start=1):
        require(len(epochs)==16, "Changed frozen envelope node count")
        p = evaluated_nodes(epochs,terms,light,tables,speed,digits=100,mode="production")
        lo = evaluated_nodes(epochs,terms,light,tables,speed,digits=70,mode="basis")
        hi = evaluated_nodes(epochs,terms,light,tables,speed,digits=100,mode="basis")
        interval = evaluated_nodes(epochs,terms,light,tables,speed,digits=85,mode="interval")
        limbs, receipt = geometry_precision(p,lo,hi,interval,split_gate=split_gate,basis_gate=basis_gate)
        with mp.workdps(110):
            difference = {k:upward_float(max(abs(x-y) for x,y in zip(p[0,:,:,s].flat,p[1,:,:,s].flat,strict=True)))
                          for k,s in FIELD_SLICES.items()}
        packed.append(np.ascontiguousarray(limbs.reshape(2,48,16,28)))
        references.append((lo,hi))
        receipts.append({"day":day, "coordinates":receipt, "between_path_input_max_abs":difference,
                         "epoch_sha256":fingerprint(epochs), "geometry_sha256":fingerprint(packed[-1])})
    all_limbs = np.stack(packed,axis=1)
    return terms, all_limbs, references, {
        "days":receipts, "node_count":2*2*48*16,
        "scalar_count":2*2*48*16*14, "spatial_node_sha256":fingerprint(all_limbs),
        "split_abs_target":split_gate,"basis_abs_target":basis_gate,
        "production_decimal_digits":100, "independent_decimal_digits":[70,100],
        "interval_decimal_digits":85,
        "frozen_fitted_spatial_tables":[{
            "provider":k[0],"link_or_body":k[1],"component":k[2],"degree":d,
            "knots_sha256":fingerprint(t),"coefficients_sha256":fingerprint(c)}
            for k,(t,c,d) in sorted(tables.items())],
        "frozen_fitted_delay_tables":[{
            "link":k,"degree":d,"knots_sha256":fingerprint(t),"coefficients_sha256":fingerprint(c)}
            for k,(t,c,d) in sorted(light.items())],
        "spline_fit_error_enclosed":False, "physical_orbit_error_enclosed":False,
        "position_epoch":"Frozen delayed reception epoch for receiver and sender pair",
    }


def oracle_terms(terms, scalars):
    """Expose high-precision scalars to the independent complex MP envelope."""
    values = []
    for i, (channel, sign, _, _) in enumerate(terms):
        fields = {name:scalars[i,:,s] for name,s in FIELD_SLICES.items() if name != "delay"}
        values.append(SimpleNamespace(channel=channel,sign=sign,**fields))
    return values


class PreciseSpatialFiniteArm(StableFiniteArm):
    """Use the frozen 28-double ABI and retain all geometry limbs in products."""

    def __init__(self, library, terms, times, start, geometry):
        self.library = ctypes.CDLL(str(Path(library).resolve()))
        self.evaluate = self.library.tdcii_render_precise_spatial_dd
        dp, ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
        self.evaluate.argtypes = [
            dp,ctypes.c_size_t,dp,ctypes.c_size_t,ctypes.c_double,dp,ip,dp,ctypes.c_size_t,dp,
        ]
        self.evaluate.restype = ctypes.c_int
        self.times = np.ascontiguousarray(times,dtype=np.float64)
        self.start = float(start)
        self.geometry = np.ascontiguousarray(geometry,dtype=np.float64)
        self.channels = np.ascontiguousarray([row[0] for row in terms],dtype=np.intc)
        self.signs = np.ascontiguousarray([row[1] for row in terms],dtype=np.float64)
        require(len(terms)==48 and self.times.shape==(16,) and self.geometry.shape==(48,16,28)
                and np.isfinite(self.geometry).all() and np.isfinite(self.times).all()
                and np.isfinite(self.start), "Invalid precise spatial geometry")
