"""Optional FP64 microbenchmark. Run from the repository root with an external bank."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
RESULTS = ROOT / "results/research/route-b"
CONFIGS = ROOT / "configs/research/route-b"
SCRIPTS = ROOT / "scripts/research/route-b"
sys.path[:0] = [str(ROOT / "src"), str(SCRIPTS)]

from sgwb_diffusion.likelihoods.tdcii_stationary_spectrum import stationary_component_psds
from sgwb_diffusion.physics.foreground import target_band_power
from tdcii_v193_step062_gaussian import DenseGaussian
from tdcii_v193_step065_physical import group_head


def read(path):
    return path.read_text(encoding="utf-8")


def checked(path, fingerprint):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != fingerprint:
            raise ValueError(f"SHA-256 mismatch: {path}")
    return path


def field(path, name):
    with np.load(path, allow_pickle=False) as archive:
        return archive[name]


def load_models():
    location = RESULTS / "v193-step064"
    manifest = json.loads(read(location / "training-receipt.json"))
    axes = field(checked(location / "frames.npz", manifest["frame_file_sha256"]),
                 "f395-0__axis")
    models = []
    for seed in ("2612930742", "2612930743"):
        rec = manifest["windows"]["f395-0"]["runs"][seed]["arms"]["B"]
        with np.load(checked(location / rec["model_file"], rec["model_sha256"]),
                     allow_pickle=False) as net:
            models.append(dict(net, axis=axes))
    return models


def test_cases():
    theta = field(RESULTS / "v193-step062/solver-witness.npz", "theta")
    x, u = theta[0], theta[28]
    p = u.copy()
    p[[7, 9]] = x[[7, 9]]
    q = u.copy()
    q[9] = x[9]
    return [("original", x), ("all_eight", p), ("one_shape", q),
            ("both_shapes", u), ("return", p)]


def fused_cases():
    (_, x), (_, p), _, (_, u), _ = test_cases()
    # The trial state u is deliberately rejected to exercise rollback.
    return [("original", x, True, 0), ("all_eight", p, True, 1),
            ("both_change", u, False, 3), ("reject_then_return", p, True, 1),
            ("gb_acc", np.r_[x[:6], p[6:]], True, None), ("restore", p, True, 1)]


def head(models, pt, z):
    return np.stack([group_head(net, pt)[0].evaluate(z).log_ratio for net in models])


def compare(a, b):
    return {key: float(np.max(abs(np.asarray(a[key]) - b[key]))) for key in a}


def add(cov, weights, tables):
    for weight, table in zip(weights, tables, strict=True):
        for j in range(0, len(cov), 128):
            cov[j:j+128] += weight * table[j:j+128]
    return cov


class Context:
    """All operators and caches are scoped to one immutable two-day input."""
    def __init__(self, bank):
        self.x = test_cases()[0][1]
        custody = json.loads(read(RESULTS / "v193-step065a-development-reference/bank-custody.json"))
        pinned = {a["file"]: a["sha256"] for a in custody["artifacts"]}
        self.gb = []
        for j in range(7):
            name = f"foreground-{j:02}.npy"
            self.gb.append(np.load(checked(bank / name, pinned[name]), mmap_mode="r"))
        cfg = json.loads(read(CONFIGS / "v193-step062/protocol.json"))
        gp = cfg["inputs"]["disclosed_gp"]
        self.y = field(checked(ROOT / gp["archive"], gp["sha256"]), gp["key"])
        if self.y.shape != (2, 4740):
            raise ValueError("Unexpected observation layout")
        self.models = load_models()
        with np.load(RESULTS / "v193-step0603/spectral-tables.npz") as data:
            self.spec = dict(data)
        with np.load(RESULTS / "p66-tdcii-lc57/kernel/kernel.npz") as data:
            self.kernel = dict(data)
        self.h = self.spec["hubble_si"].item()
        self.projector = runpy.run_path(
            str(SCRIPTS / "verify-tdcii-v193-step0603-reference.py"))["dense_band_periodic"]

    def weights(self, pt):
        k = self.kernel
        powers = target_band_power(k["band_edges_hz"], pt[None, 2:6], self.h,
                                   k["reference_frequency_hz"].item(),
                                   order=k["quadrature_order"].item())
        return powers[0, k["populated_band_indices"]] / k["uncut_catalogue_power"]

    def project(self, spec):
        return self.projector(spec.conj() / 10.0, 17280, 17214, np.arange(87, 482))

    def template(self, pt, name):
        r = self.x.copy()
        r[[7, 9]] = pt[[7, 9]]
        return self.project(stationary_component_psds(self.spec, r, self.h)[name])

    def direct(self, pt):
        psds = stationary_component_psds(self.spec, pt, self.h)
        return add(self.project(sum(psds.values())), self.weights(pt), self.gb)

    def analyze(self, cov, pt):
        fac = DenseGaussian.factor(cov)
        ll = fac.logpdf(self.y.T, raw_xyz_measure=True)
        z = fac.whiten(self.y.T).T
        quad = np.sum(z**2, axis=1)
        end = perf_counter()
        rho = head(self.models, pt, z)
        stats = dict(D=ll.tolist(), logdet=fac.logdet, quad=quad.tolist(),
                     rho=rho.tolist(), B=(rho + ll).tolist())
        return stats, z, end


def split_run(ctx, out):
    cache, rows, white = {}, [], {}
    for tag, pt in test_cases():
        start = perf_counter()
        hit = []
        for name, idx in (("ACC", None), ("OMS", None), ("AST", 7), ("SW", 9)):
            key = b"fixed" if idx is None else pt[idx].tobytes()
            if name not in cache or cache[name][0] != key:
                cache[name] = key, ctx.template(pt, name)
            else:
                hit.append(name)
        built = perf_counter()
        weights = np.r_[(pt[:2] / ctx.x[:2])**2,
                        10.**(pt[[6, 8]] - ctx.x[[6, 8]]), ctx.weights(pt)]
        cov = add(np.zeros((4740, 4740)), weights, [v[1] for v in cache.values()] + ctx.gb)
        result, z, end = ctx.analyze(cov, pt)
        item = dict(tag=tag, theta=pt.tolist(), hit=hit, rebuild_s=built-start,
                    eval_D_s=end-built, cache_total_D_s=end-start,
                    B_two_heads_extra_s=perf_counter()-end)
        del cov
        if tag == "return":
            ref, zr = rows[1]["cached_values"], white["all_eight_cache"]
            item["direct_D_s"] = None
            key = "match_after_rebuild"
        else:
            t = perf_counter()
            ref, zr, direct_end = ctx.analyze(ctx.direct(pt), pt)
            item["direct_D_s"] = direct_end - t
            key = "max_abs_fast_vs_direct"
        item[key] = compare(dict(result, white=z), dict(ref, white=zr))
        white[tag + "_cache"], white[tag + "_reference"] = z, zr
        stale = head(ctx.models, pt, white["original_cache"])
        item.update(cached_values=result, reference_values=ref,
                    head_at_input_with_original_whitening=stale.tolist(),
                    max_stale_z_error_nat=float(np.max(abs(stale - result["rho"]))))
        rows.append(item)
    (out / "matched.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
    np.savez_compressed(out / "whitened.npz", **white)
    return rows


def fused_run(ctx, out, rows):
    start = perf_counter()
    fixed = [ctx.template(ctx.x, name) for name in ("ACC", "OMS")]
    report = dict(setup_s=perf_counter()-start, cases=[])
    slot = None
    for tag, pt, commit, index in fused_cases():
        start = perf_counter()
        key = pt[6:10].tobytes()
        hit = slot is not None and slot[0] == key
        if hit:
            trial = slot
        else:
            psds = stationary_component_psds(ctx.spec, pt, ctx.h)
            trial = key, ctx.project(psds["AST"] + psds["SW"])
        built = perf_counter()
        weights = np.r_[(pt[:2] / ctx.x[:2])**2, ctx.weights(pt)]
        result, _, end = ctx.analyze(add(trial[1].copy(), weights, fixed + ctx.gb), pt)
        item = dict(tag=tag, theta=pt.tolist(), commit=commit, hit=hit,
                    projection_s=built-start, total_d_s=end-start,
                    extra_two_B_s=perf_counter()-end, result=result)
        if index is not None:
            item["max_abs_vs_direct"] = compare(result, rows[index]["reference_values"])
        if tag in ("reject_then_return", "restore"):
            item["max_abs_vs_hit_origin"] = compare(result, report["cases"][1]["result"])
        if commit:
            slot = trial
        report["cases"].append(item)
    (out / "fused.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="New directory for this run")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    ctx = Context(args.bank)
    fused_run(ctx, args.out, split_run(ctx, args.out))
