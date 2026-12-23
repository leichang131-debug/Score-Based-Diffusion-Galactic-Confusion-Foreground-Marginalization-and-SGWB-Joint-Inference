"""Archived-variance LC3 sample-size forecast for v1.9.1 item 04."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from scipy.stats import chi2, norm, t


OLD_EVIDENCE = Path("results/research/route-b/p66-tdcii-lc58-lc3/lc3/lc3-scores.npz")
OPTIONS = Path("configs/research/route-b/tdcii-v191-step04.json")
ANCHORS = ("truth", "galactic_interior", "acc_ast_interior", "sw_interior")
LAWS = ("G", "P")
DIRECTIONS = ("galactic", "acc_ast", "sound_wave")
SAMPLE_SIZES = (4096, 4608, 5120, 6144)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def plan(cfg, source=OLD_EVIDENCE):
    """Use only historical scores to assess precision and power of the new cohort.

    Under a normal model for raw case scores, the sample mean is normally
    distributed and the sample variance follows the chi-square law. Sum the
    risks of failing either sufficient condition for all 48 endpoints. The
    union bound requires no independence of estimates within a case.
    """
    rule = cfg["lc3"]
    n = int(rule["pairs"])
    family = 4 * 2 * 2 * 3
    buffer, multiplier = .006, 1.15
    alpha, equiv, halfwidth, minimum = (float(rule[x]) for x in
                                       ("alpha", "equivalence", "halfwidth", "power_min"))
    require((n, alpha, equiv, halfwidth, minimum) == (6144, .05, .5, .25, .8)
            and rule["chunk_size"] == 128, "Different LC3 confirmation design")
    raw = np.empty((4, 2, 2, 3), dtype=float)
    counts = np.empty((4, 2), dtype=int)
    with np.load(source, allow_pickle=False) as rows:
        for c in range(len(ANCHORS)):
            for l, law in enumerate(LAWS):
                data = rows[f"center-{c}/{law}/finite"]
                require(data.ndim == 4 and data.shape[0] == 2 and data.shape[2:] == (3, 3)
                        and data.shape[1] > 1 and np.isfinite(data).all(),
                        "Historical LC3 array does not have the registered score coordinates")
                counts[c, l] = data.shape[1]
                raw[c, l] = data[1, :, 1:].std(axis=0, ddof=1)

    sd = multiplier * raw
    require(np.asarray(raw).size == family and np.all(sd > 0.), "Incomplete planning score family")
    radius = equiv - halfwidth
    hypotheses = (0., .125)
    table = []
    for trial_n in SAMPLE_SIZES:
        df = trial_n - 1
        critical = float(t.isf(alpha / (2 * family), df))
        width = critical * sd / np.sqrt(trial_n) + buffer
        max_variance_ratio = ((halfwidth - buffer) * np.sqrt(trial_n) / (critical * sd)) ** 2
        miss_width = chi2.sf(df * max_variance_ratio, df)
        lower = []
        for bias in hypotheses:
            scale = np.sqrt(trial_n) / sd
            miss_mean = norm.sf((radius - bias) * scale) + norm.cdf((-radius - bias) * scale)
            lower.append(max(0., min(1., float(1 - np.sum(miss_width + miss_mean)))))
        table.append(dict(n_per_center_law=trial_n, t_critical=critical,
                          maximum_projected_buffered_halfwidth=float(width.max()),
                          joint_equivalence_precision_power_lower=lower,
                          total_paired_observations=4 * trial_n,
                          total_individual_observations=8 * trial_n))
    selected = next(row for row in table if row["n_per_center_law"] == n)
    return dict(
        evidence=str(source), evidence_sha256=sha(source), old_seed_order=[261267571, 261267572],
        anchor_order=list(ANCHORS), law_order=list(LAWS), direction_order=list(DIRECTIONS),
        historical_n=counts.tolist(), historical_absolute_score_sd=raw.tolist(),
        forecast_sd_envelope=sd.tolist(), family_size=family, numeric_buffer_nat_per_u=buffer,
        planning_sd_multiplier=multiplier, hypothetical_max_abs_means_nat_per_u=list(hypotheses),
        model="Normal center/law score approximation, chi-square sample variance; use Bonferroni and union bound over 48 endpoints",
        sufficient_event="absolute sample mean <= 0.25 and buffered halfwidth <= 0.25 nat/u",
        target_joint_power_min=minimum, selected=selected, candidates=table,
        independently_frozen_stream_used=False,
        status="passed" if min(selected["joint_equivalence_precision_power_lower"]) >= minimum else "insufficient",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=OPTIONS)
    parser.add_argument("--source", type=Path, default=OLD_EVIDENCE)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    payload = plan(json.loads(args.config.read_text()), args.source)
    with args.out.open("x") as stream:
        json.dump(payload, stream, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
