# LC5.8 · Projected confirmation preparation

The lambda 0.50 likelihood and both existing physical EMA artifacts are frozen at the two-day equal-arm, 60-real-coordinate TDC II representation. The first registered physical weight, seed 261267571, is the prospective operational target for LC5.9. Seed 261267572 remains a mandatory independent model replication on the same observations. The two synthetic weights are for the LC2 known-mixture experiment. No confirmation observation was read or generated. The original P6.6.6 chains remain paused.

[Target and protocol freeze](protocol.md) · [Pinned inputs and stream assignments](../../../../configs/research/route-b/tdcii-p66-lc58-prep.json) · [Upstream LC5.7 eligibility](../p66-tdcii-lc57-shrink/screen-decision.json)

## Interface validation

The published evaluator reuses the normalized analytic endpoint and exact finite-window G covariance. Candidate whitening, its Jacobian, analytic parameter derivatives and fixed-observation likelihood differences share the same physical observation measure. At an archived G/P development pair it evaluated 1,856 distinct ten-parameter points across all ten local and full-prior one-dimensional cuts and the original four two-dimensional planes. There are 24 surfaces/cuts per observation. Both learned seeds and exact G use the identical fixed observation and anchor. The calculation is a set of conditional likelihood slices. The ACC–AST analytic score reproduces the previous LC5.7 archive to 6.02e−9 nat/u. The new bulk interface computes the three direction scores, plus the h and half-h likelihood differences.

The [formal probe registry](confirmation-probes.json) fixes the future observation IDs by center, law and replicate number, the same four anchor-specific full grids, and 67–68 LC1 numerical probes per center. Probe strata include grid boundaries, joint corners, three degeneracy stencils, interior tail representatives and the sound-wave peak-frequency bridge. The grid coordinates and probe IDs are available before any observations exist. The LC2 known-mixture scope and its signed parameter offsets are also specified. The [development grid arrays](grid-dev.npz) and [grid receipt](grid-dev.json) contain the raw likelihoods, anchor-relative differences, finite stencils and zero-correction reference.

## Independent development pilot and frozen sample counts

The development-only draw used 128 G and 128 P observations at each of four LC3 anchors plus 32 G and 32 P at historical center 61, for 1,088 observations. The diagnostic center is outside the 48 formal tests. G and P use independent foreground and stationary-component streams. Each model seed sees the same observations within each law. Noise, foreground and observation fingerprints were checked against the earlier public LC5.6/5.7/shrinkage cohorts. The independent projected covariance reproduced the online operator to 8.29e−13 in normalized coordinates. [Pilot archive](pilot.npz) · [Generation receipt](pilot.json)

The 48-test family contains the absolute mean scores of two seeds, three directions, two laws and four centers. Use two-sided Bonferroni Student-t intervals with actual numerical buffers. One-sided upper planning SDs use the chi-square variance planning approximation. Per center/law use the largest upper SD across the six required combinations. With h=1/128 and h/2, the observed largest formal step sensitivity was 0.002472 nat/u. The stricter ODE comparison was about 2.04e−8 nat/u. The budget uses step and ODE planning buffers 0.003 and 0.001 nat/u, respectively. Confirmation measures its own buffers. A count satisfies both buffered half-width at most 0.25 nat/u and planned power at least 0.80 to detect a 0.5 nat/u shift. Here precision determines the design. Power uses the noncentral t defined as a shifted normal divided by the square root of an independent chi-square per degree of freedom. Direct integration of those conditional normal tails avoids nonfinite distribution-library output at high degrees of freedom.

| Center | G | P |
| --- | ---: | ---: |
| Injection | 2,528 | 3,360 |
| Galactic interior | 2,464 | 3,616 |
| ACC–AST interior | 992 | 896 |
| Sound-wave interior | 2,464 | 2,880 |
| Total | **8,448** | **10,752** |

The new fixed design has 19,200 physical observations. Its namespace differs from the sealed historical per-center 1,024 budget. The pilot estimated a minimum per-test planning power exceeding 0.9996 under the original shift-detection convention. This is planned detection power. Actual equivalence requires each simultaneous interval, including its numerical uncertainty, to lie fully within ±0.5 nat/u. Large pilot fluctuations remain visible in the records. For example, the injection P ACC–AST sample mean was approximately −0.765 nat/u for both seeds, while the same-observation learned-minus-G means were +0.0047 and +0.0030 nat/u. The absolute-score test remains primary. [All pilot scores](pilot-scores.npz) · [Numerical pilot receipt](pilot-scores.json) · [Frozen counts, thresholds and stream plan](confirmation-plan.json)

## Execution readiness

The preparation records below describe the original freeze. The subsequent [dedicated confirmation executor and development acceptance](../p66-tdcii-lc58-executor/README.md) track the implementation and launch decision.

**The LC5.8 preparation deliverables are complete. The full confirmation suite is not yet launch-ready.** The weight identity, score and grid primitives, observation and node registrations, and statistical plan are frozen. The preparation runner deliberately exposes development-only stages. Before the independent queue is opened, bind the frozen plan and probe registrations to a dedicated confirmation driver with bounded chunks, per-chunk replica and artifact checksums, double-run/resume verification on development streams, and fail-closed handling for missing or invalid required evaluations. It must enforce the LC1 → LC2 → LC3 → LC4 sequence and record the actual seal state. The confirmation stage remains a separate execution request.

A development rehearsal measured a 512-row block for each law. Foreground quadrature generation took 9.04 s and 9.49 s on the local two-thread arm64 CPU. Combined rehearsal RSS was 3.37 GiB. Forty chunks at the conservative rate project about 26 minutes for the physical score cohort, within the registered 90-minute stage budget. This estimate is not a measured end-to-end wall time for the formal suite. LC1/LC2/LC4 preflights and I/O must be accounted for separately. No A800 timing was performed. [Chunk benchmark](chunk-benchmark.json) · [Independent archive replay](replay.json)

## Replay

Run from the repository root using the existing JAX and Triangle environments with two CPU threads. Both require `src` on the import path, and Triangle also uses `scripts/research/route-a` and `external/triangle-simulator`.

```bash
runner=scripts/research/route-b/run-tdcii-p66-lc58-prep.py
"$jax_python" "$runner" grid-dev --out "$out"
"$triangle_python" "$runner" pilot --out "$out"
"$jax_python" "$runner" scores --out "$out"
"$triangle_python" "$runner" benchmark --out "$out"
"$jax_python" "$runner" probes --out "$out"
"$jax_python" "$runner" plan --out "$out"
"$jax_python" "$runner" verify --out "$out"
```

Each stage retains its original receipt and runner digest. The final archive verifier rechecks the statistical plan without opening a confirmatory stream.
