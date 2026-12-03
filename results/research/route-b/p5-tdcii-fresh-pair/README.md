# P5-TDCII.3 — Fresh controlled G/P observation

**Accepted for the two-day equal-arm engineering scope.** Pair `p5-tdcii-smoke-000001` uses a fresh, off-anchor ten-parameter injection and a dedicated seed namespace, 2605301. Both laws use 218,547 guarded rows selected from the official TDC II catalogue and the pinned Triangle time-domain response. An original source's foreground coefficients remain coherent across days. The P law uses independent unit phases, and the G law uses proper complex Gaussian coefficients. ACC, OMS, AST and SW are generated in four independent streams and shared within the pair. The two SGWB components use the sum of the two polarizations.

The simulation uses the controlled TDC II framework and catalogue. Its FFT values come from freshly generated signals and noise. The historical P3 archive supplies only the hashed observation grid and reference tables. Each member uses 395 retained frequency bins per day and 4,740 real model coordinates. The sample cadence is 5 s, the retained band is approximately 1.011–5.588 mHz, and the raw Hann FFT factor is 645.4875.

[Configuration](../../../../configs/research/route-b/tdcii-p5-fresh-pair.json) · [Generation and hashes](generation.json) · [Adapter checks](verification.json) · [Independent replay](replay.json)

[Intake follow-up](../p5-tdcii-fresh-pair-followup/README.md) adds complete-pair closure checks and binding to the expected role and seed namespace.

## Acceptance

| Check | Result |
| --- | --- |
| Shared components and paired closure | Six separate streams, one injection, and shared ACC/OMS/AST/SW. All four shared FFTs and the two total XYZ arrays differ from their frozen counterparts. G-minus-P cancels the shared components to 1.65e−16 relative peak. |
| FFT convention | Independent Hann construction and FFT agree with the stored shared components to 1.02e−14 relative peak. The factor agrees to 1.14e−13 absolute. Packed XYZ and left-conjugated cross spectra pass exact readback. |
| Cache applicability | The freshly computed off-anchor foreground covariance agrees with the A-matched cache weighted at the new injection to 1.68e−14 relative peak. G and P use identical candidate covariance. |
| Route B input | G and P are loaded by realization ID. Twelve DSM examples pass for two candidates, two laws and three VP times. All four normalized likelihood calls are finite. The stable raw density and direct complex A-matched density agree to 1.17e−10 absolute. The zero-residual likelihood correction is within 8.89e−10 of zero. |
| Rejection and replay | Wrong ID, law or archive hash are rejected. A doubled FFT factor is also rejected when its altered archive has a valid fingerprint. A separate simulation reproduced 18 arrays exactly and the remaining seven within 3.45e−13 relative peak. The largest replay density difference was 2.92e−11 absolute. |
| Existing entry point | P4 interface rerun reproduces the original numerical and input results with current code hashes. |

The fresh-pair entry point is [RouteBTarget.from_tdcii_paired](../../../../src/sgwb_diffusion/inference/route_b_target.py). It verifies the observation, matrix, reference fixture and cache fingerprints, then binds the requested law to the stable A-matched reference. The engineering Gaussian map is fixed analytically at the new injection. This pair's role excludes it from all later training, validation and locked-test sets. Training-only whitening and the 64/16 cohort are P5.4 tasks.

## Replay

Use the staged official catalogue, Triangle orbit and P1/P2 handoff artifacts on the local machine. The [P2.8 handoff](../../route-a/p2-tdcii-handoff/README.md) and [P3 matched cache](../../route-a/p3-tdcii-matched/README.md) document those inputs.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
export MPLCONFIGDIR=/tmp/tdcii-p5-fresh-pair-mpl
out=runs/route-b/tdcii-p5-fresh-pair-replay
environments/tdc/.venv/bin/python scripts/research/route-b/run-tdcii-p5-fresh-pair.py generate --run-dir "$out"
environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/route-b/run-tdcii-p5-fresh-pair.py verify --run-dir "$out"
```

The primary archive is local at `runs/route-b/tdcii-p5-fresh-pair/observation.npz`. It contains common time series, both observation and foreground FFT arrays, the paired reference moments, and the run identity. Generated archives stay under the ignored `runs/` tree. Each replay is verified against its own generation hash and compared numerically with the published receipt.
