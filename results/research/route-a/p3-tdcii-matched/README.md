# P3-TDCII.3 — parameter-dependent A-matched

The controlled two-day equal-arm E3 and E4 likelihoods use the same G and P observations and ten-parameter prior as E1 and E2. The Galactic covariance is rebuilt from the frozen TDC II cohort and evaluated at each candidate parameter vector. The four Galactic coordinates stay in the P3.1 calibration box. The [experiment matrix](../p3-tdcii-experiment-matrix/README.md) remains the frozen registration. This report records the verified implementation status for E3 and E4.

[Cache](band-csd.npz) · [Build provenance](cache-build.json) · [Numerical and timing verification](verification.json) · [Independent replay](replay.json) · [Likelihood interface](../../../../src/sgwb_diffusion/likelihoods/tdcii_matched.py)

## Model and cache

The builder runs the pinned finite-arm Triangle response on the official catalogue rows selected by the [P2 controlled screen](../p2-tdcii-calibration/README.md) and [guarded convergence test](../p2-tdcii-convergence/README.md). It uses 218,547 sources, including 13,640 entries that also appear in the official one-year bright list. The controlled selection is defined by its own two-day A/E screening statistic. Seven of the twelve calibration bands contribute to the retained Fourier bins.

Each unweighted cache block is the sum of the two conjugated branch outer products for independent uniform source phases. Blocks are grouped by source carrier frequency, day and retained FFT bin, with a full left-conjugated XYZ 3 × 3 matrix. At each trial parameter vector, the evaluator integrates the candidate Galactic spectrum across each carrier band and divides by that band's frozen **uncut** catalogue power. The resulting squared amplitude weights multiply the cached blocks. The cache retains leakage between carrier bands and observed FFT bins within the P2 window approximation.

The likelihood combines the weighted Galactic raw FFT covariance with ACC, OMS, astrophysical SGWB and sound-wave SGWB. The public covariance method returns PSD-normalized blocks. Multiply by the registered Hann FFT factor (approximately 645.4875) exactly once to recover the raw FFT block covariance. The normalized proper-complex log density is summed over days and frequencies. The shared ACC, OMS and isotropic SGWB terms still use the registered local PSD tables. Cross-day and cross-bin covariances and pseudo-covariance are outside this block likelihood and belong to the correlated comparison.

## Acceptance results

| Check | Measurement |
| --- | --- |
| Source cache shape | 7 carrier bands × 2 days × 395 bins × 3 × 3 |
| Three fixed Galactic anchors, each day and both P2 references | Maximum relative peak error 9.95 × 10⁻¹⁵ |
| Unweighted cache blocks | Hermitian and positive semidefinite within the stated roundoff tolerance |
| E3/E4 versus P2.8 truth-only likelihoods | Maximum absolute difference 7.28 × 10⁻¹⁰ |
| Independent SciPy quadrature and NumPy proper-complex density | 104 comparisons across both registered pairs, including 16 Galactic corners and 32 off-anchor ten-parameter choices for the primary pair |
| Candidate covariance | Maximum relative block error 9.75 × 10⁻¹⁵, minimum scaled eigenvalue 2.47 × 10⁻⁷ |
| Log likelihood | Maximum regular absolute difference 1.90 × 10⁻⁸. At zero OMS, 2.12 × 10⁻⁷, within the stated combined tolerance |
| Input checks | Both pairs match E1/E2 FFT arrays and prior bounds exactly. Outside-prior coordinates and an incompatible FFT factor are rejected |
| Parameter and day dependence | All four Galactic parameters individually change the model as predicted. Peak day-to-day foreground block difference at the primary truth is 0.615% |
| Fresh-process replay | Cache metadata matched exactly. The maximum relative block difference was 4.26 × 10⁻¹⁴ and the maximum absolute log-likelihood difference across 104 cases was 7.57 × 10⁻¹⁰. |
| Local performance | 35.1 s wall time to rebuild, including 21.8 s aggregation, approximately 3.29 GiB peak RSS. Warm JAX medians across four cases are 3,678–3,684 scalar calls/s |

The zero-OMS face uses the same combined absolute 10⁻⁷ and relative 10⁻¹¹ test tolerances as the P3.2 boundary check. All other likelihood checks use an absolute tolerance of 10⁻⁷. These are engineering checks under the two-day frozen setup. The posterior fits and the finite-window correlated analysis have separate acceptance stages.

## Rebuild and verify

Run from the repository root with the [P2.8 fixture](../p2-tdcii-handoff/README.md), the P2.5 convergence archive and the P1/P2 registered local catalogue and orbit inputs. Use a fresh output directory for each build.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 JAX_PLATFORMS=cpu
environments/tdc/.venv/bin/python scripts/research/route-a/build-tdcii-p3-band-cache.py \
  --bright-map runs/route-a/tdcii-p2-handoff/bright-full-rows.npy \
  --fixture runs/route-a/tdcii-p2-handoff/p3-engineering-inputs.npz \
  --convergence runs/route-a/tdcii-p2-convergence/spectral-levels.npz \
  --archive runs/route-a/tdcii-p3/matched-new/band-csd.npz \
  --output runs/route-a/tdcii-p3/matched-new/cache-build.json

environments/taiji-sgwb-time-domain/.venv/bin/python scripts/research/route-a/check-tdcii-p3-matched.py \
  --fixture runs/route-a/tdcii-p2-handoff/p3-engineering-inputs.npz \
  --cache runs/route-a/tdcii-p3/matched-new/band-csd.npz \
  --build-report runs/route-a/tdcii-p3/matched-new/cache-build.json \
  --output runs/route-a/tdcii-p3/matched-new/verification.json
```

For fitting, call `load_tdcii_matched(matrix, fixture, cache, "E3")` or use `"E4"`. It returns the registered data and bounds plus the scalar `loglike` and PSD-normalized `covariance` callables. The optional selection `secondary_interior_pair` binds the second registered realization. Use the recorded cache SHA-256 when freezing sampler inputs.
