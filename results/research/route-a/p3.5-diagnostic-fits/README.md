# Route A P3.5 — Ten-parameter diagnostic fits

The [E3 follow-up](../p3.5-e3-stratified/README.md) resolved the remaining registered seed checks. The files here preserve the first pass and full-prior refinement as historical evidence.

**All five fits and both rounds of registered seed checks finished.** E2, E4 and E5 pass the final seed gate. E3's sound-wave peak upper interval endpoint remains seed-sensitive. At this stage the E3/E4 sound-wave interval comparison was unresolved. E1 serves as the Gaussian control and has one registered seed.

The five registered fits use the frozen four-day, 396-bin equal-arm time-domain `fit_081` pilot. All fits use the original ten-parameter coordinates, uniform code-coordinate priors, observation grid and FFT conventions. The reference implementations and inputs are verified by SHA-256 before sampling. The matched likelihood reads the grouped P3.3 archive.

[Configuration](../../../../configs/research/route-a/p3.5-diagnostic-fits.json) · [Verification](verification.json) · [First-pass report](first-pass-verification.json) · [Weighted posterior quantiles](posterior-quantiles.csv) · [Sampler log excerpt](sampling-events.txt)

| Fit | Observation | Likelihood | Diagnostic comparison |
| --- | --- | --- | --- |
| E1 | G | A-original | Reference Gaussian control |
| E2 | P | A-original | Full foreground substitution relative to E1 |
| E3 | G_matched | A-original | Original likelihood on the matched control |
| E4 | G_matched | A-matched | Covariance change on the same observation as E3 |
| E5 | P | A-matched | Covariance change on the same observation as E2 |

The common first pass uses 200 live points, 24 native Dynesty random-walk steps, a multi-ellipsoid bound and a stopping target of Δlog Z below 0.5, on the local ARM64 CPU. The primary seed is 260084 for all five fits. E2 through E5 repeat with seed 260085 to check sampling variability for both same-observation comparisons. The repeats hold the data fixed.

The independent-seed check uses each parameter's mean 68% interval width across the two runs to scale the differences in medians and interval endpoints. The preset diagnostic limits are 0.35 widths for the median and 0.50 widths for either endpoint, with weighted effective sample size at least 100 per run. Quantiles use the nested samples and normalized weights with linear interpolation at the cumulative weight midpoints. ESS is the inverse sum of squared normalized weights. The report stores the evidence and its uncertainty, likelihood calls, the pre-live stopping statistic, finalized sample counts and both sampler and fit wall time.

The first-pass archive retains all nine runs. E2 and E3 exceeded the seed gate in the first pass. Their refinement uses 600 live points, the live-set bound, mixed differential and volumetric proposals, 12 target accepted steps and Δlog Z below 0.25. Both registered seeds were rerun at these settings on the original observations and likelihoods. E4 and E5 passed the first-pass seed gate. Final summaries use the refined E2/E3 samples and the first-pass E1/E4/E5 samples.

Each run directory has a portable `samples.npz` with ordered joint weighted samples, likelihoods, evidence trajectory and per-sample call counts. The native Bilby result, Dynesty result and checkpoint remain in the ignored run directory. The report records the native files' hashes. The evidence values refer to individual fits and observations. Comparisons of posterior displacement and stability use the same observation where indicated. Independent observation calibration and estimates of scientific coverage follow in P3.6. Wall time for the common-settings pass and the concurrently executed refinements should be interpreted separately.

## Measured results

Results below use seed 260084. The verification report also holds the independent seed's wall time, call count, evidence error and effective sample size.

| Fit | Run used | Likelihood calls | Fit wall time | Weighted ESS |
| --- | --- | ---: | ---: | ---: |
| E1 | First pass | 104,225 | 14.0 s | 1,084 |
| E2 | Refinement | 1,672,410 | 482.2 s | 5,823 |
| E3 | Refinement | 1,763,587 | 502.9 s | 7,007 |
| E4 | First pass | 82,046 | 34.6 s | 1,033 |
| E5 | First pass | 84,854 | 36.1 s | 1,092 |

The common first pass took 207.4 s total. Refinement jobs ran concurrently. Their individual wall times are not additive.

| Fit | Maximum median shift / width | Maximum endpoint shift / width | Seed gate |
| --- | ---: | ---: | --- |
| E2 | 0.056 | 0.361 | Pass after refinement |
| E3 | 0.206 | 1.681 | Fail on `log_fp` and `log_Omega_0` endpoints |
| E4 | 0.139 | 0.183 | Pass |
| E5 | 0.338 | 0.358 | Pass |

E3's two `log_fp` medians agree at −2.658 and −2.665. The q84 estimates are −1.515 and −2.602. The weight above the injected `log_fp = -2.25` is 24.1% and 12.6%, respectively, so the two runs place the 84th percentile on opposite sides of the injection. The same-target log-evidence difference is 1.01. Both runs reached Δlog Z below 0.25 and had weighted ESS above 5,700. The evidence records this residual sampling uncertainty rather than averaging away the upper-tail discrepancy.

## Reproduce

Run from the repository root using the verified environment and a fresh ignored directory. No raw Sangria catalogue is needed for these fits.

```sh
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/route-a/run-p3-5-diagnostic-fits.py \
  --output runs/route-a/p3.5-diagnostic-fits-replay
```

Replay a refined fit by supplying one of E2/E3 and its registered seed.

```sh
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/route-a/run-p3-5-refinement.py \
  --fit E2 --seed 260084 --output runs/route-a/p3.5-refinement-replay
```

Recheck the tracked archive hashes, weighted statistics and final seed gate with the archive verifier.

```sh
environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/route-a/verify-p3-5-archives.py \
  --evidence results/research/route-a/p3.5-diagnostic-fits
```
