# P3-TDCII.6 — six diagnostic posteriors and independent injections

The [fit configuration](../../../../configs/research/route-a/tdcii-p3-diagnostic-fits.json) preserves the P3.1 experiment and ten-parameter prior definitions. All runs use the frozen two-day equal-arm TDC II fixture. The [verification report](verification.json) validates the chain products, same-input sampler repeats and independent realization contrasts. [Acceptance manifest](acceptance.json) pins the report and code hashes. [Sampling events](sampling-events.txt) record the Bilby checkpoints, time and completion markers.

| Experiment | Observation | Likelihood | Input coordinates |
| --- | --- | --- | --- |
| E1 | G | A-original | Two days × 395 bins × XYZ |
| E2 | P | A-original | Two days × 395 bins × XYZ |
| E3 | G | A-matched | Two days × 395 bins × XYZ |
| E4 | P | A-matched | Two days × 395 bins × XYZ |
| E5 | G | A-correlated | Two days × five registered bins × XYZ |
| E6 | P | A-correlated | Two days × five registered bins × XYZ |

The primary and sampler repeat use the same midpoint observation with realization ID 1000. The independent midpoint uses ID 1127. The independent Figure 8 case uses a different injection point and ID 1127, with separate initial noise and phase streams keyed by point index and ID. Its Galactic parameters lie on the registered prior boundaries. The direct parent-ensemble check verifies identical FFTs under each observation binding, shared non-Galactic components within G/P pairs, and distinct shared draws across the three physical realizations.

The diagnostic fits use 160 live points, 18 native Dynesty random-walk steps and a stopping threshold of Δlog Z = 0.5. The [refinement settings](../../../../configs/research/route-a/tdcii-p3-diagnostic-refinement.json) define a separate targeted budget. The seed check requires weighted ESS of at least 100, a median shift of at most 0.35 of the mean 68% interval width, and a maximum endpoint shift of at most 0.5 of that width, per parameter.

A scalar likelihood value and a posterior summarize their own coordinate set. Full-band comparisons are E1/E3 and E2/E4 on the same data. The G/P comparison for each likelihood also uses its own common grid. The [same-probe comparison](same-coordinate.json) reevaluates A-original and A-matched on precisely the E5/E6 coefficients, reweighting the A-correlated posterior. The calculation uses the importance bridge when its overlap gate passes and falls back to direct nested sampling on the same probes otherwise.

Each individual summary includes equal-tailed 68% and 95% intervals, truth inclusion, median offsets and widths relative to the prior. This diagnostic uses two additional physical realizations. A calibration or coverage claim requires a larger injection ensemble. The boundary regression checks a separate regime, and equal-tailed interval inclusion has a different interpretation at a prior endpoint. The P3.5 limit on resolving fourth-order effects remains relevant to interpreting the G/P differences.

## Acceptance results

All 24 registered runs terminated at the configured evidence threshold and yielded finite weighted samples. The lowest weighted ESS was above 100. All six final primary/repeat comparisons meet the registered limits.

| Experiment | Largest median shift / mean 68% width | Largest endpoint shift / mean 68% width |
| --- | ---: | ---: |
| E1 | 0.048 | 0.035 |
| E2 | 0.117 | 0.265 |
| E3 | 0.136 | 0.478 |
| E4 | 0.195 | 0.215 |
| E5 | 0.119 | 0.180 |
| E6 | 0.122 | 0.145 |

The initial E1 repeats disagreed on the sound-wave peak frequency. Splitting the original log peak-frequency prior at −2.5 recovered both regions in each seed. The nested region-weight estimates still caused a marginal failure of the seed gate. Independent Student-t mixture importance integrations, using 786,432 low-region and 262,144 high-region exact likelihood evaluations per seed, passed the overlap checks. The low-region posterior masses were 0.6114 and 0.6143. The smallest conditional importance ESS was above 2,170 and the largest individual normalized weight was below 0.012. E3 passed after the higher-budget native nested refits. Initial chains, refits and final comparison results are archived together.

Fourteen same-probe comparisons passed the importance bridge overlap requirement. The independent midpoint G case required two direct probe fits, one for A-original and one for A-matched. Their weighted ESS values were about 649 and 647. The [comparison report](same-coordinate.json) identifies each estimator and stores its coordinate fingerprint.

## Replay

From the repository root, use fresh local output paths. Run the first command for each combination of the four registered run labels and six experiment IDs, saving stdout/stderr to `logs/<run>-<experiment>.log` in the same output root. Direct each fit to its `<run>/<experiment>` directory.

```sh
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=environments/taiji-sgwb-time-domain/.venv/bin/python
fixture=runs/route-a/tdcii-p2-handoff/p3-engineering-inputs.npz
root=runs/route-a/tdcii-p3/diagnostic-fits-new
mkdir -p "$root/logs"
"$py" scripts/research/route-a/run-tdcii-p3-diagnostic-fit.py \
  --fixture "$fixture" --run primary --experiment E1 --output "$root/primary/E1" \
  > "$root/logs/primary-E1.log" 2>&1

"$py" scripts/research/route-a/check-tdcii-p3-diagnostic-fits.py \
  --fixture "$fixture" --ensemble runs/route-a/tdcii-p2-ensemble/observations.npz \
  --input "$root" --refinement runs/route-a/tdcii-p3/diagnostic-refinement \
  --e1-importance runs/route-a/tdcii-p3/e1-importance-final \
  --output runs/route-a/tdcii-p3/diagnostic-fits-verification-new

"$py" scripts/research/route-a/check-tdcii-p3-same-coordinate.py \
  --fixture "$fixture" --input "$root" --output "$root/same-coordinate.json"
```

For targeted refits, run `refine-tdcii-p3-diagnostic-fit.py` with the same fixture and `--run primary` or `--run repeat`, the experiment ID and the zero-based `--region`. Set the output directory name to `<run>-<experiment>-<region>` under the refinement root. The verifier checks partition coverage, observation identity, total prior mass and the final evidence-weighted posterior. For the independent check of E1 region weights, run `reweight-tdcii-p3-e1-partitions.py` with the same fixture, `--training` pointing at the refits and the primary or repeat role. The two proposals are fitted to their separate nested outputs and evaluated on fresh importance draws. The target remains the exact A-original likelihood and original prior. Conditional region integrals are combined using the original prior masses. The repository retains the full nested archives and a deterministic 8,192-row posterior export for each importance run. Its exact quantiles and weight diagnostics use the full local weighted archive.

Portable weighted chains are grouped by run and experiment. Native Bilby and Dynesty output and full logs remain in the local run directory. The original fit summaries record their content hashes. The sampler products represent the frozen engineering problem.
