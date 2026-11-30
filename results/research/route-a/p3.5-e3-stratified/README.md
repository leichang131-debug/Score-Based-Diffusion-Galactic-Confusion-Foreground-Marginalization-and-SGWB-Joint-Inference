# Route A P3.5 — E3 seed stability follow-up

**P3.5 passed its registered diagnostic gate after the E3 follow-up.** All five diagnostic fits are complete, and E2–E5 pass their registered repeat checks.

The previous P3.5 report shows two failed E3 parameter-level endpoint checks. The largest displacement was in `log_fp` at 1.681 mean 68% interval widths. The sound-wave amplitude `log_Omega_0` also failed at 0.999 widths. The frozen endpoint limit is 0.50. E2, E4 and E5 passed their registered repeat checks. E1 was registered as a single-run Gaussian control.

[Previous report](../p3.5-diagnostic-fits/verification.json) · [Partition configuration](../../../../configs/research/route-a/p3.5-e3-stratified.json) · [Final report](verification.json) · [Ten-parameter quantiles](posterior-quantiles.csv) · [Sampler event log](sampling-events.txt)

## Partition and recombination

Use the same E3 matched Gaussian observation, A-original likelihood and ten-dimensional prior. The cut at `log_fp = -2.5` divides the concentrated low-frequency posterior feature from the broad upper tail, using the earlier pilot's weighted samples to locate the low-density transition. The original uniform prior spans −3 to −0.5. Its two region masses are 0.2 and 0.8. The other nine prior factors stay identical in each run. The four conditional fits use reproducibly distinct RNG streams derived from the two registered parent seeds and the region index.

Let `m_r` be the original prior mass of region `r`, and `Z_r` its evidence under the normalized conditional prior. The original evidence is the sum of `m_r Z_r` over the regions. The posterior region weight is `m_r Z_r / sum_s(m_s Z_s)`. Multiply each normalized conditional sample weight by its region weight before calculating the global quantiles and ESS. The merge verifies the equal-evidence control, the region membership, the original observation hash, the sample archive hashes and the actual stopping statistic. The procedure retains the original posterior target and estimates each tail contribution separately.

The unchanged acceptance criteria use median shift at most 0.35 and endpoint shift at most 0.50 of the mean central 68% width, with ESS at least 100. The follow-up is a sampling diagnostic on the same four-day, 396-bin observation. Independent observation calibration remains in P3.6.

## Verified results

Each conditional fit used 720 live points and 48 native Dynesty random-walk steps. All four reached the pre-live Δlog Z target of 0.15. They took 154–172 s each on the local ARM64 CPU with four concurrent one-worker fits. The summary files record actual sampler calls and native Bilby/Dynesty hashes. The weighted recombined archives use the original ten-parameter order. The native checkpoints, sampler files and complete logs are in the ignored run directory.

| E3 diagnostic | Parent seed 260084 | Parent seed 260085 |
| --- | ---: | ---: |
| Posterior weight for log_fp > −2.5 | 5.57% | 6.40% |
| log_fp q16 / q50 / q84 | −2.7036 / −2.6664 / −2.6308 | −2.7116 / −2.6720 / −2.6327 |
| log_Omega_0 q16 / q50 / q84 | −10.9726 / −10.8400 / −10.7854 | −11.0388 / −10.8598 / −10.7899 |
| Weighted ESS | 6,622 | 6,783 |
| Total likelihood calls, both partitions | 1,673,016 | 1,642,629 |

The E3 maximum median and endpoint shifts over the mean 68% width are 0.137 and 0.304. The peak-frequency endpoint shift is 0.106 and the amplitude endpoint shift is 0.304. All ten parameters meet the unchanged bounds. The two estimates of the full log evidence differ by 0.191. The earlier full-prior runs remain archived, with their discrepant posterior-tail weights documented.

Use this directory's quantile file for the current E1–E5 diagnostic summaries. For joint E3 samples, use one of the evidence-weighted full-prior archives in this directory. The per-region archives are conditional fits.

## Replay

Run the first command once for each pair of `--seed` in `260084 260085` and `--region` in `below above`. Pass the same new output directory to all four runs. The second command recombines their archived conditional samples and writes the final verdict.

```sh
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/route-a/run-p3-5-e3-stratified.py \
  --output runs/route-a/p3.5-e3-stratified-replay --seed 260084 --region below

environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/route-a/merge-p3-5-e3-stratified.py \
  --runs runs/route-a/p3.5-e3-stratified-replay
```
