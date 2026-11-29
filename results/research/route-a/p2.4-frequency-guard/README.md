# Route A P2.4 — Frequency guard and analysis-band pilot

**The guard criterion passed for the frozen four-day engineering realization.** Use the 396 retained Figure 8 bins in the 1.0–5.6 mHz target interval as a provisional common mask for the first G/P pilot. The actual retained endpoints are 1.001164 and 5.599534 mHz. For the conservative engineering comparison, use the widest tested carrier guard, ±600 μHz, giving a source interval of 0.4–6.2 mHz. [Configuration](../../../../configs/research/route-a/p2.4-frequency-guard.json) · [Verification and shell source rows](verification.json) · [Full frequency grid, mask and complex spectra](guard-coefficients.npz)

The calculation reused the P2.3 256-source complex coefficients, catalogue phases, four days of equal-arm orbits and P1.5 amplitude weights. It added nested out-of-band source shells on both sides of the target, with half-widths of 0, 50, 150, 300 and 600 μHz. For each shell side, it scanned the pinned catalogue and selected up to 16 rows with the largest weighted source-frame powers. Each shell was projected through the same Taiji response at the existing phase origin. Spectra were constructed after coherent addition of the complex coefficients. The widest pilot has 384 sources. The numerical archive preserves the unmodified Figure 8 frequencies together with the common analysis-mask boolean array.

| Adjacent expansion (μHz) | Low edge auto / cross | Core auto / cross | High edge auto / cross |
| --- | ---: | ---: | ---: |
| 0 → 50 | (2.94\times10^5)% / (3.27\times10^5)% | 0.00500% / 0.00511% | 76.70% / 72.63% |
| 50 → 150 | 0.04634% / 0.04461% | 0.00051% / 0.00053% | 0.40198% / 0.42222% |
| 150 → 300 | 0.00365% / 0.00369% | 0.00042% / 0.00049% | 0.01790% / 0.01629% |
| 300 → 600 | 0.00011% / 0.00011% | 0.00006% / 0.00006% | 0.00558% / 0.00839% |

Each percentage is a maximum over four days of the change in a region's vector of spectral entries divided by the norm at the preceding guard. Auto uses XX, YY and ZZ. Cross uses the complex XY, XZ and YZ entries. The low edge is 1.0–1.25 mHz, the core is 1.25–5.35 mHz and the high edge is 5.35–5.6 mHz. The zero-guard low edge has very little reference power, which explains the very large relative change once the nearest shell is included. Both final expansions passed the 1% gate for every region and both entry groups. A separate comparison of the 50 and 600 μHz outputs against the 600 μHz norm gave a worst-case change of 0.427%.

The pilot mask applies to both G and P analyses. Keep the original 3,419-bin Figure 8 mask for baseline reproduction. Generate or project admitted sources before applying the pilot mask, so sidebands and leakage from other carrier frequencies can enter the kept bins. The test covers one catalogue realization and power-ranked subsets of the shells. Depending on the shell, the 16 selected low-side sources account for about 10–48% of its catalogue power. The test therefore supports a provisional engineering mask and guard size. Population-level convergence requires checking wider guards or more complete shell populations across independent phase draws. The 0.4–6.2 mHz pilot interval lies within the validated 0.1–12 mHz source calibration support. Treatment of the remaining frequencies for a full Figure 8 comparison is still open.

The engineering run completed on macOS ARM64 CPU in 30.50 s with a peak process RSS of 276.81 MiB. It read the P2.3 coefficients after hash verification, verified the shared configuration and 24 orbit files and passed exact readback for the generated compact spectra and mask.

Reproduce from the repository root with the pinned catalogue and orbit archive available and a fresh output directory.

```sh
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/sgwb-p13-mpl OPENBLAS_NUM_THREADS=1 \
  OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/route-a/run-p2-4-frequency-guard.py \
  --output runs/route-a/p2.4-guard-replay
```
