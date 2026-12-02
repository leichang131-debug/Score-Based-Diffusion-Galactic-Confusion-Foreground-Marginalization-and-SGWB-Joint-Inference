# P4-TDCII.1 — Frozen validation matrix and known Gaussian answers

Passed on the two-day equal-arm time-domain TDC II pilot. The matrix binds the P3.8 reference and the P4 inference/DSM preflight to the same controlled G/P observations. Realization IDs 1000 and 1127 use the registered midpoint injection with independent random draws across IDs. G and P within each ID share the nonforeground draw. These four observations are exposed engineering cases. P5 retains separate training, validation and locked-test seed namespaces.

## Frozen inputs and parameter comparisons

- The archive uses raw fractional-frequency XYZ on a 5 s grid, 17,280 samples per day before crop and 17,214 per FFT after the symmetric crop. The verifier rebuilds the P1 mask, timestamps and retained bins. It checks 395 frequencies per day, the symmetric-Hann normalization `q = 645.4875`, and exact packing and unpacking against the P3.8 archive. There are 4,740 real coordinates, packed as `[Re X, Re Y, Re Z, -Im X, -Im Y, -Im Z]` on the leading axis.
- The registry keeps all eight P3.8 regression points and adds 20 inset face points, four additional Galactic corners, two sound-wave constant-power points, two peak-frequency tail points and four joint low-noise points. Each sound-wave constant-power point changes `log_fp` and compensates `log_Omega_0` to match the anchor spectrum at 3 mHz. This is a stress direction, with its scientific role determined by later posterior tests.
- For each observation, the registry fixes all 780 unordered pairs of the 40 in-domain candidates, oriented as left minus right. The known-answer file provides raw-coordinate `full_log_g` values for each candidate. Downstream error budgets derive each reference difference by subtracting only values for the same observation. It also registers 20 points just outside the local prior, one per face of the ten-dimensional box.

## Known answers and acceptance

| Control | Comparison | Result |
| --- | --- | --- |
| Full-grid A-matched Gaussian null | Compare the frozen block draw against an independent scaled-Cholesky density | Reproduced the reference density with `log_r = 0` |
| Full-grid physical observations | 160 density comparisons, including 16 joint low-ACC/OMS stress points | Maximum absolute error `5.52e-7`. All 80 out-of-prior calls were rejected |
| Twelve-dimensional Gaussian with a nonzero mean and cross-block correlations | Independent Gaussian log densities, scores and divergences at two points and seven VP times | 14 known-answer records |
| Sixty-dimensional finite-window probe | Compare A-correlated and the projection of A-matched on the same five retained bins per day, both in native real-then-positive-imaginary order | Maximum projected-density disagreement `1.46e-11`. Maximum A-correlated density disagreement `3.60e-11` |
| Proper-complex FFT sign and normalization | Evaluate a complex Gaussian with imaginary cross-channel covariance against its packed real form | Agreement within `1e-12`. Removing the half factor changes the log density by `1.50`. Flipping the imaginary sign changes it by `2.06` |

The probe ratio is a reference on the registered 60 real coordinates. The verifier rejects cross-dimensional ratios, reordered coordinates, changed observed values, and an incorrect cache fingerprint. The physical probe sign-flip gap is reported descriptively because its imaginary covariance sensitivity varies. A synthetic complex Gaussian with a specified imaginary cross term provides the sign acceptance gate.

The two-day scope supports P4.2 analytic VP checks. The frozen matrix also supplies the parameter pairs for the later ODE error budget. Four- and eight-day windows, other detector geometries, solver settings for a learned score, and formal physical training have separate validation.

## Evidence and replay

- [Frozen configuration](../../../../configs/research/route-b/tdcii-p4-analytic-controls.json)
- [Candidates, prior and pair registry](candidate-registry.json)
- [Known answers and negative-control results](known-answers.json)
- [Probe observations, covariances and FFT grid](probe-and-grid-fixtures.npz)
- [Verification report](verification.json)
- [Independent replay and checksums](replay.json)

Run from the repository root with the full P2.8 fixture identified by its SHA-256 in the P3.8 handoff. The command requires a new output directory. The accepted run and independent replay produced four byte-identical files.

```sh
PYTHONWARNINGS=error JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/route-b/freeze-tdcii-p4-analytic-controls.py \
  --fixture runs/route-a/tdcii-p2-handoff/p3-engineering-inputs.npz \
  --output runs/route-b/tdcii-p4-1-new-replay
```
