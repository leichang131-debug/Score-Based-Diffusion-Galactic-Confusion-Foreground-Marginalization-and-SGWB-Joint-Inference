# P3-TDCII.8 — Frozen Gaussian reference for Route B

**Status:** Passed for the two-day equal-arm time-domain pilot. The frozen reference is the normalized, parameter-dependent full-grid A-matched Gaussian for E3 and E4. A-original retains the paper likelihood as a same-data comparator. A-correlated retains the finite-window Gaussian comparator for E5/E6 on its registered 60-real-coordinate probe.

## Data and density contract

- The data are the two-day equal-arm TDC II controlled G/P realizations from P2.8. Each realization uses 395 selected frequencies per day, approximately 1.010805–5.588474 mHz, and 4,740 real coordinates. The archive stores `[feature, day, frequency]` and the score interface uses `[day, frequency, feature]`. The feature order is `[Re X, Re Y, Re Z, -Im X, -Im Y, -Im Z]`, matching the packed conjugated XYZ convention.
- For each day and frequency, let `C(theta)` denote the complex PSD covariance from A-matched. With the frozen Hann FFT factor `q = 645.4875`, the packed-real covariance block is `(q/2) * [[Re C, -Im C], [Im C, Re C]]`. The reference density includes the full Gaussian constant and log determinant for all 790 blocks. It uses the same ten-parameter order, prior bounds and seven-band foreground cache as the P3 matrix.
- For an optional fixed affine map `x = W (y - center)`, the reference mean is `-W center`. The covariance at VP time `t` is `alpha(t)^2 W Sigma(theta) W^T + (1-alpha(t)^2) I`. Add the sum of the block log absolute determinants of `W` to a clean density in model coordinates to recover the raw packed FFT density. The same change of coordinates cancels in a density ratio. The reference supports shared, per-frequency and per-day/frequency transforms. A fitted transform must use the fresh training cohort and be frozen before validation or inference.
- E5/E6 selects positions `[0, 1, 197, 198, 394]` in each day of the frozen grid and concatenates all native real parts followed by all native positive imaginary parts. Its dense probe density has its own observation space.
- G is the physical Gaussian foreground control and can retain finite-window correlations. The synthetic block null is drawn directly from the frozen A-matched product Gaussian. A separate synthetic dense control is drawn from the finite-window probe covariance.
- P2/P3 G/P observations and the published fixtures are exposed engineering regression inputs. The configuration reserves fresh namespaces for training, validation and locked testing. Cohort generation, whitening fit and production-window validation are pending.

## Verification

| Check | Result |
| --- | ---: |
| Upstream P3.7 products verified | 17 |
| Observed E3/E4 density comparisons across two injections | 32 |
| Maximum A-matched log-density difference on the 28 nonzero-OMS cases | `6.26e-9` |
| Maximum A-matched log-density difference including the four zero-OMS cases | `1.93e-7` |
| Low-noise pressure tests | 16 |
| Maximum low-noise error against the independent conditioned calculation, including affine density recovery | `5.52e-7` |
| Maximum A-original / A-correlated probe log-density error against independent calculations | `2.62e-10` / `3.69e-11` |
| Exact block-null log-density error | `2.92e-11` |
| Outside-prior cases rejected | 4 |
| Cache fingerprint rejection and byte-identical replay | Passed |

The largest low-noise difference against the independent calculation from direct XYZ evaluation was 14.53 log-density units. The Route B adapter applies the fixed common-mode basis before assembling the covariance components, factors there, and evaluates the density in the registered coordinates with the exact determinant. The legacy comparison uses the ordinary path at nonzero OMS and the configured absolute-or-relative tolerance at zero OMS. Independent low-noise checks use an absolute gate of `1e-6`. The JSON records per-candidate results, including the VP density, score and divergence checks at `t = 0, 0.1, 0.5, 1`.

## Use and replay

Load the adapter with `load_tdcii_route_b_reference(matrix, fixture, cache, experiment_id, **fingerprints)` from `sgwb_diffusion.likelihoods.tdcii_route_b_reference`. The three input fingerprints are `expected_matrix_sha256`, `expected_fixture_sha256`, and `expected_cache_sha256` in the verification report. The matrix is `configs/research/route-a/tdcii-p3-experiment-matrix.json`. The fixture is the full regenerated P2.8 archive used by the replay command. The matched cache is `results/research/route-a/p3-tdcii-matched/band-csd.npz`. Select E3 or E4 and the registered injection, then call `ref.prepare(theta, schedule, whitening=fixed_whitening)`. The returned object supplies `transform_observation(packed)`, `gaussian.evaluate(x, t)` for density, score and divergence, and `raw_logpdf(packed)` for the normalized clean reference.

Use the tracked portable fixture for regression vectors and known Gaussian controls. For a full replay, regenerate the original P2.8 input archive using its documented command and verify its SHA-256 against the report, then run from the repository root. [P2.8 input and regeneration instructions](../../route-a/p2-tdcii-handoff/README.md)

```sh
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/route-b/freeze-tdcii-p3-handoff.py \
  --fixture runs/route-a/tdcii-p2-handoff/p3-engineering-inputs.npz \
  --output runs/route-b/tdcii-p3-handoff-replay
```

Choose a fresh output directory for each replay. The run is pinned to the accepted P3.7 source revision for upstream evidence and records SHA-256 values for the input files and implementation. P4 can now use this reference for null-score and likelihood normalization tests on the frozen TDC II pilot grid.

- [Frozen configuration](../../../../configs/research/route-b/tdcii-p3-handoff.json)
- [Verification report](verification.json)
- [Portable regression fixtures](reference-fixtures.npz)
- [Replay evidence](replay.json)
