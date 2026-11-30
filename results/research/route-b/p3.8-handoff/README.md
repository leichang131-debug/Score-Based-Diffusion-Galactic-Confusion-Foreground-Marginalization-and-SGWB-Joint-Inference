# P3.8 — Route A reference handoff to Route B

**P3.8 passes for the equal-arm `fit_081` engineering scope.** The next stage can use the frozen A-matched reference for P4 analytic density controls. A-original remains the original-paper comparator. All referenced P3.5–P3.7 acceptance inputs and the source plot artifacts are hash checked. [Handoff configuration](../../../../configs/research/route-b/p3.8-handoff.json) · [Numerical verification](verification.json) · [Portable convention fixtures](route-b-convention-fixtures.npz)

## Data and likelihood interface

Use `route_b_features.pack_xyz` on the complex XYZ FFT coefficients already produced by the shared observation pipeline. With a stored coefficient column `d`, the observed left-conjugated CSD is `conj(d) dᵀ`. The six real channels are consequently the real parts of X, Y, Z followed by the negatives of their imaginary parts. The tensor axes are feature, day and frequency. Conjugation and packing have unit absolute determinant. The original ten code coordinates, priors, injection, retained frequencies and indices into the original retained grid are archived.

For each candidate `theta`, the reference is `make_matched_gaussian(...).covariance(theta)`, with one Hermitian XYZ block `C` per day and frequency in model units. Use `fft_real_covariance` to obtain the covariance of the six stored real coordinates. With the fixed FFT factor `F`, it is `(F/2) [[Re C, -Im C], [Im C, Re C]]`. The factor F converts the model units to the stored FFT coordinates. The factor one half converts a proper-complex covariance to real coordinates. The four-day and eight-day models use their own archived band covariance and response tables. The observed data, prior and frequency mask stay identical within each A/B comparison.

P4 should use the normalized real reference density on these coordinates. When a fixed map `x = W(y - mu)` is fitted from fresh training data, transform the reference covariance as `W Sigma Wᵀ` and the reference mean in the same way. Add the fixed log absolute determinant when expressing the flow density in stored-data coordinates. Define the log correction as the normalized flow log density minus the normalized A-matched log density, both in the same coordinates. The arithmetic test uses a fixed invertible matrix only to verify that Jacobian. A production whitening transform remains to be estimated on independent training data.

| Fixture | Packed shape | Purpose |
| --- | --- | --- |
| `P_packed` | `[6, 4, 396]` | Same four-day population observation as E2/E5 |
| `G_matched_packed` | `[6, 4, 396]` | Same four-day foreground-moment control as E3/E4 |
| `expanded-00_packed` | `[6, 8, 602]` | First registered expanded population observation |
| `known_gaussian_packed` | `[6, 4, 396]` | Independent exact proper-complex block-Gaussian draw at the registered injection |

The exact block-Gaussian draw is a known reference density for P4. The simulated `G_matched` foreground preserves cross-day and cross-frequency covariance and can retain pseudo-covariance. Its deviation from a product of proper-complex reference blocks is a physical-model comparison.

## Verification and evaluation policy

- Checked 24 pinned input files and all A3–A5 plot artifacts listed by the accepted figure manifest. The historical four-day population CSD is reconstructed exactly from the complex input.
- Checked the full real and original complex A-matched density at nine parameter points per fixture on three fixtures. The maximum discrepancy, including the fixed-transform Jacobian check, was `4.66e-10` log units. The A-original real/complex comparison at the injection also passed. The exact block-Gaussian draw matched its known density.
- Preserve all published 28 independent pilot pairs and four expanded pilot pairs as exposed engineering regression cases. Fit stages receive the observation and prior. Read injection truth during evaluation. Reserve distinct namespaces for fresh training, validation and locked test realizations, and split by the complete observation pair. Cohort sizes and unseen production IDs are registered before generating or spending those streams.
- Retain the A4 definitions for median bias, central 68% and 95% marginal coverage, exact 95% binomial intervals, widths, failure denominators and parameter order. Compare cohorts separately and report mixed sampling budgets as sensitivity analysis. Also track pointwise spectral recovery, runtime and effective samples per wall-clock hour. [A4 metric table](../../route-a/p3.7-results/a4_cohort_statistics.csv)
- P4 analytic controls can begin now. Full Route B training and locked test evaluation require fresh data and training-only whitening. The existing pilot results validate four days and the stated eight-day extension. The 90-day scientific regime and low-frequency catalogue convergence remain separate validation tasks.

## Reproduce the handoff checks

Run from the repository root with the pinned CPU environment and a fresh output directory.

```sh
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/route-b/verify-p3-8-handoff.py \
  --output runs/route-a/p3.8-handoff-replay
```
