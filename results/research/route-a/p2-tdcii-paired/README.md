# P2-TDCII.6 — first controlled Gaussian / population observation pair

**The corrected two-day equal-arm pair passes the absolute SGWB PSD, component closure, covariance and HDF5 readback checks.** The report fixes the Figure 8 ten-parameter injection, the same 395 retained frequency bins per day in 1–5.6 mHz, the original TDC II catalogue fingerprints and the P2.5 guarded pool of 218,547 source rows. [Verification report](verification.json) · [Configuration](../../../../configs/research/route-a/tdcii-p2-paired.json)

## Generation

Both observations share the same ACC, OMS, astrophysical background and sound-wave background realizations. Each common component uses its own PCG64 stream and one real, two-day XYZ draw on the full 5 s time grid. Those draws use the static equal-arm midpoint transfer with the full fractional-frequency XYZ spectral matrix. This short-pilot approximation applies to the common components. The moving-orbit source envelopes used for the foreground follow the P2.5 model. The common time series are run through the P1 time-domain preprocessing once per component. The common spectra use the [polarization-summed SGWB adapter](../../../../src/sgwb_diffusion/physics/tdcii_sgwb.py).

The foreground is synthesized in the **retained raw FFT coordinates** using the validated P2.5 response envelope and the discrete Hann and mean-removal operator. For each source, the positive and negative frequency branches enter as `a*z + b*conj(z)`. The same amplitude weights, source rows, branch coefficients and global TCB basis are used in both models. In **P**, `z` is a unit phasor with a uniformly distributed phase keyed by the original source row. In **G**, `z` is a zero-mean proper complex Gaussian of unit variance, drawn in frozen row order. Draws remain the same for a source across both days. Both use separate streams.

Both coefficient laws have zero mean, unit `E[|z|²]` and zero `E[z²]`. Therefore the Gaussian construction matches the joint real/imaginary second moments of the foreground model, including inter-frequency, inter-day and pseudo-covariance. The artifact verifies the diagonal frequency blocks against P2.5 and independently checks the covariance and pseudo-covariance on 30 complex coordinates spanning both days, adjacent/edge bins and all XYZ channels. The empirical many-realization G/P comparison belongs to P2.7.

## SGWB polarization normalization

The initial artifact at commit `8811a88` used the polarization-averaged response for AST and SW. The per-polarization strain PSD is `3 H0² Ω / (4 π² f³)`. The response table averages the two polarization outer products, so the XYZ PSD uses twice that table times the per-polarization strain PSD. P1.7 already applies this factor. The official equal-arm generator independently draws both polarizations and its combination notebook explicitly doubles the averaged response. [Official synthesis](https://github.com/TriangleDataCenter/TDCII_Training_Sets/blob/main/Scripts/TDCII2.8_EQ/SGWB.ipynb) · [Official PSD prediction](https://github.com/TriangleDataCenter/TDCII_Training_Sets/blob/main/Scripts/TDCII2.8_EQ/Combination.ipynb)

The corrected generation checks AST and SW separately against direct sums of the two projected polarization PSDs at six physical frequencies. A half-power negative control produces a 50% discrepancy. A same-seed comparison with the historical HDF5 file verifies the expected power ratio of two for AST and SW, bitwise agreement for ACC and OMS, and numerical agreement for both foreground draws. [Normalization audit](sgwb-normalization.json)

## Observations and measured gates

| Check | Result |
| --- | --- |
| Time and axes | Two contiguous 5 s days, shared time/frequency fingerprints, 395 bins per day and the same 10 code-coordinate truth values in both observations. |
| Shapes | FFT `(2, 395, 3)`, left-conjugated cross spectra `(2, 395, 3, 3)`, packed coordinates `(6, 2, 395)`. The Hann factor is 645.4875. |
| Shared physical draws | The ACC, OMS, AST and SW coefficients are exactly equal between G and P. The largest relative peak error across the corrected linear sum checks is 6.10e-15. The G-minus-P identity has relative peak error 1.56e-16. |
| Matched moments | Per-frequency foreground covariance replay differs from P2.5 by 1.70e-14 relative. The probe covariance and pseudo-covariance residuals are 2.85e-15 and 2.29e-16 in covariance units. |
| Resources | The corrected local run took about 31 s in total, including about 26 s for the two foreground draws. Peak process RSS was about 4.12 GB. |

The HDF5 artifact is `runs/route-a/tdcii-p2-paired/first-pair-sgwb-v2.h5`. Groups `G` and `P` each contain `theta`, `parameter_names`, `time_tcb_s`, `frequency`, `fft_xyz`, `obs_csd_star`, `fft_psd_factor`, packed XYZ and the FFT components. The root `run_manifest` links both views to the same inputs. `component_time_series` contains the four common raw draws. This archive represents the **paired spectral observation**. Source foregrounds and the G/P totals are represented on the retained FFT grid. The historical `first-pair.h5` is retained as the half-power control. Use `first-pair-sgwb-v2.h5` for P2.7. The report records the archive and observation fingerprints. The data archive stays in the ignored run directory. The [independent rerun](replay.json) compared all 40 numeric and parameter datasets. Twenty-nine were bitwise identical, including the shared common components. The rest agreed within 3.05e-13 in relative peak units, with different whole-file SHA-256 values.

The result is a short two-day equal-arm controlled injection with the registered source pool. The 90-day and unequal-arm cases require their respective source and response checks. The [P2.7 ensemble](../p2-tdcii-ensemble/README.md) uses distinct realization IDs to evaluate multi-pair statistics and compare the controlled observation with the official products. The [physical scope audit](../p2-tdcii-validity-scope/README.md) verifies the two-day midpoint approximation at the covariance level and sets the reference-noise, local-prior and frequency-coverage limits.

## Replay

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLCONFIGDIR=/tmp/tdcii-p2-mpl
environments/tdc/.venv/bin/python scripts/research/route-a/run-tdcii-p2-paired.py \
  --bright-map runs/route-a/tdcii-p2-handoff/bright-full-rows.npy \
  --convergence-archive runs/route-a/tdcii-p2-convergence/spectral-levels.npz \
  --artifact runs/route-a/tdcii-p2-paired/first-pair-sgwb-v2.h5 \
  --output results/research/route-a/p2-tdcii-paired/verification.json
```

To audit the correction against the pinned historical local file:

```sh
environments/tdc/.venv/bin/python scripts/research/route-a/check-tdcii-p2-sgwb-normalization.py \
  --historical runs/route-a/tdcii-p2-paired/first-pair.h5 \
  --corrected runs/route-a/tdcii-p2-paired/first-pair-sgwb-v2.h5 \
  --output results/research/route-a/p2-tdcii-paired/sgwb-normalization.json
```
