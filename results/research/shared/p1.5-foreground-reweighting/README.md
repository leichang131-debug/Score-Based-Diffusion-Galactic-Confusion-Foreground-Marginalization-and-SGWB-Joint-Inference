# Route A P1.5 — Galactic foreground amplitude calibration

**Passed on the declared source-frame pilot support.** The four Figure 8 Galactic parameters map to actual Sangria waveform amplitudes through a shared band-power convention. The executable pilot covers **0.1–12 mHz** in 11 bands and uses 23,386,237 detached binaries. [Configuration](../../../../configs/research/shared/foreground-reweighting.json) · [Numerical evidence and all band tables](verification.json)

## Power convention and mapping

At the catalogue reference epoch, give source \(k\) its reference GW frequency \(f_k\), strain amplitude \(A_k\), and inclination cosine \(c_k\). The circular-binary polarizations have amplitudes \(A_k(1+c_k^2)\) and \(2A_kc_k\). Phase averaging contributes a factor of one half for each polarization. Taking the mean over the two polarization powers yields

\[
p_k = \frac{A_k^2}{4}\big[(1+c_k^2)^2 + 4c_k^2\big],\qquad
P_b^{\rm cat} = \sum_{f_k\in b}p_k .
\]

This convention matches the baseline's one-sided strain PSD per polarization. Its mean-over-polarizations form also applies to the detached catalogue, for which the two powers can differ by source and direction. In the isotropic baseline generator, the plus and cross waveforms are drawn independently from the same spectrum and scaled by sky pixel count. In the catalogue calculation, sky rotation preserves the sum of polarization powers. The result is a scalar source-frame band power and leaves the sky dependence to the Taiji response. [Baseline generator](../../../../external/taiji-sgwb-time-domain/py_code/lisa_generate.py) · [Catalogue waveform convention](../p1.4-dwd-catalogue/README.md)

The target integrates the paper's Galactic energy-density template, using the full-covariance baseline's \(H_0\) and reference frequency \(0.016\,\mathrm{Hz}\).

\[
P_b^{\rm tar} = \int_b \frac{3H_0^2}{4\pi^2 f^3}
  \frac{10^{\log_{10}A_1}(f/0.016\,\mathrm{Hz})^{\alpha_1}}
       {1+10^{\log_{10}A_2}(f/0.016\,\mathrm{Hz})^{\alpha_2}}\,df,
\qquad
A'_k=A_k\sqrt{P_b^{\rm tar}/P_b^{\rm cat}}.
\]

Apply the weight once, to the catalogue amplitude or equivalently to both waveform polarizations. Source frequencies, phases, inclinations and directions are preserved. The weights are computed from the pinned catalogue and parameters, before drawing phases or evaluating the detector. [Mapping implementation](../../../../src/sgwb_diffusion/physics/foreground.py) · [Baseline spectral model](../../../../external/taiji-sgwb-time-domain/scripts/astro/ch33_sw10_fullxyz_20260531.py)

## Validation results and scope

- The Figure 8 injection and four single-parameter changes inside the prior were checked. An independent adaptive quadrature agreed with the implementation to about `1.03e-14` relative error. For each parameter point the test scaled every selected source amplitude, recomputed its individual power and summed by band. The largest relative reconstruction error was `1.67e-15`, below `1e-10`. The two P1.4 waveform samples also reproduced the squared-amplitude scaling by independent phase averaging.
- The exploratory support thresholds are 100 sources and 30 power-effective sources per band. The latter counts concentration as \((\sum p_k)^2/\sum p_k^2\), rather than assuming each row contributes equally. The 1.4–2.0 mHz diagnostic sub-band had 46,339 sources but only 11.88 power-effective sources. Combining it with 1.0–1.4 mHz gives a supported 1.0–2.0 mHz calibration band. All 11 pilot bands pass the thresholds. These thresholds select bands for P1.5 and are not detector-level convergence criteria.
- The high-frequency diagnostic bands are sparse from 12 to 45 mHz and empty from 45 mHz upward. Requesting calibration of all audit bands fails on the empty bands. Weight lookups outside the declared pilot range also fail explicitly. Initial carrier bands are separate from the likelihood mask. P2 needs a guard-band and response study and an explicit model choice for uncalibrated frequencies before running a full-band comparison.
- The 16 prior-corner tests yielded amplitude weights from about \(1.17\times10^{-9}\) to \(5.15\times10^7\), with no clipping. These are stress-test values at the corners. The implementation does not certify physical realism over the full prior. This matters for later training-domain and simulation checks.

This stage verifies the source-frame ensemble power only. A detector-frame periodogram from one realization can differ from the target envelope. Response-aware means and cross spectra, realizations with independently drawn phases, out-of-band leakage, and a full likelihood comparison belong to later steps.

From the repository root, with the pinned HDF5 in local ignored storage.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/shared/verify-foreground-reweighting.py
```
