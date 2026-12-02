# P2-TDCII.8 — acceptance and frozen P3 engineering inputs

The [handoff manifest](verification.json) pins the P2 evidence at `842943e` and records the SHA-256 of each acceptance report and every parent data archive. It verifies the P2.5 convergence checks, the P2.6 two-polarization normalization correction and the P2.7 statistical gates. The three-point foreground covariance is independently cross-checked against P2.5. The [handoff configuration](../../../../configs/research/route-a/tdcii-p3-handoff.json) registers the selected observation keys and scope.

## P3 inputs

| Input | Contents |
| --- | --- |
| Controlled observations | 12 cases covering 3 registered ten-parameter points, realization IDs 1000 and 1127, and G/P. Each has a two-day XYZ FFT, matched time/frequency axes, and preserved foreground and shared component FFTs. |
| Ensemble | The P2.7 parent retains 128 independent pairs at each of the three points. Its SHA-256 and replay evidence are carried through the manifest. |
| Response and covariance | The reference uses the static equal-arm midpoint table, summed-polarization SGWB response, ACC/OMS transfers and the corrected source-frame convention. Fixed-truth foreground covariance and probe covariance/pseudo-covariance are included. |
| Official release benchmarks | The equal-arm `TDCII2.8_EQ.h5` and unequal-arm `TDCII2.8.h5` are separately labelled. The fixture contains same-window FFTs for total XYZ, foreground, noise and SGWB. The release truth stays in the original HDF5 metadata. Both releases pass component FFT closure. |

The [loader](../../../../src/sgwb_diffusion/data/tdcii_p3_handoff.py) selects a controlled case by `(point, realization_id, law)`. It returns the existing A-original arrays, including `data/obs_csd_star`, together with the ten-parameter injection, packed XYZ and the reference foreground covariance at that point. The covariance uses the raw Hann FFT, the left-conjugated outer product and the daily FFT PSD factor of 645.4875. The fixture is written under the ignored run directory to keep generated arrays and official-product slices together with their local inputs.

## Likelihood smoke and transfer limits

The [readback and likelihood smoke](likelihood-smoke.json) uses the existing JAX A-original interface and a separate NumPy Cholesky calculation. All 12 cases return finite A-original and fixed-truth matched densities. The maximum absolute JAX–NumPy A-original log-density difference is 4.66e-10. The reader rejects all three invalid-selection controls. An [independent freeze replay](replay.json) reproduces all 23 arrays, the manifest bytes and the archive SHA-256 exactly.

P3 can develop and test A-original on this cohort, build the **parameter-dependent** A-matched covariance, and validate an A-correlated Gaussian control before attributing residual differences to higher moments. The three fixed-truth matrices and probe moments are reference checks for that work.

The controlled scope uses the Figure 8 reference instrument amplitudes, the existing local Galactic parameter box, 218,547 guarded sources, 395 daily bins and the 1–5.6 mHz requested analysis band. The midpoint and corner remain separate injections. Official observations remain release diagnostics with their own physical definitions. The 8-day/12 mHz grid, unequal-arm controlled injections, 90-day simulation and broad-prior model require their own physical validation. The earlier four-day Sangria handoff retains its historical scope.

## Replay

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLCONFIGDIR=/tmp/tdcii-p2-mpl
environments/tdc/.venv/bin/python scripts/research/route-a/freeze-tdcii-p2-handoff.py \
  --ensemble runs/route-a/tdcii-p2-ensemble/observations.npz \
  --pair runs/route-a/tdcii-p2-paired/first-pair-sgwb-v2.h5 \
  --convergence runs/route-a/tdcii-p2-convergence/spectral-levels.npz \
  --archive runs/route-a/tdcii-p2-handoff/p3-engineering-inputs.npz \
  --output results/research/route-a/p2-tdcii-handoff/verification.json

JAX_PLATFORMS=cpu environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/route-a/check-tdcii-p3-handoff.py \
  --archive runs/route-a/tdcii-p2-handoff/p3-engineering-inputs.npz \
  --manifest results/research/route-a/p2-tdcii-handoff/verification.json \
  --output results/research/route-a/p2-tdcii-handoff/likelihood-smoke.json
```
