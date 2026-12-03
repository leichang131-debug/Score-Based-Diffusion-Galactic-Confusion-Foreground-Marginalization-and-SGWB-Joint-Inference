# TDC II P1.1 and P1.2 input acceptance

This record applies to [Route A/B v1.2](../../../../docs/research-plan/route-ab/route-ab-implementation-plan-v1.2.pdf). The [machine-readable registration](../../../../configs/research/shared/tdcii-p1-input-contract.json) is the input contract for the TDC II migration. The original Figure 8 and Sangria engineering records retain their own configurations.

## P1-TDCII.1 — three configurations and ten parameters

| Configuration | Figure 8 reference | TDC II role |
| --- | --- | --- |
| Static equal-arm FD | `fit_079`, static analytic response and ACC/OMS tables | Analytic and Gaussian control on the reference frequency grid |
| Equal-arm TD | `fit_081`, equal-arm TD response | Primary configuration, published `TDCII2.8_EQ.h5` and a separate controlled injection |
| Unequal-arm TD | `fit_083`, segment-dependent response | Read-path and migration configuration, published `TDCII2.8.h5` and separately registered controlled injections |

The [contract check](contract.json) opens the three author posterior archives, checks their hashes, parameter order, truth and prior bounds, and verifies the 3,419-point frequency grid against `fit_079` and `fit_081`. The `fit_083` author posterior omits the grid and response tables. Its grid is reconstructed from the archived observation contract, and the segment-dependent response is identified from the historical run record. The [parameter replay](parameter-replay.json) also checks the pinned driver and priors, the three fresh Bilby outputs and the paper/code/network conversions. The code–network round trip has maximum absolute error `4.44e-16` in code coordinates.

The released TDC II benchmark uses the released XYZ, astrophysical power law and six per-link amplitudes for each noise type. The 2+4+2+2 controlled experiment uses the original ten-parameter contract with two shared ACC/OMS amplitudes and a two-parameter sound-wave component. The new TDC II sampling cadence is 5 s. The 2.5 s Figure 8 grid and its retained-bin count apply to the reference campaign.

## P1-TDCII.2 — runtime input paths

The [local input report](local-inputs.json) checks both published HDF5 products, the two catalogue files, both annual transfer tables and the corresponding orbit files. It verifies the active inputs against the existing release checksums and opens the actual observables. The HDF5 probe reads 128 points at zero-based indices `[17276,17404)`, spanning `86,380–87,015 s` around the first midnight. Time and XYZ/foreground/noise/SGWB slices each have a deterministic SHA-256. The product closure check uses the released sum order. The catalogue probes use three rows from read-only memory maps. Release-wide scans and ZIP extraction evidence are in the [acquisition record](../tdcii-training-inputs/README.md).

The [A800 input report](a800-inputs.json) records a fresh read on the server. The [cross-host comparison](cross-host-comparison.json) confirms identical active-product checksums, HDF5 probe samples, orbit tables, catalogue probes and transfer-table checks on both hosts.

The two sets of position and velocity tables use the pinned Triangle-Simulator files. The unequal-arm orbit HDF5 is independently read and checked against its prior manifest. The annual transfer tables are opened and checked on their published frequency grid. New source reference epoch, detailed TDI delay verification and FFT normalization are subsequent P1 steps.

## Replay

From the repository root, use the installed Full-Covariance environment for local checks.

```sh
py=environments/taiji-sgwb-time-domain/.venv/bin/python
JAX_PLATFORMS=cpu "$py" scripts/research/shared/verify-parameter-contract.py
"$py" scripts/research/shared/verify-tdcii-p1-inputs.py contract
"$py" scripts/research/shared/verify-tdcii-p1-inputs.py inputs --host local
```

On the A800, use the same verifier and reference manifests from the repository with `environments/taiji-sgwb-linux-cpu/bin/python` and `inputs --host a800`. Server paths are explicit in the configuration. To compare fresh reports, load both JSON files and compare their `configuration_sha256`, `products`, `catalogues` and `transfer_tables` fields.
