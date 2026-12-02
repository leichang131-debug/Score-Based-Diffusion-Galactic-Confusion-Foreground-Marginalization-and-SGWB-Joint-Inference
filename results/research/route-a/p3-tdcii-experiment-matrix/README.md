# P3-TDCII.1 — frozen experiment matrix and parameter domain

The [matrix configuration](../../../../configs/research/route-a/tdcii-p3-experiment-matrix.json) and [verification report](verification.json) pin the P2.8 inputs at `e9f424d`. The validator opens the P3 fixture and its parent P2.7 ensemble, checks both SHA-256 digests, and verifies that the fixture FFTs were extracted from that ensemble. The test covers the source roster, observation window, raw Hann normalization and polarization convention.

| Likelihood | Gaussian observation | Population observation | Status |
| --- | --- | --- | --- |
| A-original | E1 | E2 | P2.8 density smoke passed |
| A-matched | E3 | E4 | Parameter-dependent TDC II cache and likelihood pending |
| A-correlated | E5 | E6 | TDC II finite-window and joint covariance validation pending |

Each G case reads the same G array for a given realization and each P case reads the same P array. G and P share the injection and four nonforeground component draws. The primary diagnosis uses the strict interior injection `box_midpoint` and realization 1000. Realization 1127 is the secondary representative pair, with the same interior truth. The Figure 8 injection and maximum-power corner remain regression fixtures.

## Common domain

The six experiments share the two-day equal-arm window, 5 s cadence, 395 bins per day, 1–5.6 mHz requested band, Hann factor 645.4875 and summed-polarization SGWB response. The 218,547 guarded source rows remain fixed under the Figure 8 noise definition `[3, 8]` in code coordinates. Candidate ACC and OMS amplitudes may vary in the likelihood. The unresolved-source screening evidence applies to the fixed reference noise.

All ten variables use independent uniforms in the paper's code coordinates. The four Galactic bounds are restricted to the calibrated physical box.

| Name | Bounds |
| --- | --- |
| `log_A1` | [−15.4, −15.0] |
| `alpha1` | [−5.7, −5.2] |
| `log_A2` | [−6.32, −6.0] |
| `alpha2` | [−6.2, −5.7] |

The other six bounds are inherited exactly from the paper contract. The [registered loader](../../../../src/sgwb_diffusion/data/tdcii_p3_matrix.py) returns the array bundle and ordered bounds, and provides a shared uniform-prior evaluator that rejects points outside those bounds. The test accepts all 20 exact endpoint controls, rejects their 20 adjacent exterior controls and rejects invalid vectors.

The finite-window ablation compares local PSD blocks, finite-window diagonal blocks and the finite-window correlated model on the same stored coordinates. A subset comparison must register one common coordinate list before fitting. Official equal-arm and unequal-arm releases remain descriptive benchmarks with their original HDF5 metadata. They carry no controlled-injection truth.

## Replay

```sh
environments/taiji-sgwb-time-domain/.venv/bin/python scripts/research/route-a/freeze-tdcii-p3-matrix.py \
  --archive runs/route-a/tdcii-p2-handoff/p3-engineering-inputs.npz \
  --ensemble runs/route-a/tdcii-p2-ensemble/observations.npz \
  --output results/research/route-a/p3-tdcii-experiment-matrix/verification.json
```

All six experiment entries were read for both representative pairs. The independent replay produced the same manifest bytes. This matrix registers the diagnostic sampler seeds. The [P3-TDCII.2 sampling and recovery evidence](../p3-tdcii-sampling-smoke/README.md) records the smoke budget and measured runtime.
