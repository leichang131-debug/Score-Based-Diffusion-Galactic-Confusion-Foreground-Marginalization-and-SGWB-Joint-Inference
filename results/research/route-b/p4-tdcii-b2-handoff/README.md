# P4-TDCII.7 — B2 and P5 engineering handoff

The two-day equal-arm TDC II analytic stage passes. The handoff gathers P4.1–P4.6 and the follow-up audit, with a fresh byte-identical replay of the inference and DSM preflight. The two-day main input has 4,740 real coordinates and a controlled matched reference. The longer timing panels use synthetic sizes. The official 4/8-day XYZ checks use A-original.

## B2 caption

**B2 | TDC II analytic likelihood validation.** (a) Absolute errors of the selected ODE across all 6,240 registered parameter pairs in the two-day controls, relative to strict ODE and direct Gaussian values. The acceptance limit is 0.1. The maximum error relative to the direct oracle is 0.09032. Values below the plotting floors are displayed at those floors. (b) Divergence errors for the two Gaussian and two nonlinear controls, including 144 full-grid nonlinear states. Horizontal marks show the group maxima. The full-grid maximum is `3.19e-12`. (c) Sensitivity to a standard normal terminal and a positive-time start. The same-state curve starts at the original observation. The transported curve uses the analytically transported state and includes the prefix Jacobian. (d) Maximum pair error versus ODE tolerance and steady CPU wall times for the passing setting at each size with P10–P90 bars. Four-day and eight-day timings use synthetic size controls.

[Figure PDF](B2_tdcii_validation.pdf) · [PNG preview](B2_tdcii_validation.png) · [All pair results](B2-pairs.csv) · [Figure source values](B2-source-data.json)

## Evidence and P5 handoff

- [Acceptance and input fingerprints](verification.json) · [Byte-identical render replay](replay.json)
- [P5 implementation handoff](P5-interface.md) · [Machine-readable P5 interface contract](p5-interface.json)
- [Long-window follow-up audit](../p4-tdcii-scale-followup/README.md)
- [Validation and rendering configuration](../../../../configs/research/route-b/tdcii-p4-b2-handoff.json)

The acceptance record covers the 40 registered candidates, 3,360 VP cases, residual controls, normalized flow density, the full parameter-pair error budget and the 1,122-call scale benchmark with a 1,740-evaluation follow-up. P5 can advance on adapter smoke checks and independent cohort preparation. Physical training, learned-likelihood accuracy and A800 timing have separate gates.

## Replay

Run from the repository root with the frozen controlled fixture. The plotting environment records Matplotlib and NumPy versions. The plot command filters a dependency deprecation warning.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
export MPLCONFIGDIR=/tmp/tdcii-b2-mpl
py=environments/taiji-sgwb-time-domain/.venv/bin/python
fixture=runs/route-a/tdcii-p2-handoff/p3-engineering-inputs.npz
receipt=runs/route-b/tdcii-p4-7-new-interface-replay.json
PYTHONWARNINGS=error "$py" scripts/research/route-b/verify-tdcii-p4-interface.py \
  --fixture "$fixture" --output "$receipt"
PYTHONWARNINGS=error,ignore::DeprecationWarning "$py" \
  scripts/research/route-b/build-tdcii-p4-b2-handoff.py \
  --interface-replay "$receipt" --output runs/route-b/tdcii-p4-7-new-replay
```
