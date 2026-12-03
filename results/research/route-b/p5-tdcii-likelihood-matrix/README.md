# P5-TDCII.6 learned likelihood acceptance matrix

The [matrix](matrix.json) binds the two-day equal-arm validation IDs, archive hashes, ten-parameter coordinates, VP schedule, reference inputs, frozen whitening, model identities and solver settings. The [protocol](../../../../configs/research/route-b/tdcii-p5-likelihood-matrix.json) defines point selection and thresholds.

- All 16 validation archives were authenticated. Both G/P members passed the existing component-closure and whitened-state checks and share an injection point within each pair.
- Validation IDs ending in 000000, 000007 and 000015 have 26 points each. These include the injection, two single-coordinate offsets for each parameter, three actual draws from the archived E4 weighted A-matched posterior and two prior stress points. The E4 draws are reference proxies for the scan. They do not establish support for the new observations.
- The full matrix has 91 pair-level parameter entries, or 182 observation-parameter evaluations per candidate. The first pair is flagged for smoke evaluation. Start with its injection and one single-coordinate perturbation. A-matched is the zero residual baseline. Both trained EMA files reload in the same 4,740 real coordinates.
- The DOP853 engineering gates are 0.01 nat for the stricter solver comparison and terminal sensitivity, and 0.1 nat for the candidate versus strict comparison. These are maximum parameter-pair log-likelihood difference errors per fixed observation and model. The zero-residual oracle also has an absolute log-ratio check. Measure learned discrepancy against exact oracles separately from numerical discrepancy between integrators. The physical terminal check compares two endpoints under the same frozen field.
- Status is **frozen inputs verified**. The ODE gates await evaluation. The multi-condition Gaussian and moment-matched non-Gaussian oracles require their own registered learning thresholds. The locked test set remains sealed.

## Replay

From the repository root, use the independent environment and the existing two-day cohort. The runner authenticates inputs and compares the generated matrix byte for byte.

    PYTHONPATH=src JAX_PLATFORMS=cpu environments/taiji-sgwb-time-domain/.venv/bin/python \
      scripts/research/route-b/freeze-tdcii-p5-likelihood-matrix.py \
      --cohort runs/route-b/tdcii-p5-cohort-64-16 \
      --verify results/research/route-b/p5-tdcii-likelihood-matrix/matrix.json

The [strict ODE qualification](../p5-tdcii-strict-ode/README.md) records the subsequent run on this matrix's first pair.
