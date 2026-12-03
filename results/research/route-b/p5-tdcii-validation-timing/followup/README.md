# P5.6 strict scans, peak-frequency ranking and timing follow-up

The two additional G/P scan pairs were evaluated with the tighter ODE on both selected 20,000-update EMA models. The eight model/observation scans cover 208 strict evaluations. Their maximum fast-versus-strict parameter-pair error was 1.24e-6 nat against the 0.1 nat engineering limit. The fast values come from the existing validation archive. [Scans and rankings](ranking.json) · [Input and evidence checks](acceptance.json)

## Peak-frequency ranking

The scan holds nine parameters fixed at the injection and compares three sound-wave peak frequency values. The 60-dimensional control projects the same observed XYZ coefficients and compares local and finite-window correlated Gaussian likelihoods on those same coordinates. It provides a controlled test of that covariance correction and measures a limited frequency subset of the full likelihood.

Across the six G/P observations, the correlated Gaussian control favors the lower peak frequency in all six. The absolute change from the injection stays below 0.15 nat in these probe coordinates. In the full 4,740-dimensional calculation, the affine model favors the lower peak frequency in all six. The hybrid favors it in two and favors the upper frequency in four. Several full-data learned differences exceed 10 nat. The ranking changes persist at strict tolerance. Inferring whether either full-data ranking is calibrated requires independent physical injection posteriors. The locked test set remains sealed.

## Analytic baseline and compilation

The direct Gaussian path uses the prepared A-matched density and adds the frozen whitening Jacobian once. Across the three runs its maximum difference from zero-residual ODE is 5.33e-9 nat. Each timing has 120 complete direct calls across the same six observation/parameter combinations.

| Measurement | Local Mac CPU | Server CPU | Server A800 process |
| --- | ---: | ---: | ---: |
| Direct A-matched median | 3.58 ms | 12.93 ms | 16.85 ms |
| Affine score JIT compilation | 20.82 ms | 64.26 ms | 189.52 ms |
| Hybrid score JIT compilation | 61.88 ms | 215.87 ms | 633.46 ms |
| Affine synchronized resident score and trace median | 0.204 ms | 0.631 ms | 7.789 ms |
| Hybrid synchronized resident score and trace median | 0.266 ms | 1.206 ms | 8.395 ms |

The analytic A-matched implementation uses host NumPy, including in the GPU process. JIT lowering, compilation, synchronized resident execution, state transfer, output transfer and the measured host round trip are recorded as separate experiments. The GPU measurement reflects a shared device. Timings from separate measurements have different scheduling noise and should not be subtracted to assign a causal overhead. [Local CPU](local-cpu.json) · [Server CPU](server-cpu.json) · [A800](server-gpu.json)

The low-load observer sampled the device 12 times, five seconds apart. All observations were 98–99% utilized. It did not observe three consecutive samples at or below 10%, so low-load timing remains pending. [Load samples](idle-samples.csv) · [Window result](idle-status.txt)

The archived runs use the drivers [strict scans and rankings](../../../../../scripts/research/route-b/audit-tdcii-p5-parameter-ranking.py), [direct and JIT timing](../../../../../scripts/research/route-b/audit-tdcii-p5-final-timing.py) and [load observer](../../../../../scripts/research/route-b/watch-tdcii-p5-a800-load.sh). Use the parent report's frozen validation evidence as input. The ranking driver additionally uses the locally staged P3 finite-window cache and original fixture.
