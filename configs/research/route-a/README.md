# Route A configuration

## Active TDC II

The [v1.9.1 plan](../../../docs/research-plan/route-ab/README.md) retains the [five diagnostic bin positions](tdcii-p2-ensemble.json) and the [395-bin two-day grid](../../../results/research/shared/p1-tdcii-observation-windows/README.md). Match the retained coordinates before comparing Route A and Route B.

[tdcii-p3-results.json](tdcii-p3-results.json) freezes the A1–A5 observation, plot grid and posterior rendering options.

[tdcii-p3-diagnostic-fits.json](tdcii-p3-diagnostic-fits.json) registers the E1–E6 sampler budget and independent realization choices. [tdcii-p3-diagnostic-refinement.json](tdcii-p3-diagnostic-refinement.json) defines the targeted refits.

[tdcii-p3-higher-order.json](tdcii-p3-higher-order.json) registers the fourth-moment convergence layers, bootstrap and released-data windows.

[tdcii-p3-correlated.json](tdcii-p3-correlated.json) freezes the common P2 probe coordinates and the E5/E6 finite-window comparison settings.

[tdcii-p3-matched.json](tdcii-p3-matched.json) records the pilot geometry, tolerances and off-anchor validation budget for the [TDC II matched likelihood](../../../results/research/route-a/p3-tdcii-matched/README.md).

[tdcii-p3-sampling-smoke.json](tdcii-p3-sampling-smoke.json) fixes the short A-original sampling settings, checkpoint cadence and numerical acceptance. [P3-TDCII.2 evidence](../../../results/research/route-a/p3-tdcii-sampling-smoke/README.md)

[tdcii-p3-experiment-matrix.json](tdcii-p3-experiment-matrix.json) registers the six comparisons, shared prior and observation selections. [P3-TDCII.1 acceptance](../../../results/research/route-a/p3-tdcii-experiment-matrix/README.md)

## Historical Sangria configuration

[p2.1-equal-arm-pilot.json](p2.1-equal-arm-pilot.json) defines the first equal-arm population pilot and the nested source selection. It references the [shared configuration](../shared/README.md) for parameters, observation and catalogue conventions. [Frozen pilot evidence](../../../results/research/route-a/p2.1-pilot-configuration/README.md)

[p2.4-frequency-guard.json](p2.4-frequency-guard.json) defines the nested source guards, spectral regions and acceptance tolerance. [Provisional pilot mask and verification](../../../results/research/route-a/p2.4-frequency-guard/README.md)

[p2.5-paired-observations.json](p2.5-paired-observations.json) fixes the first shared-component G/P run, root seed and guard size. [Paired verification](../../../results/research/route-a/p2.5-paired-observations/README.md)

[p2.6-ensemble-validation.json](p2.6-ensemble-validation.json) fixes the parameter cases, independent population and Gaussian seeds, and guard and moment thresholds. [Ensemble evidence](../../../results/research/route-a/p2.6-ensemble-validation/README.md)

[p2.7-p3-handoff.json](p2.7-p3-handoff.json) fixes the accepted G/P likelihood smoke-check scope and registers the next covariance-matched observation control. [P3 input package](../../../results/research/route-a/p2.7-p3-handoff/README.md)

[p3.1-experiment-matrix.json](p3.1-experiment-matrix.json) freezes the five ten-parameter fits, observation IDs, input hashes and the matched-control recipe. [P3.1 acceptance](../../../results/research/route-a/p3.1-experiment-matrix/README.md)

[p3.2-sampling-smoke.json](p3.2-sampling-smoke.json) records the short Bilby/Dynesty settings and checkpoint policy. [P3.2 acceptance](../../../results/research/route-a/p3.2-sampling-smoke/README.md)

[p3.3-matched-control.json](p3.3-matched-control.json) pins matched-control dependencies and numerical tolerances. The observation recipe uses the P3.1 matrix. [P3.3 verification](../../../results/research/route-a/p3.3-matched-control/README.md)

[p3.4-matched-likelihood.json](p3.4-matched-likelihood.json) pins the matched-likelihood verification inputs, tolerances and stress design. [Evidence and fit interface](../../../results/research/route-a/p3.4-matched-likelihood/README.md)

[p3.5-diagnostic-fits.json](p3.5-diagnostic-fits.json) fixes the common diagnostic sampler settings and repeat-seed acceptance criteria. [P3.5 evidence](../../../results/research/route-a/p3.5-diagnostic-fits/README.md)

[p3.5-diagnostic-refinement.json](p3.5-diagnostic-refinement.json) specifies the larger live set and mixed proposals for the first-pass seed failures in E2 and E3.

[p3.5-e3-stratified.json](p3.5-e3-stratified.json) fixes the E3 prior partition and conditional sampler settings. [E3 follow-up evidence](../../../results/research/route-a/p3.5-e3-stratified/README.md)

[p3.6-independent-injections.json](p3.6-independent-injections.json) fixes the independent injection streams, coverage cohorts, sampling audits and expanded scale trial. [P3.6 evidence](../../../results/research/route-a/p3.6-independent-injections/README.md)

[p3.6-follow-up.json](p3.6-follow-up.json) fixes the eight higher-budget fits, source-convergence ladder and expanded trial. [p3.6-fixed00-partition.json](p3.6-fixed00-partition.json) fixes the extra prior partition for the borderline audit.

[p3.7-results.json](p3.7-results.json) fixes the paired plots, source samples, frequency grid and prior band for [A3–A5](../../../results/research/route-a/p3.7-results/README.md).
