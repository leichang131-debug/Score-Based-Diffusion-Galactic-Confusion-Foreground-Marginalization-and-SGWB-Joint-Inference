# Route A execution

[freeze-p2-1-pilot.py](freeze-p2-1-pilot.py) generates and verifies the [P2.1 launch manifest](../../../results/research/route-a/p2.1-pilot-configuration/README.md). It reads the pinned catalogue in bounded blocks and writes the deterministic selection to standard output.

Route A simulation, fit and plotting entry points belong here as they are implemented.

[run-p2-2-pilot.py](run-p2-2-pilot.py) runs the [P2.2 64-source one-day coherent-response comparison](../../../results/research/route-a/p2.2-64-source-day/README.md).

[run-p2-3-multiday.py](run-p2-3-multiday.py) runs the [P2.3 source scaling and four-day phase and orbit checks](../../../results/research/route-a/p2.3-256-source-multiday/README.md).

[run-p2-4-frequency-guard.py](run-p2-4-frequency-guard.py) performs the [nested guard and shared-mask test](../../../results/research/route-a/p2.4-frequency-guard/README.md).

[run-p2-5-paired.py](run-p2-5-paired.py) generates and verifies the [first paired G/P observations](../../../results/research/route-a/p2.5-paired-observations/README.md).

[run-p2-6-ensemble.py](run-p2-6-ensemble.py) runs the [P2.6 multi-realization foreground statistics and guard check](../../../results/research/route-a/p2.6-ensemble-validation/README.md).

[freeze-p2-7-handoff.py](freeze-p2-7-handoff.py) verifies and packages the [frozen P3 engineering observations and response tables](../../../results/research/route-a/p2.7-p3-handoff/README.md).

[verify-p3-1-matrix.py](verify-p3-1-matrix.py) verifies the [P3.1 matrix and frozen observation fingerprints](../../../results/research/route-a/p3.1-experiment-matrix/README.md).

[run-p3-2-smoke.py](run-p3-2-smoke.py) runs the [P3.2 G checkpoint/restart and fresh P sampling checks](../../../results/research/route-a/p3.2-sampling-smoke/README.md).

[build-p3-3-matched-control.py](build-p3-3-matched-control.py) rebuilds the source quadratures, validates and writes the [matched Gaussian observation and band covariance cache](../../../results/research/route-a/p3.3-matched-control/README.md).

[verify-p3-4-matched-likelihood.py](verify-p3-4-matched-likelihood.py) compares the E4/E5 likelihood with a direct source-sum reference and checks the [shared-day reduction and coordinate conventions](../../../results/research/route-a/p3.4-matched-likelihood/README.md).

[run-p3-5-diagnostic-fits.py](run-p3-5-diagnostic-fits.py) runs the five frozen fits and a second seed for both [same-observation comparisons](../../../results/research/route-a/p3.5-diagnostic-fits/README.md).

[run-p3-5-refinement.py](run-p3-5-refinement.py) reruns an unstable P3.5 fit and seed on the registered observation. [verify-p3-5-archives.py](verify-p3-5-archives.py) verifies the weighted archives and recomputes the final seed gate.

[run-p3-5-e3-stratified.py](run-p3-5-e3-stratified.py) runs one conditional E3 fit. [merge-p3-5-e3-stratified.py](merge-p3-5-e3-stratified.py) reconstructs the full E3 posterior using evidence weights and checks the original seed gate.

[run-p3-6-injections.py](run-p3-6-injections.py) generates the independent pairs and fits. [summarize-p3-6-injections.py](summarize-p3-6-injections.py) verifies their provenance and computes coverage. The P3.6 evidence also links the time-domain bridge and expanded-scale runners.

The [P3.6 follow-up](../../../results/research/route-a/p3.6-follow-up/README.md) provides the audit refits, exact prior recombination, nested source-convergence study and expanded injection replay commands.

[plot-p3-7-results.py](plot-p3-7-results.py) verifies and renders [A3–A5 and their source tables](../../../results/research/route-a/p3.7-results/README.md).

The [TDC II pilot acceptance](../../../results/research/route-a/p2-tdcii-pilot/README.md) documents the TDC II response, source-frame calibration and release checks. Its reported scope is distinct from the older Sangria-based P2 runs above.

[calibrate-tdcii-p2-controlled.py](calibrate-tdcii-p2-controlled.py) builds the [P2-TDCII.4 two-day calibrated source pool](../../../results/research/route-a/p2-tdcii-calibration/README.md) from the official full catalogue. It records the original-catalogue row IDs and band power normalization needed by the next convergence tests.

[verify-tdcii-p2-convergence.py](verify-tdcii-p2-convergence.py) runs the [P2-TDCII.5 time padding, carrier guard and source-count checks](../../../results/research/route-a/p2-tdcii-convergence/README.md) against the registered two-day TDC II pool.

[run-tdcii-p2-paired.py](run-tdcii-p2-paired.py) builds the [P2-TDCII.6 first controlled G/P pair](../../../results/research/route-a/p2-tdcii-paired/README.md) with shared non-foreground draws and a common TDC II source response. A distinct `--realization` selects a separate set of RNG streams.

[audit-tdcii-p2-validity-scope.py](audit-tdcii-p2-validity-scope.py) checks the [physical scope of the corrected pair](../../../results/research/route-a/p2-tdcii-validity-scope/README.md), including orbit snapshots, source detectability under noise perturbations and peak-frequency coverage.

[run-tdcii-p2-ensemble.py](run-tdcii-p2-ensemble.py) runs the [P2-TDCII.7 multi-pair statistical checks and official-product comparison](../../../results/research/route-a/p2-tdcii-ensemble/README.md).

[freeze-tdcii-p2-handoff.py](freeze-tdcii-p2-handoff.py) and [check-tdcii-p3-handoff.py](check-tdcii-p3-handoff.py) create and verify the [P2-TDCII.8 frozen P3 inputs](../../../results/research/route-a/p2-tdcii-handoff/README.md).

[freeze-tdcii-p3-matrix.py](freeze-tdcii-p3-matrix.py) verifies the [P3-TDCII.1 matrix and parameter domain](../../../results/research/route-a/p3-tdcii-experiment-matrix/README.md).

[run-tdcii-p3-sampling-smoke.py](run-tdcii-p3-sampling-smoke.py) runs E1 and E2, interrupts E1 after a written checkpoint, and verifies [recovery and sampler products](../../../results/research/route-a/p3-tdcii-sampling-smoke/README.md).

[build-tdcii-p3-band-cache.py](build-tdcii-p3-band-cache.py) reconstructs the fixed source-band blocks. [check-tdcii-p3-matched.py](check-tdcii-p3-matched.py) verifies their parameter-dependent use in E3/E4. [P3-TDCII.3 evidence](../../../results/research/route-a/p3-tdcii-matched/README.md)

[build-tdcii-p3-finite-window.py](build-tdcii-p3-finite-window.py) builds the correlated cache and [check-tdcii-p3-correlated.py](check-tdcii-p3-correlated.py) validates the three-mode finite-window comparison. [P3-TDCII.4 evidence](../../../results/research/route-a/p3-tdcii-correlated/README.md)

[audit-tdcii-p3-correlated-boundary.py](audit-tdcii-p3-correlated-boundary.py) independently checks the stabilized low-noise likelihood and full Gaussian whitening.

[build-tdcii-p3-higher-order.py](build-tdcii-p3-higher-order.py) computes fourth-moment convergence on the registered probes. [check-tdcii-p3-higher-order.py](check-tdcii-p3-higher-order.py) estimates Monte Carlo resolution and checks two official releases. [P3-TDCII.5 evidence](../../../results/research/route-a/p3-tdcii-higher-order/README.md)

[run-tdcii-p3-diagnostic-fit.py](run-tdcii-p3-diagnostic-fit.py) runs E1–E6. [check-tdcii-p3-diagnostic-fits.py](check-tdcii-p3-diagnostic-fits.py) verifies sampler products and [independent-injection comparisons](../../../results/research/route-a/p3-tdcii-diagnostic-fits/README.md).

[plot-tdcii-p3-results.py](plot-tdcii-p3-results.py) builds [A1–A5](../../../results/research/route-a/p3-tdcii-figures/README.md) from the pinned TDC II archives. [check-tdcii-p3-results.py](check-tdcii-p3-results.py) validates the figure and source-data readback.
