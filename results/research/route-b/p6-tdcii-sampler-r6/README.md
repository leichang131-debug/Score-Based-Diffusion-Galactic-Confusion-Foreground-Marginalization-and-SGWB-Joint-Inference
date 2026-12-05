# P6.5 R6 serial posterior efficiency

**Audit decision: qualified.** Final budget: 12,288 transitions per chain. The comparison fixes the R1 two-day equal-arm TDC II P target, the R4 local/global proposal, and the R5 seed-specific starts, RNG streams and discarded initial 256 steps. It measures efficiency on one development observation. Repeated RNG streams allow a direct replay check.

The earlier launch lacked the separately installed ArviZ module on the worker import path. It was stopped during its first cell and excluded from the timing; all timed jobs started fresh after the import preflight passed.

The worker processes ran one at a time on the same local macOS ARM CPU, with CPU JAX, float64 and one thread requested for the supported BLAS runtimes. Seed A runs direct first; seed B runs delayed first. Other system activity is outside the serial runner's control.

| Seed / method | Process s | Rhat max | Bulk ESS min | Tail ESS min | Region ESS min | Full / screen calls | Bulk / tail / region ESS per hour | First passing prefix | R5 draws/actions identical |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| seed_a/direct_mh | 1184.2 | 1.0063 | 1092.1714 | 582.5793 | 1465.1953 | 49,156 / 0 | 3320.1 / 1771.0 / 4454.1 | 8,192 (777.5 s) | True |
| seed_a/delayed_acceptance_mh | 1166.6 | 1.0051 | 745.8660 | 210.6069 | 2454.3214 | 26,893 / 49,156 | 2301.6 / 649.9 / 7573.7 | 12,288 (1165.4 s) | True |
| seed_b/delayed_acceptance_mh | 1139.6 | 1.0053 | 1101.8984 | 426.7167 | 1256.0490 | 26,218 / 49,156 | 3480.8 / 1348.0 / 3967.8 | 4,096 (374.3 s) | True |
| seed_b/direct_mh | 1289.6 | 1.0036 | 1408.6362 | 550.9094 | 1626.0268 | 49,156 / 0 | 3932.2 / 1537.9 / 4539.1 | 8,192 (860.3 s) | True |

Process wall time is measured from fresh worker spawn through report output. Initial likelihood/compilation, checkpoint writes, and final diagnostics are logged; shared prior proposal fitting is reused and not charged to either method. Prefix times measure from worker entry through the indicated checkpoint and exclude subsequent offline diagnosis. The first passing prefix is an offline comparison at the registered checkpoints, not an online stopping rule.

- seed_a: delayed/direct wall time 0.985; full-call reduction 45.3%; bulk/tail/region ESS-hour ratios 0.693/0.367/1.700.
- seed_b: delayed/direct wall time 0.884; full-call reduction 46.7%; bulk/tail/region ESS-hour ratios 0.885/0.877/0.874.

For the current two-day P target on this CPU, select direct MH as the default for the next independent-observation pilot. It has higher minimum bulk and tail ESS/hour in both seeds. Delayed acceptance reaches the first passing prefix earlier in seed B and is retained as a qualified alternative. The two seed comparisons are descriptive. Additional observations, PN, and longer windows require their own validation.

## Reproduce

Use the locked Full-Covariance environment, its P6 diagnostics overlay and the original fixture. The summary can also be regenerated directly from this archive with the audit script.

~~~sh
export PYTHONPATH="src:runs/research/route-b/p6-tdcii/p6.5/diagnostics-site"
python scripts/research/route-b/run-tdcii-p6-efficiency.py serial runs/p6-r6-reproduction
python scripts/research/route-b/audit-tdcii-p6-efficiency.py runs/p6-r6-reproduction --budget 12288
~~~

The serial runner performs the R5 convergence audit on completion. If the first-stage audit requests a paired extension, repeat the same serial command with --extend before summarizing 24,576 steps.
