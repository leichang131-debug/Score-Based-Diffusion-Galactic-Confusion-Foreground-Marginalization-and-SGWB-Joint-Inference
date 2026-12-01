# Shared configuration

[parameters.json](parameters.json) defines the original ten-parameter model for both routes. Rows are ordered exactly as the upstream likelihood expects. Bounds and injection values use upstream code coordinates. `paper_value_per_code_unit` scales the two instrument amplitudes into SI. The remaining coordinates retain their paper logarithms or indices. The exact injection is taken from the Figure 8 campaign. [P1.2 verification](../../../results/research/shared/p1.2-ten-parameter-contract/README.md)

[observation.json](observation.json) fixes the three Figure 8 observation conventions and the `fit_081` time-domain pipeline. [P1.3 verification](../../../results/research/shared/p1.3-observation-contract/README.md)

[catalogue.json](catalogue.json) pins the Sangria detached-binary source table, units, waveform and pilot policies. [P1.4 verification](../../../results/research/shared/p1.4-dwd-catalogue/README.md)

[foreground-reweighting.json](foreground-reweighting.json) fixes the source-frame pilot bands and diagnostics for [P1.5](../../../results/research/shared/p1.5-foreground-reweighting/README.md).

Simulation seeds and locked test-set definitions belong here as their contracts are finalized.

[gaussian-baseline-check.json](gaussian-baseline-check.json) records the [P1.6 numerical comparison points and tolerances](../../../results/research/shared/p1.6-gaussian-baseline/README.md).

- [TDC II P1 three-configuration and input-path contract](tdcii-p1-input-contract.json)

- [TDC II source catalogue and relative phase-epoch contract](tdcii-gb-catalogue.json)

- [TDC II detector, orbit and TDI contract](tdcii-detector-contract.json)

- [TDC II observation windows and frequency masks](tdcii-observation-windows.json)

- [TDC II three-configuration likelihood smoke settings](tdcii-p1-likelihood-smoke.json)

- [TDC II P2 controlled-pilot handoff](tdcii-p2-handoff.json)
