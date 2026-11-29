# Route A P1.2 — Ten-parameter contract

**Passed.** The shared configuration fixes the field order, paper symbols and units, uniform prior bounds, and exact Figure 8 injection. Both routes can use its coordinate conversions. [Configuration](../../../../configs/research/shared/parameters.json) · [Verification report](verification.json)

The validation matched the pinned Figure 8 generation driver, the upstream likelihood order and prior bounds, and all three author HDF5 files and fresh production HDF5/Bilby results. The exact campaign values of `log_A1` and `log_A2` are `-15.40` and `-6.32`. The generic upstream helper computes these logarithms from rounded linear amplitudes, as quoted in the archived v1.1 plan. Use the campaign values for benchmark reproduction. The verifier records both differences. Bilby's initialization uses the third entry in `para_range`; the uniform prior uses the first two entries.

The conversions map code noise amplitudes `3` and `8` to \(N_{\rm acc}=3\times10^{-15}\,\mathrm{m\,s^{-2}/\sqrt{Hz}}\) and \(\delta x=8\times10^{-12}\,\mathrm{m/\sqrt{Hz}}\). The other eight coordinates retain the paper's logarithms or indices. Both prior endpoints, the midpoint and the injection were checked in code, paper and network coordinates. The largest code-to-network-to-code residual was \(4.44\times10^{-16}\).

For ACC and OMS separately, an isolated covariance test used a response bin at 0.06 Hz from the archived `fit_081` transfer tables and the pinned upstream likelihood in float64 on CPU. The absolute baseline likelihood agreed with an independent scaled Cholesky calculation. Doubling either amplitude gave a power ratio of four to floating-point precision. This test verifies the instrument-amplitude convention. The full observation likelihood comparison is P1.6.

With the existing reproduction environment and the author archive unpacked, run from the repository root.

```sh
JAX_PLATFORMS=cpu environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/shared/verify-parameter-contract.py
```
