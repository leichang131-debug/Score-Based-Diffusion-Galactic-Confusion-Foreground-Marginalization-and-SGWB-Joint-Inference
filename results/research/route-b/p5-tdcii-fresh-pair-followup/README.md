# P5-TDCII.3 follow-up — Independent TDC II observation intake

**Accepted for the registered engineering pair.** The [original generation receipt](../p5-tdcii-fresh-pair/generation.json) still identifies the fresh Triangle realization. This follow-up audited the intake and replayed it on that same archive.

- The reader now validates both G/P members, the four ordered shared Fourier components, and both total-minus-components identities. It checks that subtracting P from G cancels the shared components. An invalid opposite-law member causes rejection even when the requested member is valid.
- The reader and `RouteBTarget.from_tdcii_paired` receive `expected_role` and `expected_seed_namespace` from the calling configuration. The smoke archive is rejected against each of the train, validation and locked-test identities.
- The matrix, observation, response fixture and cache fingerprints remain checked. Negative controls with valid archive hashes additionally test shifted timestamps, wrong source-pool identity, doubled FFT normalization, missing or nonfinite opposite-law data, failed closure and swapped component names.

[Verification and negative controls](verification.json) · [Readback and regression receipt](review.json)

The follow-up preserves the original G/P numerical results for all 12 DSM examples and all four normalized likelihood calls. The P4 historical interface replay agrees numerically with its archived output. Two independent intake processes produce byte-identical verification reports. The physical pair remains local. No new production cohort or training-derived whitening is created under this acceptance.

To replay intake, use the [P5.3 command](../p5-tdcii-fresh-pair/README.md#replay) with the current implementation and the original local run directory. A fresh output directory can hold a copy of the generation receipt and a link to the original observation.
