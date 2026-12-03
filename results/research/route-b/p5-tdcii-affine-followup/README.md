# P5-TDCII.2 follow-up — Training and export audit

**Accepted.** This follow-up verifies the versioned B-affine training and EMA inference path, from DSM updates to a loaded model bound to the actual TDC II whitening. It supplements the [original P5.2 implementation and restart evidence](../p5-tdcii-affine/README.md).

| Audit item | Correction and acceptance |
| --- | --- |
| Training-state save | An initialized or restored affine state carries its checkpoint requirement across updates. Saving it without the model and PCG64 stream now fails before writing a file. The legacy B-small format still round-trips. |
| Float64 execution | Initialization and binding reject disabled JAX x64. Coefficient evaluation also checks the runtime precision setting. |
| Actual whitening | `FixedWhitening.fingerprint` covers the grid, matrix shape and values, and center. `load_inference(path, identity, whitening=transform)` verifies the actual transform against the export. A same-shape transform with a different center is rejected. |
| Full-grid deployed interface | One E3 DSM update at 4,740 coordinates produces a checkpointable 625,700-parameter EMA. Exported weights, score and trace match exactly after load. The reloaded EMA runs through `RouteBTarget` with log R = 0.0216629249 in 26 RHS calls. This is a one-update interface result. |
| Recovery and compatibility | Fresh-process step 5 → 12 continuation still matches the uninterrupted state and batch receipts byte for byte. The prior archived schema-2 checkpoint and EMA load with the original recorded identity. P4 interface numerics match the archived report. |

For new runs, set `identity["whitening_sha256"] = transform.fingerprint` and pass the same applied transform to the export loader. Preserve the affine-state flag by updating the initialized state with `dataclasses.replace`. Use `TrainingState.save(path, identity, model=model, data_rng=rng)` for the affine training checkpoint. Earlier exports with an opaque whitening hash can still be read via the legacy identity-only call.

[Verification and negative controls](verification.json) · [Replay and regression fingerprints](replay.json)

Reproduce with the [original P5.2 replay command](../p5-tdcii-affine/README.md#reproduce) using the current implementation. The full-grid export and training smoke files are rebuilt in the selected run directory. Reports and hashes are tracked. The official engineering fixture stays the same. Independent physical cohort preparation and full learning runs are subsequent P5 tasks.
