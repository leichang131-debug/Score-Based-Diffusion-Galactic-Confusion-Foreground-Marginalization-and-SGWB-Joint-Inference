# Route B P5 interface preflight

The four-day `fit_081` observation, whitening, training, likelihood and baseline MH interfaces are connected. This preflight uses seven freshly generated physical observation pairs and short synthetic controls. The physical learner, proxy acceleration and the four-chain science run have separate P5 acceptance gates. The [active v1.2 plan](../../../../docs/research-plan/route-ab/README.md) calls for a TDC II input and generator audit before registration of the formal 64/16 physical cohort. The Sangria replay here remains engineering evidence.

[Configuration](../../../../configs/research/route-b/p5-preflight.json) · [Data builder](../../../../scripts/research/route-b/prepare-p5-observations.py) · [Verifier](../../../../scripts/research/route-b/verify-p5-preflight.py) · [P4 handoff](../p4.7-b2-handoff/P5-interface.md)

| Interface | Acceptance |
| --- | --- |
| Physical data and splits | Four train, two validation and one interface-only locked pair replay with identical archive hashes. Each pair has disjoint registered random streams. Locked labels live in the evaluation-only index and the training-facing reader rejects requests for them. |
| Fixed scaling | Shared, frequency and day/frequency transforms fit the four training P members and replay exactly. All three recover the exact density under nonzero-center changes. A four-day physical sample yields a finite DSM example and its inferred time-zero reference density agrees with A-matched. |
| Conditional model and export | The JAX model uses ten network coordinates, VP time, local projections and fixed global basis directions with condition-dependent weights. Its analytic trace matches autodiff on a small state. An EMA export can be bound to the corrected likelihood and used by a short MH chain. |
| Restart and failure handling | The training restart reproduces optimizer state, EMA, weights, RNG and losses. The baseline MH restart reproduces transitions, rejections and RNG, and keeps target versus full-likelihood calls distinct. An in-prior covariance failure propagates separately from a support rejection. |
| Analytic non-Gaussian control | A two-component conditional Gaussian mixture checks the trace, exact-terminal ODE density and a parameter-grid posterior. This control uses its analytic field. Training on the mixture and held-out density calibration are P5 tasks. |

## API and data boundaries

1. Use `read_manifest` and `load_member` from [route_b_dataset.py](../../../../src/sgwb_diffusion/data/route_b_dataset.py). Archive and label paths are relative to the generated manifest. Keep the evaluation-only index out of training and inference runs. The split rule is by complete observation pair. The smoke IDs start at 900000, separate from the pilot IDs.
2. Use [FixedWhitening](../../../../src/sgwb_diffusion/data/route_b_whitening.py) to load the frozen affine map and transform packed observations. The archive contains its block mode, matrix and center via their shapes, and the expected observation dimensions. Use the generated receipt to identify the exact training observations and transform hash. The shrinkage value is an engineering starting point. Select the production transform after comparing conditioning on the intended cohort.
3. Use [ConditionalResidual](../../../../src/sgwb_diffusion/models/conditional_residual.py) with the model axes `[day, frequency, 6]`. Enable JAX float64 for reference verification. Call `prepare_dsm_example` and stack examples before calling the [DSM update](../../../../src/sgwb_diffusion/models/residual_training.py). Record model, optimizer, split, schedule and whitening identity in every checkpoint. Use `load_inference` to load the frozen EMA state. Bind a candidate to the loaded model, optionally with a shared compiled evaluator.
4. Use [RouteBTarget](../../../../src/sgwb_diffusion/inference/route_b_target.py) to share the reference construction between training and likelihood. Provide the A-matched covariance callback and an explicit normalized terminal density. It returns the full likelihood and diagnostics, and adds the uniform prior once through `log_posterior`. Pass that callable to [ChainState](../../../../src/sgwb_diffusion/inference/checkpoint_mh.py) to exercise complete-likelihood MH and recovery. Formal learned-score terminal validation and proxy correction follow the P5 sequence.

## Replay

From the repository root, use the pinned CPU environment and the verified P3.3 per-source quadratures. The quadratures are an ignored run artifact and can be regenerated using the [P3.3 instructions](../../route-a/p3.3-matched-control/README.md).

```sh
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python_bin=environments/taiji-sgwb-time-domain/.venv/bin/python
quadratures=runs/route-a/p3.3-matched-control-accepted/source-quadratures.npz
first=runs/route-b/p5-preflight-smoke-replay-a
second=runs/route-b/p5-preflight-smoke-replay-b
for out in "$first" "$second"; do
  "$python_bin" scripts/research/route-b/prepare-p5-observations.py \
    --source-quadratures "$quadratures" --output "$out" --smoke
done
"$python_bin" scripts/research/route-b/verify-p5-preflight.py \
  --observations "$first/manifest.json" --observations-replay "$second/manifest.json" \
  --source-quadratures "$quadratures" --output runs/route-b/p5-preflight-check-replay
```

The same data command supports the planned 64/16 four-day pilot when the cohort is registered. Omit `--smoke` and supply the registered positive `--locked-count`. Neither that cohort nor a production-scale learned model is part of this evidence.

[Verification results](verification.json) · [Archived smoke manifest and hashes](smoke-manifest.json)
