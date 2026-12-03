# P5-TDCII.5 follow-up — Nonlinear physical comparison

This follow-up completes the three-way physical comparison on the [frozen TDC II fit cohort](../p5-tdcii-cohort/README.md). It uses A-matched, the known-answer-qualified B-affine-VP and an exploratory hybrid with the same affine operator plus a B-small nonlinear branch. The hybrid scales the extra field and its analytic divergence by alpha squared. Its initialization preserves the affine weights and the zero initial correction.

[Physical ablation protocol](../../../../configs/research/route-b/tdcii-p5-physical-nonlinear-ablation.json) · [Known-answer follow-up protocol](../../../../configs/research/route-b/tdcii-p5-hybrid-known-confirmation.json)

## Physical validation

The two learned models use the same 64 training P members, whitening, affine initialization, PCG64 batches, optimizer and 1,000 updates. Their validation uses each of the 16 G/P pairs with matched VP times and artificial noise. A-matched has zero residual score-matching objective by construction. Negative differences favor the hybrid on this objective.

| Validation contrast | Mean | Paired 95% interval |
| --- | ---: | ---: |
| Hybrid minus affine on G | -0.00279912 | [-0.00299682, -0.00260142] |
| Hybrid minus affine on P | -0.00279398 | [-0.00298370, -0.00260426] |
| Difference of the two gains, P minus G | 0.00000514 | [-0.00003653, 0.00004681] |

The interval unit is one whole paired realization. Similar gains on G and P leave the specific contribution from high-order foreground structure unresolved. The scores measure the physical pilot objective. P5.6 is responsible for calibrated likelihood differences. No locked observations enter this comparison.

## Acceptance and handoff

The affine rerun reproduces the original training losses and all validation values. In the hybrid, the analytic trace agrees with independent autodiff to 4.45e-16. Its archived EMA and checkpoint both reload against the frozen whitening, and the checkpoint reproduces the exported EMA weights. The fitted hybrid adds 1,076 trainable parameters.

An independent physical rerun reproduces the metrics and hybrid EMA byte for byte. On the known answers, the hybrid passes all 12 gates across the four analytic cases and three seeds at 100,000 updates per run. The fifth case contributes three capacity diagnostics. All 15 trials use the same sampled training streams as the prior VP-affine confirmation. P5.6 receives B-affine-VP as the primary model and the hybrid as a secondary candidate for likelihood calibration. The existing P5.2 affine numerical and serialization controls also pass on rerun.

[Physical metrics and paired contrasts](physical-ablation.json) · [Hybrid physical smoke EMA](physical-hybrid-ema.npz) · [Known-answer records](hybrid-known-answers.json) · [Acceptance and selection](selection.json)

## Replay

Use the same local 64/16 TDC II fit cohort. The ablation compares both sets of learned weights against zero residual and preserves the original affine model as a reference.

```sh
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=environments/taiji-sgwb-time-domain/.venv/bin/python
scratch=$(mktemp -d)
"$py" scripts/research/route-b/audit-tdcii-p5-physical-ablation.py \
  --cohort runs/route-b/tdcii-p5-cohort-64-16 --run-dir "$scratch/physical"
"$py" scripts/research/route-b/train-tdcii-p5-known-answers.py \
  --run-dir "$scratch/known" --followup configs/research/route-b/tdcii-p5-hybrid-known-confirmation.json
```
