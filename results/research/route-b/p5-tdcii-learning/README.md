# P5-TDCII.5 — Known-answer training and residual structure selection

**Decision.** Select B-affine-VP for the next learned-likelihood qualification. It passed all 12 gated synthetic trials using three fresh training seeds. The 60-coordinate TDC II correlated probe is a capacity diagnostic. The physical training smoke uses the frozen two-day TDC II fit cohort and leaves the locked test unused.

| Recipe | Runs | Affine gates passed | What changed |
| --- | ---: | ---: | --- |
| Frozen P5.1 | 30 | 3/12 | B-small and B-affine, 20,000 DSM updates each, uniform VP time |
| Score-matching follow-up | 30 | 3/12 | Same base structures, variance-sensitive low-time sampling and analytic divergence objective |
| VP-envelope ablation | 15 | 10/12 | Same affine follow-up batches and optimizer, with explicit VP decay |
| VP-envelope confirmation | 15 | 12/12 | Three fresh training seeds, 100,000 updates, lower learning rate and longer EMA |

The P5.1 holdout and gates remain fixed across the four comparisons. The failed trials remain in the public evidence. The confirmation uses fresh training draws within the same synthetic family. Its analytical validation cases are the same registered holdout. It qualifies the candidate for P5.6.

[Physical nonlinear follow-up](../p5-tdcii-learning-followup/README.md) adds the third model to the paired physical comparison and records the updated candidate roster.

## Model and objective

For affine raw head coefficients M and b, the VP-envelope model returns
`delta = -alpha(t)^2 M x + alpha(t) b` with data divergence
`-alpha(t)^2 trace(M)`. The coefficients retain the same sparse local edge support and parameter count. This scaling follows the terminal decay order of Gaussian covariance and mean departures under VP diffusion.

The follow-up objective is the residual form of score matching. Per coordinate it averages one half the squared residual, the inner product with the Gaussian reference score, and the residual divergence. Terms independent of the model are omitted. It uses perturbed target samples, the analytic reference score and the model's analytic divergence. The exact target score is used for evaluation. Sampling places 80% of updates before VP time 0.25 to improve coverage of the low-noise part of the path. This objective uses the same conditional score target as DSM. Its loss scale and sign differ from DSM.

The unrestricted score-matching follow-up improves several low-noise score errors while worsening integrated likelihood errors. The VP envelope directly constrains the high-noise tail. The ablation shares each training batch with the unrestricted affine follow-up. Adding a global branch or a nonlinear branch is a later capacity experiment if justified by physical held-out performance.

## Confirmation and physical smoke

| Synthetic control | Worst across the three confirmation seeds | Frozen gate |
| --- | --- | --- |
| Block null | Absolute low-time score RMSE 0.01202 | 0.05 |
| Mean shift | Relative score 0.06576, pair log-ratio RMSE 0.02939 | 0.25 and 0.20249 |
| Position-dependent diagonal | Relative score 0.10533, pair log-ratio RMSE 0.04693 | 0.25 and 0.06317 |
| Local off-diagonal | Relative score 0.12476, pair log-ratio RMSE 0.14732 | 0.25 and 0.19100 |
| 60-coordinate TDC II probe | Relative score 0.08977 | diagnostic at a fixed condition |

The physical smoke trained 1,000 updates on the 64 independent P training members using the P5.4 whitening. On the 16 validation pairs the change in residual score-matching objective relative to zero correction is approximately −0.00435 on G and −0.00434 on P. The paired P-minus-G mean is 1.63e−5 with MCSE 2.46e−5. This is descriptive evidence for the trained score on this pilot. The learned likelihood accuracy, inference cost and posterior calibration are separate P5.6–P5.8 gates.

[Selection JSON](selection.json) · [All run metrics](scores.csv) · [Physical pilot](physical-smoke.json) · [Physical smoke EMA](physical-smoke-ema.npz)

Detailed per-seed training loss, held-out scores, traces, likelihood ratios, NFE and archive hashes are in [baseline](baseline.json), [score matching](score-matching.json), [VP ablation](vp.json) and [VP confirmation](vp-confirmation.json). The baseline and confirmation terminal EMA archives are under `ema/`. Per-step training checkpoints remain in ignored run directories.

## Replay

Use the frozen P5.1 known answers and the primary P5.4 fit archives on the local host. The four known-answer recipes are the default plus [score matching](../../../../configs/research/route-b/tdcii-p5-learning-followup.json), [VP envelope](../../../../configs/research/route-b/tdcii-p5-vp-affine.json) and [confirmation](../../../../configs/research/route-b/tdcii-p5-vp-affine-confirmation.json). The report compares per-update-block losses, paired RNG streams and all held-out metrics in separate processes.

```sh
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=environments/taiji-sgwb-time-domain/.venv/bin/python
driver=scripts/research/route-b/train-tdcii-p5-known-answers.py
scratch=$(mktemp -d)
"$py" "$driver" --run-dir "$scratch/baseline"
"$py" "$driver" --run-dir "$scratch/score-matching" --followup configs/research/route-b/tdcii-p5-learning-followup.json
"$py" "$driver" --run-dir "$scratch/vp" --followup configs/research/route-b/tdcii-p5-vp-affine.json
"$py" "$driver" --run-dir "$scratch/vp-confirmation" --followup configs/research/route-b/tdcii-p5-vp-affine-confirmation.json
"$py" scripts/research/route-b/train-tdcii-p5-physical-smoke.py \
  --cohort runs/route-b/tdcii-p5-cohort-64-16 --run-dir "$scratch/physical"
"$py" scripts/research/route-b/summarize-tdcii-p5-learning.py \
  --run-root runs/route-b --replay-root "$scratch" --output "$scratch/summary"
```

The learned VP affine export records its schedule and retains the versioned whitening and edge identities. The P5.2 regressions and the selected checkpoint/EMA reload were rechecked on CPU. [Regression receipt](regression.json)
