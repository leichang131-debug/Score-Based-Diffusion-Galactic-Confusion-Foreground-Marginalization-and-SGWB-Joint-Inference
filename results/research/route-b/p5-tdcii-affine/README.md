# P5-TDCII.2 — Sparse affine residual and checkpoint acceptance

**Passed for the registered engineering scope.** The implementation follows the [P5.1 revision 2 matrix](../p5-tdcii-experiment-matrix/README.md). It shares the existing JAX DSM update and candidate-bound probability-flow interfaces.

[Training and full-grid export follow-up](../p5-tdcii-affine-followup/README.md) records the later runtime and checkpoint checks. This directory records the original P5.2 acceptance.

## Implementation

[ConditionalAffineResidual](../../../../src/sgwb_diffusion/models/conditional_affine.py) uses ten normalized physical parameters, VP time, its sine feature and an intercept. A width-32 hidden layer feeds independent diagonal, bias and unordered-edge coefficients. The sparse operator contains diagonal entries, adjacent day and frequency edges, and real/imaginary edges within each XYZ channel. The residual is `-M x + b` and the state divergence is `-trace(M)`. A coupling contributes to both endpoints of its unordered edge. Zero output coefficients yield an exact zero initial residual. The full grid has 4,740 coordinates, 9,468 edges and 625,700 trainable scalars. Its evaluation uses sparse scatter updates without a dense square precision matrix.

[Checkpoint and export](../../../../src/sgwb_diffusion/models/residual_training.py) use version 2 for B-affine. Call `TrainingState.save(path, identity, model=model, data_rng=rng)` and restore through `TrainingState.load` with the same keywords. The training archive stores step, weights, EMA, both Adam moments, JAX key and full PCG64 state. Identity binds the run, input/split and optimizer configuration when their hashes are recorded in the caller's configuration. The affine model descriptor verifies feature layout, the canonical edge-map hash, conditioning and the supplied configuration and whitening fingerprints. Inference exports the EMA. Version 1 B-small inference and historical training archives retain the existing loading path.

The weak-field probability-flow control exposed an initial-step probe past the VP interval in the local SciPy integrator. The RHS now caps that solver probe at the upper VP boundary. The requested integration interval is unchanged. The revalidation SHA flag in the P4 flow verifier explicitly selects this implementation while the default retains historical fingerprints.

## Acceptance evidence

| Check | Result |
| --- | --- |
| Sparse field against P5.1 | 2,912 score evaluations. For the four realizable toy cases, the largest component error is 5.56e−16. The 60-coordinate control uses the exact precision projected onto the registered edges and separately reports the omitted precision coefficient. |
| Trace and symmetry | 91 independent JAX Jacobian/trace checks, maximum trace discrepancy 2.14e−14 against the 1e−11 gate. The exact supported projected precisions stay positive on the audited controls. |
| Restart and EMA | Save at update 5, exit, and restore in a separate process to update 12. Batches, losses, weights, EMA, moments and random state match the uninterrupted run exactly. The EMA export reproduces the field and evaluates through the likelihood adapter. |
| Archive rejection | Wrong identity, wrong model width, missing PCG64 stream, corrupt edge hash, nonfinite weights and invalid PCG64 state are rejected. A failed RNG restore leaves the caller's stream intact. |
| Route B likelihood and DSM | The nonzero 12-coordinate flow agrees with a matrix-exponential density oracle to 6.61e−13. The real E3 interface at zero initialization returns log R within 9.10e−13 of zero. Its 4,740-coordinate DSM input and one finite update pass. |
| Regression and replay | A clean rerun reproduces the P5.2 artifacts byte for byte. The P4 shared-reference results and numerical flow records match the archived results, including the two P4 flow CSV hashes. |

[Verification report](verification.json) · [Replay and P4 regression receipts](replay.json) · [Step 5 checkpoint](step-5-checkpoint.npz) · [Resumed step 12 checkpoint](step-12-checkpoint.npz) · [Step 12 EMA export](step-12-ema.npz)

These checkpoints use the synthetic local off-diagonal control. The P5.1 registered training budget, independent physical cohorts, learned-likelihood calibration and A800 measurements are separate P5 work.

## Reproduce

Run from the repository root with the regular P4 environment and its original engineering fixture.

```sh
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=environments/taiji-sgwb-time-domain/.venv/bin/python
out=$(mktemp -d)
fixture=runs/route-a/tdcii-p2-handoff/p3-engineering-inputs.npz
"$py" scripts/research/route-b/verify-tdcii-p5-affine.py --run-dir "$out/affine"
"$py" scripts/research/route-b/verify-tdcii-p4-interface.py --fixture "$fixture" --output "$out/interface.json"
flow_sha=$(shasum -a 256 src/sgwb_diffusion/likelihoods/probability_flow.py | cut -d ' ' -f 1)
"$py" scripts/research/route-b/verify-tdcii-p4-probability-flow.py \
  --fixture "$fixture" --output "$out/flow" --revalidate-flow-sha256 "$flow_sha"
```
