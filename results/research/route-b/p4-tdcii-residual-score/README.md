# P4-TDCII.3 — Residual score interface and divergence

Passed on the two-day equal-arm TDC II pilot. The verifier prepares the frozen A-matched reference through `RouteBTarget.from_tdcii` and composes its score with `CorrectedScore`. Each residual returns a score with the unbatched input shape and one scalar divergence summed over all coordinates. [P4-TDCII.2 VP reference](../p4-tdcii-vp-reference/README.md)

## Controls and results

| Control | Coverage | Maximum error |
| --- | ---: | ---: |
| Zero residual | 3,360 TDC II states across the 40 registered candidates, four observations, three affine modes and seven VP times | Exact score and divergence equality |
| Frozen nonzero-mean correlated Gaussian | 14 evaluations in 12 dimensions, with the gradient and Hessian trace of the log-density ratio verified by float64 autodiff | Score `1.45e-15`, divergence `2.45e-15` absolute |
| Finite-window Gaussian versus projected A-matched | 28 evaluations using the same 60 probe coordinates and a common fixed affine transform | Score `2.16e-14`, divergence `4.27e-14` absolute |
| Small nonlinear control | Three 24-dimensional states with a dense autodiff trace and a centered finite-difference trace | Dense autodiff divergence error `5.33e-15`, finite-difference divergence error `1.05e-10` absolute |
| Full-grid nonlinear control | 144 states of 4,740 coordinates, including joint zero ACC/OMS and a sound-wave stress candidate | Score `8.89e-16`, divergence `3.19e-12` absolute |

The nonlinear field uses sparse connections between adjacent channels, frequencies and days, plus two global modes. The full-grid trace oracle uses 24 coordinate colors for Hessian-vector products of the local terms and two orthonormal global-mode contractions. This computes the complete trace without building a dense 4,740-by-4,740 Jacobian. On the small grid the same oracle agrees with the full dense autodiff trace. Deleting a registered edge for each of the three coupling types changes the corresponding directional derivative by 0.0901 to 0.1369 on the full grid. The unchanged field passed the centered finite-difference derivative checks.

The actual likelihood entry point rejected wrong score shape, nonscalar divergence, nonfinite score and nonfinite divergence on the first RHS call, preserving their failure statuses. Both residual verification runs and the replayed P4.2 report and CSV matched their recorded bytes. [Detailed checks and failure statuses](verification.json) · [Replay hashes](replay.json)

The 60-coordinate Gaussian comparison stays within that probe's measurement space. The nonlinear field is a deterministic trace control. Its probability-flow density and the behavior of learned weights have separate P4.4 and later acceptance gates.

## Replay

Use the P2.8 engineering archive from the repository root and choose a new output directory.

```sh
export PYTHONWARNINGS=error JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python_bin=environments/taiji-sgwb-time-domain/.venv/bin/python
fixture=runs/route-a/tdcii-p2-handoff/p3-engineering-inputs.npz
"$python_bin" scripts/research/route-b/verify-tdcii-p4-residual-score.py \
  --fixture "$fixture" --output runs/route-b/tdcii-p4-3-new-replay
```

[Frozen configuration](../../../../configs/research/route-b/tdcii-p4-residual-score.json) · [Residual interface](../../../../src/sgwb_diffusion/models/residual_score.py) · [Score composition](../../../../src/sgwb_diffusion/likelihoods/residual_reference.py)
