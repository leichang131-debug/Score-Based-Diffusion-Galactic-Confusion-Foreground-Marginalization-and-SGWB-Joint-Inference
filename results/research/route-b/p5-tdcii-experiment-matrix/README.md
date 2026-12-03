# P5-TDCII.1 — Frozen learning experiment matrix

**Accepted for implementation and known-answer training.** This matrix follows the v1.3 plan and freezes the two-day equal-arm TDC II scope, ten-parameter order and local uniform prior, XYZ data layout, VP schedule and parameter-dependent A-matched reference. The physical engine fixture, band cache and P3 matrix match the P4 handoff fingerprints. The full grid has 395 frequency bins per day and 4,740 real coordinates. Engineering inputs and oracle draws belong to the known-answer track.

[Configuration](../../../../configs/research/route-b/tdcii-p5-experiment-matrix.json) · [Oracle arrays](known-answers.npz) · [Verification and input fingerprints](verification.json) · [Replay receipt](replay.json) · [P4 handoff](../p4-tdcii-b2-handoff/P5-interface.md)

## Registered controls

| Case | Shape | Target residual and purpose |
| --- | --- | --- |
| Block null | 1 × 2 × 6 | Target equals the whitened reference Gaussian. Exact residual score, divergence and log ratio are zero at every registered time. The archived 4,740-coordinate A-matched draw provides a separate full-grid null. |
| Mean shift | 1 × 2 × 6 | Identity covariance and a condition-dependent shift in two coordinates. The exact affine correction has a bias and zero state Jacobian. |
| Position-dependent diagonal | 1 × 2 × 6 | Zero mean and distinct variance perturbations across coordinates, including two bins of the same feature. Measures the effect of sharing an amplitude across positions. |
| Local off-diagonal | 1 × 2 × 6 | Two disjoint edges, one adjacent-frequency pair and one same-channel real/imaginary pair. Their symmetric precision correction has the registered local support. |
| TDC II correlated probe | 2 × 5 × 6 | Archived matched and correlated Gaussian covariances at the local box midpoint. The four P4 observations use one common covariance pair. This case measures capacity at a fixed condition. |

The toy conditions vary the normalized Galactic coordinate for log_A1 and hold the other nine at the local midpoint. This is a synthetic conditioning control. The evaluation grid includes two unseen condition values and fresh draws at the shared midpoint. The probe retains the native P4 reference whitening and then signs and permutes it into day, frequency, and six-feature order. Signed permutations preserve normalized density ratios. The probe layout establishes an interface for the model after whitening, while its dense target precision may exceed the registered sparse affine capacity.

For each condition and VP time the independent Cholesky oracle computes the target and reference normalized densities and the exact residual. With M = K_P − K_G and b = K_P m_P − K_G m_G at the chosen time, the score is −Mx + b and its divergence is −trace(M). Density differences on fixed states and differences between candidate log ratios share the same states. The production square-root SVD Gaussian reference provides an independent numerical cross-check of the oracle.

## Models and training decisions

- **B-small** is the existing 1,076-parameter model, with width 32 and eight fixed global modes.
- **B-affine** is registered for P5.2 with a symmetric diagonal-plus-local operator, bias and analytic divergence. The first comparison uses local edges and leaves global affine modes for a later ablation. Matrix revision 2 freezes an edge map in C-order [day, frequency, feature], with one coefficient per unordered edge and independent diagonal and bias coefficients. The full grid has 9,468 registered edges. Record model variant, edge map, input layout, conditioning and whitening with each export.
- Both models use the same synthetic training schedule, three registered initialization seeds and shared per-seed sample streams. Each model/case/seed has a fixed budget of 20,000 AdamW updates, batch size 32, and terminal EMA evaluation. The revision 2 configuration fixes the order of PCG64 draws and the state needed for exact continuation. These are synthetic engineering pilot settings.
- The small float64 analytic divergence target is 1e−11. For each seed, the B-affine engineering learning targets are null score RMSE per coordinate ≤ 0.05, relative score RMSE ≤ 0.25 for the nonzero toys, and clean parameter-pair log-ratio RMSE ≤ min(0.5, 50% of the corresponding zero-correction RMSE) for those same toys. Score metrics use the frozen times through 0.1; likelihood metrics use all three unordered held-out parameter pairs on each common fixed state. B-small and the dense probe report per-seed capacity results. These are learned-oracle pilot gates. The separate maximum solver-only pair error limit for a frozen trained model remains < 0.1.
- Independent physical data enter in P5.3–P5.4. The 64/16 pilot and positive locked-test count will be registered before physical training. Random streams retain the three handoff namespaces. White transforms are fitted only to training realizations.

### Re-audit of the learning gate

The original absolute 0.5 RMSE gate passes the zero-correction predictor for all three nonzero toys. Revision 2 retains the absolute ceiling and requires a 50% improvement over zero correction in each case. This is an engineering selection criterion used before training.

| Nonzero toy | Zero-correction pair RMSE | Registered learned RMSE limit | Relative score RMSE when low and high conditions are reversed |
| --- | ---: | ---: | ---: |
| Mean shift | 0.40499 | 0.20249 | 0.47583 |
| Position-dependent diagonal | 0.12633 | 0.06317 | 0.45328 |
| Local off-diagonal | 0.38199 | 0.19100 | 0.61381 |

A reversal holds each held-out state fixed and applies the oracle for the reversed condition. The midpoint stays fixed. All four toys have zero precision weight outside the registered affine support at every training and evaluation condition and time. The minimum target covariance eigenvalue across these toy checks is 0.482.

## Verified in P5.1

| Check | Result |
| --- | --- |
| Input fingerprints | Ten matched, including all three engineering inputs in the P4 handoff |
| Cholesky versus SVD score, divergence and density, with affine identity check | 3,668 state-time cases, maximum absolute error 7.11e−14 |
| Four P4 probe log ratios at the clean endpoint | Maximum absolute difference 3.38e−11 |
| Full-grid exact A-matched null | 790 blocks, log R = 0, maximum log-density difference 5.82e−11 |
| Negative controls | Dropping a required affine edge, a wrong input fingerprint and reuse of the training namespace for evaluation are rejected. Zero correction fails each revised nonzero-toy likelihood gate. |
| Fresh-process replay | Both published artifacts replayed byte for byte on the validation host. |

## Replay and array layout

From the repository root with the P4 time-domain environment and the ignored two-day engineering fixture prepared according to the [P2.8 handoff](../../route-a/p2-tdcii-handoff/README.md):

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=environments/taiji-sgwb-time-domain/.venv/bin/python
out=$(mktemp -d)
"$py" scripts/research/route-b/freeze-tdcii-p5-matrix.py --output "$out"
cmp "$out/known-answers.npz" results/research/route-b/p5-tdcii-experiment-matrix/known-answers.npz
cmp "$out/verification.json" results/research/route-b/p5-tdcii-experiment-matrix/verification.json
```

The NPZ keys use a case prefix followed by two underscores. The full-grid edge list is stored under `full_grid_affine_edges` and each case has its own `affine_edges` array of ordered index pairs `[i, j]` with `i < j`. Shape, condition vectors, clean moments and training/evaluation masks describe the registered condition grid. Oracle arrays use only the masked evaluation conditions, with the VP time as the next axis. The score and log ratio use 32 evaluation draws per condition and time. The fixed log ratio uses eight common states per toy and adds the four archived observations for the probe. Clean pair indices refer to positions in the masked condition grid. Model training, learned likelihood checks and A800 sampling are subsequent P5 tasks.
