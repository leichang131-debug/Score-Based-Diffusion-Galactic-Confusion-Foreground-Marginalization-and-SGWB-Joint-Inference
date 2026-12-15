# LC5.8 · Formal LC4 fixed-observation grids

**All registered grids passed numerical acceptance. LC5.9 can begin with a separately registered projected sampling target and short-chain qualification.** The original LC3 decision remains 46 equivalent and two precision misses. The supplemental LC4 admission binds those original results and the independent repeat that passed both missing rows. The canonical LC3 gate is preserved. The original P6.6.6 chains remain paused.

[Supplemental admission](admission.json) · [Original LC3](../p66-tdcii-lc58-lc3/README.md) · [Independent LC3 precision replication](../p66-tdcii-lc58-lc3-precision/README.md) · [v1.8](../../../../docs/research-plan/route-ab/route-ab-implementation-plan-v1.8.tex)

## Scope and verification

The run reused the eight formal LC1 observations, replicates zero at four centers for G and P. It used both frozen physical EMA seeds at lambda 0.50 alongside A-matched and A-correlated-dense. No new observations or posterior draws were generated. The two-day, five-bin, 60-real-coordinate representation and the 10 physical parameter coordinates are unchanged.

For each observation the run evaluated ten local and ten prior-wide one-dimensional cuts, plus four 18 by 18 planes. All 160 one-dimensional and 32 two-dimensional cuts replayed from 14,770 unique observation-grid nodes and 59,080 log-likelihood values. The four planes cover Galactic/AST slope, AST amplitude/slope, sound-wave amplitude/peak frequency and ACC/AST amplitude. The full plane coordinates, 1D peak and edge positions, anchor curvatures, 2D mixed curvatures and conditional ridges are archived. The largest decomposition error was 0 nat against the fixed 1e−10 nat numerical threshold. The independent replay agreed with the committed decisions and all cut summaries.

On each observation, every model uses the same parameter anchor for its likelihood difference. The change from A-matched to the learned likelihood is split into the change from A-matched to A-correlated-dense and the learned correction from A-correlated-dense to B. The exact dense G is the Gaussian truth oracle in this projection. The P comparator is the same-moment Gaussian. The frozen LC4 diagnostic reports observed shifts, ridge changes and boundary maxima. It has no scientific threshold that requires the learned likelihood to peak at the injection or outperform a comparator on every cut.

## What changed on the fixed observations

| Generation law | Largest covariance contribution (nat) | Largest learned correction for seed 571 / 572 (nat) | Largest seed-to-seed difference (nat) |
| --- | ---: | ---: | ---: |
| G | 53.953 | 0.71921 / 0.69085 | 0.40917 |
| P | 42.531 | 0.64132 / 0.65411 | 0.3494 |

These are maximum **anchor-relative** changes over the registered grids, including prior edges. The archive also evaluates changes at the model-specific peaks. A likelihood excursion at a low-likelihood node does not determine the posterior weight of that region.

| Law | Seed | Shifted maxima on local / wide / joint cuts | Newly introduced boundary maxima |
| --- | ---: | ---: | ---: |
| G | 261267571 | 7 / 11 / 6 | 6 |
| G | 261267572 | 5 / 9 / 6 | 6 |
| P | 261267571 | 3 / 4 / 3 | 2 |
| P | 261267572 | 5 / 7 / 4 | 3 |

Peak changes use A-correlated-dense as the reference on the same grid, including changes by one grid node. These counts are descriptive summaries of related cuts evaluated on eight observations.

The sound-wave amplitude/frequency plane at the ACC–AST interior center gives an example of a shallow ridge. In G, the dense Gaussian peak is at `(-13, -0.5)`, and the seed-571 peak is at `(-11.3125, -3.0)` in the registered logarithmic coordinates. The seed-571 likelihood increases by only 0.0580 nat between those two nodes. In P, the dense Gaussian peaks at `(-11.125, -3.0)` and seed 571 peaks at `(-11.5, -0.5)`, with a seed-571 increase of 0.1416 nat. These node displacements motivate checks of peak-frequency tails and mode traversal in the projected LC5.9 short chains.

## Evidence and LC5.9 handoff

- [Original grid arrays](lc4/lc4-grids.npz), [LC4 receipt](lc4/receipt.json) and [independent grid replay](acceptance.json) record all coordinates, raw densities, anchored differences and peak/ridge diagnostics.
- [Grid figures](plots) show all eight observations. The 1D panels share the registered likelihood anchor. The 2D colors use differences from the maximum of each displayed surface with common contour levels.
- [Refusal audit](admission-refusal-audit.json) used scratch copies to verify that changing either LC3 verdict causes prerequisite rejection. The original receipt and the retest remain intact.
- [Measured environment](environment.json) records the local CPU run. The committed numerical grid calculation took 67.66 s. The supplemental entry only reads the canonical prerequisite and probe files, which remain in their original local run directories.
- [LC5.9 handoff](lc59-handoff.json) retains seed 261267571 as the prospective projected target and seed 261267572 as its independent training replication. LC5.9 starts by freezing the new sampling target and testing short chains and exact restart. Formal inference and independent chain confirmation still require their own gates, followed by joint posteriors, component spectra and the LC6 validation design. The scope remains the registered projection.

From the repository root with the pinned likelihood environment, replay the archived grid summaries without new likelihood evaluation.

```bash
base=results/research/route-b/p66-tdcii-lc58-lc4
"$jax_python" "$base/verify-grids.py" "$base"
"$jax_python" "$base/plot-grids.py" "$base" "$plots"
```
