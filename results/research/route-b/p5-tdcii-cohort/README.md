# P5-TDCII.4 — Frozen physical pilot and train-only whitening

**Accepted for the two-day equal-arm TDC II pilot.** The [registration](../../../../configs/research/route-b/tdcii-p5-cohort.json) fixes 64 training pairs, 16 validation pairs and 16 locked-test pairs. One pair is one independent physical realization with a shared ten-parameter injection and common ACC, OMS, AST and SW draws. The foreground uses separate G and P streams within that pair. These counts correspond to 128, 32 and 32 individual G/P members. The 16 locked cases are a pilot evaluation pool.

The model uses the guarded official catalogue subset and response context from [P5.3](../p5-tdcii-fresh-pair-followup/README.md). All ten parameters are drawn independently and uniformly in the frozen local code-coordinate prior. The cohort uses a batched Triangle response and new per-realization streams for the truth and six physical draws. Both days and all future tiles of a given realization stay in one split.

| Split | Pairs | PCG64 namespace | Access |
| --- | ---: | ---: | --- |
| Train | 64 | 2603812 | Model fitting and whitening |
| Validation | 16 | 2603813 | Validation and model selection |
| Locked test | 16 | 2603814 | Local owner-only directory and manifest. The fit manifest carries its count and SHA-256 commitment. |

[Follow-up audit](../p5-tdcii-cohort-followup/README.md) checks all fit archive bindings and refits whitening in a separate training-only workspace.

## Acceptance

- **Isolation.** All 96 IDs, 672 RNG stream keys, and 768 FFT fingerprints for observations and components are distinct. Observed and foreground FFTs have zero hash overlap with the exposed engineering archives. The fit reader rejected all four cross-split requests, including attempts to read a locked ID as training. The acceptance check read locked file bytes for hashes and used only manifest metadata. The fitter reads a manifest with 80 train/validation rows and no locked observation paths or labels.
- **Physical compatibility.** Across all pairs, the maximum relative peak error between the freshly computed off-anchor foreground covariance and the matched cache is 2.52e−15. G-minus-P common-component closure is within 5.70e−15.
- **Whitening.** A stable A-matched Cholesky at the local prior midpoint preconditions the raw coordinates. A frequency-wise empirical map pools both days using one P member per training realization and 0.05 shrinkage. The map and center are composed in raw packed coordinates and frozen. Independent verification gives 6.67e−15 maximum absolute discrepancy from identity for the whitened regularized covariance and 8.73e−14 for the composed affine map. No injection labels enter the whitening fit.
- **Interface.** One training and one validation realization pass the 4,740-coordinate DSM and normalized-likelihood sentinels with the same frozen map. The maximum absolute zero-residual log R is 1.39e−8.
- **Replay.** A fresh run of all 16 validation pairs reproduces the identity, parameters and shared components exactly. Foreground and total FFTs agree within 3.30e−13 relative peak. A separate freeze on the primary archives reproduces the fit manifest, verification report and whitening fingerprints exactly.

[Fit-only manifest](fit-manifest.json) · [Frozen whitening](whitening-frequency.npz) · [Verification](verification.json) · [Replay](replay.json)

The observation archives live at `runs/route-b/tdcii-p5-cohort-64-16/` on the generation host. The locked-test paths and labels are accessible only through the separate local directory. This is a workflow lock backed by the fit reader and filesystem permissions. The public randomized design and seed namespaces support reproducibility.

## Reader and replay

Use [load_tdcii_fit_member](../../../../src/sgwb_diffusion/data/tdcii_p5_cohort.py) with the **local** fit manifest, the matching SHA-256 from the verification report, the realization ID, law and split. It verifies the member archive digest and role before returning FFTs and the injection. Use the coordinate fingerprint in the report when exporting Route B weights with this whitening.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 MPLCONFIGDIR=/tmp/tdcii-p54-mpl
gen=environments/tdc/.venv/bin/python
py=environments/taiji-sgwb-time-domain/.venv/bin/python
driver=scripts/research/route-b/run-tdcii-p5-cohort.py
primary=runs/route-b/tdcii-p5-cohort-64-16
scratch=$(mktemp -d)
"$gen" "$driver" generate --run-dir "$scratch" --split validation
"$py" "$driver" freeze --run-dir "$primary" --evidence "$scratch/refreeze"
"$py" scripts/research/route-b/verify-tdcii-p5-cohort-replay.py \
  --run-dir "$primary" --replayed-validation "$scratch/validation" \
  --first-evidence results/research/route-b/p5-tdcii-cohort \
  --second-evidence "$scratch/refreeze" --output "$scratch/replay.json"
```

Use a fresh run directory and execute `generate` once per split to rebuild the entire cohort. Simulated archives, test labels and run logs stay in ignored run directories. Cross-process roundoff can change regenerated archive hashes. Re-freeze a regenerated cohort before using it, and keep its fingerprint distinct from the published primary run. This stage freezes the data and transform for P5.5 training.
