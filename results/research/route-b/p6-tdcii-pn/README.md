# P6.3 random PN/GN and matched Gaussian reference

[P6.3 primary configuration](../../../../configs/research/route-b/tdcii-p6-pn-diagnostics.json) · [Precision follow-up](../../../../configs/research/route-b/tdcii-p6-pn-precision.json) · [Runner](../../../../scripts/research/route-b/run-tdcii-p6-pn.py)

The two-day equal-arm experiment uses the frozen TDC II foreground catalogue, weighted source pool and AST/SW/ACC generator. Each independent realization pairs all seven registered observations, sharing the same AST, SW, ACC and underlying OMS draws. The draws use 218,547 guarded catalogue sources and a matched Gaussian foreground generated from the same source responses. PN-random and GN-random share the six nominal modulation paths. PN-heldout shares their standardized Gaussian paths with a larger log-amplitude standard deviation. PN-zero and P-link are an identity-control pair. The validation-only data archives carry the cohort IDs, observation names and FFTs. Their OMS arrays remain evaluation data. The diagnostics and archived reference are at the one preregistered parameter anchor.

## Noise law and reference

Each OU path is drawn with exact sampled transition coefficient exp(-dt/tau), stationary initialization and independent innovations for the six links. The path from each draw is scaled using exp(u - sigma^2). This preserves the ensemble mean square of the amplitude and reuses the same unit-variance Gaussian path at nominal sigma 0.20 and held-out sigma 0.35. Given a realized path, the instrument noise is Gaussian with time-dependent covariance. The random modulation in this experiment is stationary in law and becomes a Gaussian mixture after marginalizing the path.

For each link and time separation h, multiply the finite-grid stationary base covariance by exp(sigma^2 [exp(-abs(h)/tau) - 1]). The base FFT generator has circular covariance. The OU multiplier uses actual time separation, including near the ends of the two-day grid. The reference propagates this finite Toeplitz covariance through the delay operator, the crop, demeaning, the Hann taper and the frequency selection. The fixed-envelope case applies the deterministic amplitude twice inside the same covariance calculation.

The reference exports all 395 retained bins on both days as real 6 x 6 per-bin blocks in [Re XYZ, -Im XYZ] order. It also stores the full joint covariance of 72 selected real coordinates, including the registered adjacent-bin and cross-day diagnostics. Source-ensemble pseudo-covariance and the real FFT mean subtraction are included. The stored per-bin reference is a normalized block Gaussian. Its cross-bin and cross-day information is in the separate joint probe. The block model assembles the frozen non-OMS anchor term plus the scenario-specific unit OMS covariance multiplied by the square of the physical OMS amplitude. Extension over all ten parameters, including recomputing the non-OMS terms, belongs to the P6.4 training and inference contract.

On the selected probe, the peak-relative OMS covariance changes versus unit modulation are 43.83% for the fixed curve, 0.168% for the nominal random law and 0.514% for its held-out strength. The corresponding changes in total covariance are 17.96%, 0.069% and 0.210% at this anchor. These are analytic covariance comparisons in the registered representation. They do not quantify changes in posterior calibration.

## Acceptance and replay

The [stage receipt](acceptance.json) records the complete two-cohort decision. All five unresolved precision comparisons passed on 512 newly generated independent groups without pooling with the 128 primary groups. Their worst simultaneous normalized half-widths were G-link 0.199, PN-random 0.200, GN-random 0.200, PN-heldout 0.221, foreground 0.255. All repeated intervals contained their analytic target. The follow-up reuses the same audited reference arrays. Both full FFT cohorts stay in the local runs directory. The follow-up records [generation](precision/generation.json), [acceptance](precision/acceptance.json) and [diagnostic probes](precision/diagnostics.npz).

[Primary generation](primary/generation.json) · [Primary acceptance](primary/acceptance.json) · [Gaussian reference](primary/reference.npz) · [Per-injection probes and intervals](primary/diagnostics.npz)

[Generation and independent small-cohort reference replay](replay.json) · [Two-group smoke](smoke.json)

The primary run generated all 128 registered groups, with maximum paired component closure 2.12e-16 relative. Direct dense-matrix verification of the Toeplitz operator differed by 1.06e-15 relative. Joint-probe marginals and full-band blocks differed by at most 8.74e-16 relative. An independent Gaussian log density differed by 2.29e-11 nat. All matched per-bin blocks and joint total probes passed Cholesky factorization. The 128-group result retained five inconclusive precision checks. Their intervals all included the analytic target. The five comparisons were registered for an independent 512-group follow-up under the same width and confidence criteria.

Use the repository's Triangle environment and the locally staged TDC II inputs from P5. These commands preserve the complete FFT and auxiliary moment archives under the ignored runs directory. Use fresh output directories for generation.

    export MPLCONFIGDIR=/tmp/sgwb-mpl-oms PYTHONPATH=src:external/triangle-simulator
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    py=environments/triangle-gb/.venv/bin/python
    job=scripts/research/route-b/run-tdcii-p6-pn.py
    work=runs/research/route-b/p6-tdcii/p6.3
    "$py" "$job" smoke --output "$work/smoke"
    "$py" "$job" generate --output "$work/diagnostic"
    "$py" "$job" reference --output "$work/diagnostic"

For the precision cohort, the follow-up JSON pins the exact archived primary acceptance and matched reference. The original run used the archived byte sequences in the local diagnostic directory. A numerically equivalent primary replay can differ in wall-clock metadata and last-digit summation order. To replay the archived follow-up, first generate the local diagnostic moments, then supply the two canonical parent files from the repository:

    evidence=results/research/route-b/p6-tdcii-pn/primary
    cp "$evidence/acceptance.json" "$evidence/reference.npz" "$work/diagnostic/"

The follow-up verifies the archived parent hashes and compares the independently generated moment inputs before reusing the reference.

    "$py" "$job" generate --output "$work/precision" --primary "$work/diagnostic"
    "$py" "$job" reference --output "$work/precision" --primary "$work/diagnostic"

The two cohorts preserve separate random namespaces and separate uncertainty results. The P5 locked set remains sealed.
