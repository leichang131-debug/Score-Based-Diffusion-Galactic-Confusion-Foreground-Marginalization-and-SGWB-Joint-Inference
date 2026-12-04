# P6.4 PN likelihood handoff follow-up

The original P6.4 evidence covered one-axis parameter scans, validation scoring and checkpoint export. The [follow-up protocol](../../../../../configs/research/route-b/tdcii-p6-pn-followup.json) adds the registered joint peak-frequency/amplitude grid and tests the sampler-facing interface with the frozen exports. Reuse of the P6.4 validation member makes this an engineering check, with independent injection posterior calibration assigned to later stages.

## Tail density and observation contract

The original full-state ODE failed the absolute zero-residual Gaussian check at noise-zero and the lower prior corner. The stabilized evaluation takes the raw-coordinate Gaussian density from its Cholesky factor. For the whitened reference covariance, it factorizes W L directly, where L is the raw covariance factor and W is the fixed training whitening. This avoids forming the ill-conditioned product W C W^T. In the reference's orthonormal eigenbasis it integrates displacement from the initial standardized state. The analytic Gaussian velocity cancels and only the residual velocity and divergence are integrated. The adjustment at the endpoint preserves the same standard-normal terminal density as the original path. The stabilized path is used by the sampler-facing PN log posterior.

The observation loader verifies the hash and run token and only accepts the observation-only FFT fields. A wrong-law run, wrong run identity, or added truth field is rejected. The array and transformed state are immutable copies. A true prior exclusion returns negative infinity before evaluating the learned residual. Other numerical failures propagate to the caller.

## Registered replay

Both fitted PN laws use the P6.4 validation ID at index 15. Each evaluates nine joint grid points and four stress points, including simultaneous zero ACC/OMS, lower and upper corners, and a mixed corner. All six frozen exports are compared between the registered fast and tight solvers. The original and stabilized implementations are also compared at the validation condition. The zero-residual path is checked against normalized raw-coordinate density at every point. Weight and observation hashes are verified, and the winning grid point is recorded as a diagnostic rather than a posterior estimate.

The maximum recorded original zero-residual tail discrepancy was 87.9 nat. The stabilized maximum over the joint grid and stress points was 5.82e-10 nat. The six frozen learned candidates had a maximum fast-vs-tight parameter-pair discrepancy of 0.00568 nat, below the 0.1 nat gate. Original and stabilized tight evaluations at the validation conditions differed by at most 9.37e-09 nat. Two separate runs matched all shared numerical fields, and the P5 locked set remained sealed.

[Verification and callable-target evidence](verification.json)

    export PYTHONPATH=src JAX_PLATFORMS=cpu
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    environments/taiji-sgwb-time-domain/.venv/bin/python \
      scripts/research/route-b/audit-tdcii-p6-pn-handoff.py \
      --cohort runs/research/route-b/p6-tdcii/p6.4/cohort \
      --report /tmp/pn-handoff.json
