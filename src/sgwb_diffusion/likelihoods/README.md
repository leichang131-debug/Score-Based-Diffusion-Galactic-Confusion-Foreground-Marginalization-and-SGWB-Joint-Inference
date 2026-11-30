# Gaussian and learned likelihoods

[gaussian.py](gaussian.py) implements A-original's ten-parameter full-XYZ Gaussian likelihood with segment-independent response tables. It consumes the shared code coordinates and likelihood-scaled observation matrices. [P1.6 verification](../../../results/research/shared/p1.6-gaussian-baseline/README.md)

[matched_gaussian.py](matched_gaussian.py) implements A-matched with day-by-frequency XYZ covariance and candidate-dependent Galactic band weights. It uses the same parameter and observation contracts. [P3.4 verification and fit interface](../../../results/research/route-a/p3.4-matched-likelihood/README.md)

[gaussian_reference.py](gaussian_reference.py) prepares the fixed-coordinate A-matched Gaussian VP reference and returns analytic score, divergence and normalized log density. [P4.2 interface and verification](../../../results/research/route-b/p4.2-vp-reference/README.md)

[residual_reference.py](residual_reference.py) adds a prepared residual to the Gaussian VP reference and provides the Gaussian-difference control. [P4.3 verification](../../../results/research/route-b/p4.3-residual-score/README.md)

[probability_flow.py](probability_flow.py) integrates a prepared VP score to an explicit normalized terminal density and returns the corrected likelihood and solver diagnostics. [P4.4 verification](../../../results/research/route-b/p4.4-probability-flow/README.md)

The low-level flow integrator accepts an explicit positive initial time for sensitivity studies. The stored-observation likelihood starts at time zero. [P4.5 error budget](../../../results/research/route-b/p4.5-error-budget/README.md)
