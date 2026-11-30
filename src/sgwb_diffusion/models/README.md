# Conditional score models

Route B conditions residual denoising score matching on the original ten physical parameters. Own network evaluation, analytic divergence checks, training and EMA checkpoint state.

Status: planned. This directory reserves a location for the implementation or experimental evidence described here.

[vp.py](vp.py) implements the linear VP schedule and marginal perturbation kernel. [P4.2 verification](../../../results/research/route-b/p4.2-vp-reference/README.md)

[residual_score.py](residual_score.py) defines the prepared residual field, exact null and structured sparse/low-rank implementation. [P4.3 verification](../../../results/research/route-b/p4.3-residual-score/README.md)
