# Paired Route A and Route B evidence

The [v1.9.1 evidence register](../../../docs/research-plan/route-ab/v1.9.1-evidence.md) separates changes in the physical spectrum, full covariance and learned higher-order correction. Compare A-original, A-matched, the dense correlated Gaussian and B on identical data and priors within each observation grid. Compare B with a linear model on the same basis to isolate nonlinear gains. Include an explicit non-Gaussian control and a matched training run without denoising score matching to measure the role of score training. The [rotation tests](../../../docs/research-plan/route-ab/v1.9.1-audit/README.md) use existing development data. Keep the five-bin projections and 395-bin posteriors in separate tables.

The [exploratory audit](../../../docs/research-plan/route-ab/v1.9-audit/README.md) compares log densities at the generating parameters. The [shrinkage screen](../route-b/p66-tdcii-lc57-shrink/README.md) tests noninferiority. Posterior improvement and coverage require new paired injections. The [Route A G/P diagnostics](../route-a/p3-tdcii-figures/README.md) and [Route B P5.6 closeout](../route-b/p5-tdcii-closeout/README.md) provide pilot inputs.

Archive paired ten-parameter posteriors, independent injection coverage and bias, component spectra and runtime. Link each result to the shared observation, parameter and noise contracts, prior, frequency mask, model, sampler, chain hashes and figure inputs. Include G, P and PN according to their registered diagnostics and report the number of independent realizations.

Use equal-arm TD for the P6 G/P/PN pilot. P7 registers representative P fits for A-original, A-matched and the selected B likelihood in each of the three configurations. Record the Gaussian control separately when the FD P generator is pending. Keep the original Figure 8 chains as reproduction evidence. Report no-gain, failed and unrun cases in the comparison ledger.

The [P6.1 registry and verification](../route-b/p6-tdcii-matrix/README.md) fix the pilot input, roles, models, acceptance and planned fitting slots.
