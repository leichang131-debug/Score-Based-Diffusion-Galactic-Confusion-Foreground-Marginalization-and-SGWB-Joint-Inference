# P6.1 experiment matrix and acceptance protocol

The [machine-readable contract](../../../../configs/research/route-b/tdcii-p6-matrix.json) implements the P6.1 scope of the [v1.5 plan](../../../../docs/research-plan/route-ab/README.md). The active layout uses two contiguous days of equal-arm TD TDC II on the registered 5 s grid, with 395 retained rFFT bins per day and 4,740 real score coordinates. The ten parameter names and order come from the Figure 8 parameter contract. The prior is the P3-adapted engineering box, including its full registered peak-frequency range. Within an observation every posterior method uses the same data and prior.

| Cohort | Independent groups | Use |
| --- | ---: | --- |
| G/P development | 4 | Paired ten-parameter posterior development at fixed injections |
| Link-noise diagnostics | 128 | Controlled moment and modulation checks at one fixed injection |
| PN training | 64 | Independent parameter draws for separate fixed and random PN models |
| PN validation | 16 | Independent validation draws for fixed and random PN |
| PN posterior development | 4 | Same-parameter noise comparison and fixed/random PN posterior pilots |

These are registered groups, with multiple paired observations per group. The 80 registered posterior fits include 40 G/P and 40 fixed/random PN fitting slots across the development cohorts. The counts are a pilot design. Coverage counts from these slots are descriptive. The 60-real-coordinate A-correlated probe is a separate comparison on shared coordinates.

## Noise and pairing

Modulate OMS on the six directed receiver-then-sender links, before TDI. The identity control repeats the link generator with unit amplitude. The fixed control uses a sinusoid in log amplitude with amplitude 0.2 and a two-day period. The stationary log-Gaussian control has marginal standard deviation 0.20, exponential covariance with 6 h correlation time, and independent modulation between links. Initialize its Gaussian state in the stationary distribution and exponentiate with the negative variance term. The held-out amplitude of 0.35 shares the latent stream with the nominal case and is evaluated as a paired stress test. These are engineering pilot choices.

Use the same realization ID and registered component streams for G-link/P-link and GN-random/PN-random. Index paired contrasts by that ID. Match the first two foreground moments between G-link and P-link. The noise increment in the Gaussian-foreground setting is GN-random minus G-link. The interaction is (PN-random minus P-link) minus (GN-random minus G-link). Use whole-observation pairing for intervals. GN has diagnostic slots. The contract separately records the covariance checks, uncertainty procedure and inconclusive outcome before any new draw.

## Data access and acceptance

The inference bundle contains one complex XYZ array, its frequency axis and a registered run token. The generation manifest supplies its digest. Bind the trusted registry row and digest at launch, then use the [observation reader](../../../../src/sgwb_diffusion/data/tdcii_p6_contract.py). Store true parameters, components and realized noise paths in separate evaluation products. This is a program interface boundary for the pilot, with P5 locked data remaining sealed. The config stores the original locked-manifest commitment and the new random namespaces.

The first G/P fit slots register A-original, A-matched, Affine, same-basis Linear and Hybrid. The separate physical linear seed is archived for sensitivity checks. PN must receive separately qualified weights and whitening. The peak-frequency checks register both sides of the prior partition at log10(f/Hz) = -2.5, fixed-nine scans and joint amplitude-frequency checks. The acceptance protocol includes the known-answer posterior checks, numeric likelihood-difference tolerance, chain diagnostics and explicit failure denominators.

## Verification and replay

[Verification receipt](verification.json) records exact complex-FFT projection replay on one existing nonlocked validation pair, reconstruction of the frequency mask, input and weight hash checks, and recomputation of the archived peak-frequency scores. The inference adapter rejected incorrect hashes, frequency axes, model identities and data roles, and rejected injected truth, component and modulation-path fields. The contract, registry and receipt replays are deterministic with the recorded inputs.

From the repository root:

    PYTHONPATH=src environments/taiji-sgwb-time-domain/.venv/bin/python \
      scripts/research/route-b/freeze-tdcii-p6-matrix.py \
      --cohort runs/route-b/tdcii-p5-cohort-64-16 \
      --report /tmp/p6-verification.json \
      --registry /tmp/p6-registry.json
    cmp /tmp/p6-verification.json results/research/route-b/p6-tdcii-matrix/verification.json

This acceptance covers the P6.1 protocol and interface replay. The new observations, trained PN weights and posterior chains begin in their respective P6 tasks. P6.2 and the known-answer portion of P6.5 can start from this matrix.
