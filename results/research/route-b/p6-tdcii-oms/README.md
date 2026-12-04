# P6.2 science-carrier OMS injection and fixed modulation

The [OMS adapter](../../../../src/sgwb_diffusion/physics/tdcii_oms.py) draws six independently seeded science-carrier readout streams in fractional frequency, using Triangle's OMS PSD at the registered displacement amplitude. It evaluates the declared amplitude on the continuous, synchronized TCB grid and applies it to each directed carrier before Xi, Eta and Triangle's XYZ2 Michelson. Auxiliary readouts are zero for the isolated operator. The carrier scale cancels for this linear projection. The input is already defined in synchronized TCB coordinates. Proper-time readout calibration and TPS-to-TCB interpolation lie outside this isolated injection check. Both days share the same realization. Cropping, mean subtraction, Hann taper and rFFT selection use the existing TDC II preprocessing.

The [verification configuration](../../../../configs/research/route-b/tdcii-p6-oms-verification.json) records the P6.1 hash, Triangle source and orbit hashes, replay fixture, independent engineering random streams and tolerances. The fixed curve uses the P6.1 log-sinusoid at the actual timestamps.

## Acceptance

- Both short cases exercise the native Xi, Eta and FastMichelson path. The second spans TCB midnight and the frozen segment boundary. The six single-link controls check receiver-then-sender indexing and XYZ signs. The maximum relative discrepancy against the separate barycentric delay operator was 2.25e-15.
- The full case propagates 34,560 samples continuously. Explicit unit modulation reproduced the unmodulated XYZ samples bit for bit. The separate delay operator matched the full-window FFT probes to 2.37e-12 relative error. Scaling after TDI instead changed the time-series result by 2.48e-4 relative to correct pre-TDI modulation.
- Pulling FFT probes back through the delay operator gives an analytic covariance for 36 real coordinates, with both days, all three channels and three frequency positions. The covariance uses the actual finite circular Gaussian link generator and includes taper, detrending and cross terms. Across 24 engineering draws the largest discrepancies were 3.01 and 3.03 analytic standard errors for identity and fixed modulation, within the registered engineering gate of 5.5. Identity and the existing stationary XYZ model agreed to 3.93% peak-normalized residual in the five-band complex CSD comparison, within the 15% gate. The fixed envelope changed the analytic probe covariance by 43.83% in the registered peak-relative metric.
- One existing nonlocked P5 validation realization is a replacement fixture. The old OMS is removed and replaced at the same displacement amplitude while ACC, AST, SW and the P foreground stay fixed. The difference of the two composite FFTs closes to the difference of their OMS components within 5.71e-15 relative error. The fixture is separate from the P6 inference cohorts.
- Independent replay reproduced the compressed arrays and all numerical results, excluding runtime. The P5 locked split was left sealed. These 24 engineering draws have their own stream namespace. The 128 groups registered for P6.3 remain available for the subsequent simultaneous statistical checks.

[Verification receipt](verification.json) · [Finite-window probes, six link streams and fixture FFTs](probes.npz)

## Replay

Use the project's Triangle environment, which supplies the pinned Triangle package's waveform import dependencies. Run from the repository root with a fresh output directory.

    MPLCONFIGDIR=/tmp/sgwb-mpl-oms PYTHONPATH=src:external/triangle-simulator \
      OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
      environments/triangle-gb/.venv/bin/python \
      scripts/research/route-b/verify-tdcii-p6-oms.py \
      --cohort runs/route-b/tdcii-p5-cohort-64-16 --output /tmp/p6-oms-replay

The adapter accepts a different positive envelope for each link. P6.3 will provide stochastic paths, GN/PN data and their marginal covariance references.
