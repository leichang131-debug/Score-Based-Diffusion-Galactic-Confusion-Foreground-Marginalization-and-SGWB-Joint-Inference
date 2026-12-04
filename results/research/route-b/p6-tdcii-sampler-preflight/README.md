# P6.5 sampler preflight

The [frozen protocol](../../../../configs/research/route-b/tdcii-p6-sampler-preflight.json) turns the P6.1 acceptance criteria into two runnable normalized target densities and full-support Gaussian proxy densities. It registers the Gaussian parameters, initial states and independent PCG64 streams for each method, plus the fixed symmetric proposal, 2,048 warmup transitions, 16,384 retained transitions and a restart after transition 7,331. The mixture region is x < 0. Its exact mass is 0.3649480939113928, obtained from Gaussian CDFs and checked by numerical quadrature. The oracle and proxy log densities agree with independent SciPy evaluations to 8.53e-14 nat across the registered fixture points.

The isolated [diagnostics overlay](../../../../environments/taiji-sgwb-time-domain/requirements-p6-sampler-diagnostics.lock.txt) leaves the Route B CPU environment as the base and pins ArviZ 0.21.0 and its added dependencies. The validator checks versions from both lock files and evaluates rank-normalized Rhat, bulk and tail ESS, mean MCSE, empirical covariance and region-indicator MCSE. P6.1 remains the source of the numerical and sampling gates.

## Verification

- Analytic IID fixtures validate the numerical diagnostics without running a sampler. All mean deviations and the mixture region-mass deviation satisfy the registered three-MCSE limits. The region estimate is 0.358765, within the 0.03 absolute gate.
- The warmup sentinel is removed exactly, duplicated draws remain in order, and mechanical repetition reduces effective samples per recorded draw.
- A deliberately stuck mixture returns zero transitions in each chain and undefined region-indicator MCSE. Its x Rhat is 1.7334, even though the aggregate region estimate lies between the two per-mode results.
- Two Python runs produced identical verification JSON. No physical data or P5 locked test was accessed.

[Verification and version receipt](verification.json)

## Replay

From the repository root:

    work=runs/research/route-b/p6-tdcii/p6.5
    py=environments/taiji-sgwb-time-domain/.venv/bin/python
    UV_CACHE_DIR=/tmp/tdcii-p65-uv-cache uv pip install --python "$py" \
      --target "$work/diagnostics-site" --no-deps \
      -r environments/taiji-sgwb-time-domain/requirements-p6-sampler-diagnostics.lock.txt
    PYTHONPATH="src:$work/diagnostics-site" MPLCONFIGDIR=/tmp/tdcii-p65-mpl \
      OPENBLAS_NUM_THREADS=1 "$py" \
      scripts/research/route-b/verify-tdcii-p6-sampler-preflight.py \
      --report /tmp/tdcii-p65-preflight.json

This acceptance covers the executable protocol and diagnostics environment. P6.5 still implements and exercises the two-stage transition and checkpoint replay. The G/P physical short-chain portion additionally requires new observations with a verified blind target and a G/P tail-density regression.
