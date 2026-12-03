# P5-TDCII.4 follow-up — Split isolation and train-only refit

**Passed.** The [frozen P5.4 receipt](../p5-tdcii-cohort/verification.json) continues to identify the 64 training, 16 validation and 16 locked-test pairs. This audit expands the coverage of the fit inputs and tests training-only whitening in a separate filesystem view.

- All 80 fit pairs pass the full response and cache context checks. Both Fourier members pass paired-archive validation. The audit reconstructs each train and validation injection exactly from its registered PCG64 stream.
- The locked manifest and the 16 archive commitments pass byte-hash and permission checks. The audit leaves the locked arrays and labels unopened. The fit-manifest reader rejects a wrong digest and an inserted locked row even if the altered manifest is supplied with a valid new digest.
- An isolated temporary view carries only the 64 training archives and a train-only manifest. Refitting with one P member per pair reproduces the published whitening coordinate fingerprint and NPZ bytes exactly.
- The reader now hashes and parses the same manifest bytes. This closes the interval in which a manifest could be replaced between fingerprint verification and parsing.

Two separate audit processes on the generation host produced identical reports. The primary signed-off cohort, transform and locked-test commitments retain their published fingerprints.

[Verification receipt](verification.json)

```sh
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/route-b/audit-tdcii-p5-cohort.py \
  --run-dir runs/route-b/tdcii-p5-cohort-64-16 --output /tmp/p54-cohort-audit.json
```
