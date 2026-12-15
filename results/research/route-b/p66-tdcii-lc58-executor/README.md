# LC5.8 · Dedicated projected-confirmation executor

This run binds the [frozen LC5.8 plan](../p66-tdcii-lc58-prep/confirmation-plan.json) and [probe registry](../p66-tdcii-lc58-prep/confirmation-probes.json) to the [confirmation executor](../../../../scripts/research/route-b/run-tdcii-p66-lc58-confirm.py). It uses the normalized \(\lambda=0.50\) target, separate EMA weights for seeds 261267571 and 261267572, and the two-day equal-arm TDC II projection of five frequency bins and 60 real coordinates. The 19,200 observations, 40 chunks, 48 directional tests and scientific gates are unchanged. Seed 261267571 is the prospective LC5.9 target. Seed 261267572 is the required replication.

## Execution and input custody

The executor fixes the plan and probe SHA-256, upstream receipt hashes, weight identities, source and executor digests, mode, stream namespaces, and exact block ranges before writing observations. It refuses missing or mismatched registered inputs and checks the registered thread, scratch-space, memory and stage-time envelopes. Each chunk publishes a validated NPZ with a receipt and separate checkpoint marker. The receipt binds array bytes, run identity, namespace and exact replica range. The score receipt also binds its generating chunk. The executor checks unique fingerprints across observed chunks and requires exact lineage for the stored row zero. A missing committed chunk, unexpected range, invalid values or changed prerequisite receipt blocks continuation. The stage receipt has its own marker, so changing the recorded gate conclusion also blocks advancement. A stage published without its marker is retained for review. Chunk payloads published just before their marker are verified and adopted on resume.

The stage sequence is LC1 → LC2 → LC3 → LC4. First generate only the eight registered row-zero probes. LC1 independently compares exact-terminal probability flow with the analytic likelihood. LC2 uses the four registered G probes, same-measure Gaussian comparisons over all unordered pairs of the anchor and direction-offset points, and a fresh known mixture with 32 broad plus 12 stress conditions and 16 realizations each. LC3 generation starts after LC2. Each first block reuses its exact stored probe and appends subsequent indices. The statistical step uses the frozen half-step likelihood differences, actual numerical buffers and fixed test denominators. Exact-terminal PF witnesses are the first and largest white-norm observation per center/law. LC4 uses the same eight fixed observations for all registered one- and two-dimensional likelihood grids. It retains peaks, edges, curvature and ridges as descriptive results.

Formal stages enforce their own scientific gates. A required failed evaluation or an unmet gate stops advancement and retains the attempt and original denominator. The development sequence advances on numerical and integrity acceptance for LC2 and LC3. The LC2 scientific gate and LC3 statistical classifications remain in their receipts. Formal advancement requires their scientific pass. This distinction allows a small development cohort to exercise the full interface while preserving both negative results and the formal threshold.

## Development evidence

- [Readiness and measured timing](readiness.json) and [development manifest](development-run.json).
- [Measured environments](environments.json), [chunk inventory](chunk-inventory.json), [fixed observations](development-observations.npz) and [verified stage lineage](development-verify.json).
- [LC1 PF results](lc1/receipt.json), [LC2 known answers](lc2/receipt.json), [LC3 scores and numerical witnesses](lc3/receipt.json) and [LC4 grid summary](lc4/receipt.json).
- [Replay and rejection audit](replay-audit.json). The development run was stopped and resumed after its first probe, first generation block and first score block. It then compared resumed and uninterrupted scoring on identical fixed input bytes. A separate interruption between payload and marker publication exercised validated recovery. Refusal tests include a missing or changed plan, modified run or replica identity, an altered payload, loss of a committed block, invalid stage order and a corrupted prerequisite artifact.

### Development result and launch decision

The independent rehearsal used 572 observations spanning all eight center/law cells, with nine input and nine score blocks. LC1 evaluated 1,084 seed/probe combinations. LC4 evaluated 14,770 nodes across the eight fixed observations. It exercised a full 512-row block and partial blocks, the full LC1 probe registry, the 704-row LC2 same-moment mixture, and the full LC4 grids. The preflight independently reproduces the frozen 19,200-row design and checks that the recorded weak LC2 result would halt formal advancement. [Formal gate dry check](formal-preflight.json)

LC2 exact zero-correction and mixture gates passed for this development run. On the physical G probes, the first seed's likelihood-difference RMSE was 0.05486 nat. The second seed's error was 0.07401 nat, above the 0.05781 nat bound. This negative result remains part of the record. LC3 passed the numerical checks on all 48 tests. With development sample counts, 42 intervals had insufficient evidence and six met the interval criteria. The formal denominator and all scientific gates remain required.

The formal and historical sealed streams stayed unopened. The development evidence supports launching the projected confirmation in the registered sequence when authorized. It provides an engineering acceptance result. The formal calibration result, 90-day scaling and posterior sampling each require their own execution and evidence. The original P6.6.6 chains remain paused.

## Reproduce the development rehearsal

From the repository root, use the pinned Triangle and JAX environments with two CPU threads and a fresh, writable output directory. Use absolute `PYTHONPATH` entries for the audit, which deliberately runs a child process from an input fixture outside the checkout. Both need `src` on `PYTHONPATH`. Triangle also needs `scripts/research/route-a` and `external/triangle-simulator` on that path. Resume with the same output directory, pinned software versions and backend. A move across environments calls for a numerical replay on fixed development inputs first.

```bash
runner=scripts/research/route-b/run-tdcii-p66-lc58-confirm.py
"$triangle_python" "$runner" init --mode rehearsal --out "$out"
"$triangle_python" "$runner" probe --mode rehearsal --out "$out" --max-chunks 1
"$triangle_python" "$runner" probe --mode rehearsal --out "$out"
"$jax_python" "$runner" lc1 --mode rehearsal --out "$out"
"$jax_python" "$runner" lc2 --mode rehearsal --out "$out"
"$triangle_python" "$runner" generate --mode rehearsal --out "$out" --max-chunks 1
"$triangle_python" "$runner" generate --mode rehearsal --out "$out"
"$jax_python" "$runner" lc3 --mode rehearsal --out "$out" --max-chunks 1
"$jax_python" "$runner" lc3 --mode rehearsal --out "$out"
"$jax_python" "$runner" lc4 --mode rehearsal --out "$out"
"$jax_python" "$runner" verify --mode rehearsal --out "$out"
"$jax_python" scripts/research/route-b/audit-tdcii-p66-lc58-confirm.py --run "$out" --out "$audit"
```

The formal mode requires the frozen plan digest and the registered `runs/research/route-b/tdcii-lc58-confirmation` output path. Set OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and VECLIB_MAXIMUM_THREADS to 2 before invoking the runner. Use the same stage and chunk commands after formal authorization. Current evidence and configuration keep the queue sealed.
