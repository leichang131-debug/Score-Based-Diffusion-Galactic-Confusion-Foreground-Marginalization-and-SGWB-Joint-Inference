# P6.6.6 final results from the five A800 retries

The five attempts reached the registered first budget of four chains of 12,288
steps. Independent verification reproduced all five failures and confirmed
that none qualified for extension. The audit and complete, unthinned NPZ are
stored together under each attempt's `formal/` directory. The [archive
manifest](archive.json) binds them by SHA-256 to the original server audit,
the verification receipt, the proposal and the run log.

| Attempt | Full likelihood calls | Cumulative sampler wall time (s) | Max rank Rhat | Min bulk ESS | Min tail ESS |
| --- | ---: | ---: | ---: | ---: | ---: |
| [G B-linear](../../G-B-linear-retry-20261208-tail/formal) | 49,156 | 11,129.730 | 1.0513 | 74.2 | 22.2 |
| [G B-affine-VP](../../G-B-affine-VP-retry-20261208/formal) | 49,156 | 11,084.092 | 1.0153 | 271.8 | 44.3 |
| [P B-affine-VP](../../P-B-affine-VP-retry-20261208/formal) | 49,156 | 11,103.634 | 1.0324 | 170.6 | 35.0 |
| [G Hybrid](../../G-Hybrid-retry-20261208/formal) | 49,156 | 16,627.844 | 1.3115 | 10.4 | 8.3 |
| [P Hybrid](../../P-Hybrid-retry-20261208/formal) | 49,156 | 16,597.320 | 1.1393 | 21.3 | 8.7 |

The recorded totals are 245,780 full calls and 66,542.620 job-seconds.
Concurrent job times are additive compute records. Campaign elapsed time
depends on overlap. The recorded times cover the formal sampler invocations
and exclude proposal development, the pilot, transfer and independent
verification. Both the final checkpoint's timer and the completed audit's
timer are preserved.

The formal verifier also checks the exact pilot replay and, on historical
extended runs, recomputes the first-budget gate and checks that the extended
chain preserves the original prefix. Five earlier passes were reverified
under this interface. The ledger remains at five passed, five failed and
thirty pending. The first pair's core comparison remains at three of four.

## Reuse the verification and RNG interfaces

From the repository root, use the environment with the pinned diagnostic
dependencies and `PYTHONPATH=src`. For historical receipts, extract the exact
sampler source from Git. The five archived failures use this source:

```sh
git show 02dd781ea056435a4751c9a7b5b5316bc96bbfdb:scripts/research/route-b/sample-tdcii-p66.py > /tmp/p66-historical-sampler.py
evidence=results/research/route-b/p66-tdcii
attempt=results/research/route-b/p66-tdcii-first-fit/G-B-linear-retry-20261208-tail
python scripts/research/route-b/verify-tdcii-p66-retry.py \
  --audit "$attempt/formal/audit.json" --admission "$evidence/admission.json" \
  --target "$evidence/targets/G-B-linear.json" --observation "$evidence/observation" \
  --proposal "$attempt/proposal.json" --sampler /tmp/p66-historical-sampler.py
```

The verifier writes `verification-receipt.json` beside the audit on successful
verification. Its `passed` field reports the sampling decision, which is false
for each of these verified failures. The formal ledger and paired comparison
require valid receipts for accepted draws. An extension requires a verified
first-budget receipt and an intact checkpoint prefix.

For a new retry, fit the proposal with `fit-tdcii-p66-retry.py --seed` and record
that master under `proposal_fit`. After the proposal is frozen, set
`P66_RNG_PLAN` to the path of a JSON plan with the following fields:

```json
{
  "version": 1,
  "attempt": "unique-attempt-name",
  "target_sha256": "<admitted target JSON SHA-256>",
  "proposal_sha256": "<frozen proposal JSON SHA-256>",
  "proposal_fit": 2606910,
  "pilot": 2606911,
  "production": 2606912,
  "confirmation": {"confirm-1": 2606913, "confirm-2": 2606914}
}
```

The numbers are illustrative. Register fresh masters per attempt and reserve
confirmation masters before inspecting their chains. The retry runner defaults
to the production stream. Set `P66_STREAM=confirm-1` or `confirm-2` and use a
separate run directory for each confirmation, with the same frozen plan,
proposal and target. Initialization and transitions have separate keys for
each of the four chains. A resumed run requires the same identity and restores
the saved bit generator states. Confirmation chains are tracked separately from
the production fit used in paired summaries.

The [interface validation](interface-validation.json) records the local exact
restart test with a new RNG plan and checks for missing and stale receipts,
overlapping masters and invalid bindings. The replay matched at step 1,024.
That test pilot failed the original lowest peak-frequency crossing gate, so it
issued a verified failure. These five historical runs retain their original RNG
identities. Fresh formal confirmations remain part of the next sampling cycle.
