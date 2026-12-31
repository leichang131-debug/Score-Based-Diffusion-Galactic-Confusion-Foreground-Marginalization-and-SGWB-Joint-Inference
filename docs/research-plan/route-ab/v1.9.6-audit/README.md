# Route A/B v1.9.6 reproducibility checks

These checks read the archived development evidence and deterministic or synthetic inputs. They use no server, model fitting or held-out observations. The [evidence register](../v1.9.6-evidence.md) identifies the baseline and limits.

## Replay

Run from this directory in a full checkout, including the archived evidence tarball. The archived run used Python 3.11 with NumPy 1.26.4. Node.js is only needed for the offline calculator check.

```sh
shasum -a 256 -c SHA256SUMS
python3 -B verify.py
node verify-dashboard.js
```

The Python verifier uses temporary output and sets native thread limits to one for each subprocess. It checks the local manifest, runs four programs, and compares their outputs to the committed JSON. Timings under cpu_ in the tail check vary by run. Formula checks allow relative floating-point differences of 1e-10 or absolute 1e-13 across math libraries. The internal mathematical inequalities must pass independently. This replay tolerance does not change any research threshold.

| Program | What the output establishes | Limit |
| --- | --- | --- |
| [centres.py](centres.py) | [52 centers](centres.json) from three pinned inputs, exact rational signs and common-scale optima, 13 strata and rank diagnostics | Archived interval arithmetic only. A numerical interval does not quantify sampling uncertainty. |
| [linear_checks.py](linear_checks.py) | [Nine positive definite tests](linear_checks.json), 771 sound-spectrum identities, two 1,001-point grids and a rejection case | No hardware timing, derivatives or certified full-band approximation. |
| [tail_stream.py](tail_stream.py) | [Exact synthetic intervals](tail_stream.json) against the original whole-center fixtures, restarts, ties and integer-rank edge case | All families at shallow depth, one probability and amplitude at full depth. Neither peak memory nor the full 48 CPU-hour qualification follows from retained state size. |
| [planning.py](planning.py) | [Recorded timings and conditional costs](planning.json), tier sizes, 12 workload cases, two early capacity checks | No authorized sample counts or measured end-to-end 90-day proposal rates. |

## Using the calculator

Open [schedule.html](schedule.html) locally in a browser. It works offline. Enter serial seconds per proposal and measured total throughput for concurrent pairs. The two phases are added. A pair processed in three configurations consumes three jobs, even when the scientific analysis clusters them by injection. Count extra confirmations, extensions, simulations and validation outside the displayed single-batch work as needed.

The [JavaScript test](verify-dashboard.js) checks the six presets against the Python totals, rate requirements and latest start minute. It also checks a missing throughput input. All dates refer to complete Beijing calendar days. The first window ends on 3 February and the final window on 18 February. The combined scenario uses the full interval including the 4 February review, whose cost must be allowed for separately.
