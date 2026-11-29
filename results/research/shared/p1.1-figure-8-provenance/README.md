# Route A P1.1 — Figure 8 provenance

The three original Gaussian reference cases are traced from their generation driver to the full-model posterior, with separate records for the author archive and the fresh A800 runs. The audit was run on 2026-11-29 against research repository commit `e6556b0e737b97a8726026b4f76614b77d40c5ba` and upstream snapshot `e5ebd75639c3433717ff2cafe52e7f2f5a3f34bb` (imported in `6f52f38`). [Pinned source](../../../../external/taiji-sgwb-time-domain/) · [Machine-readable audit](audit.json)

| Fit | Generation and covariance configuration | Archived likelihood check | Verified fresh posterior | Verified author posterior |
| --- | --- | --- | ---: | ---: |
| `fit_079` | Static equal-arm FD, `build-fd-equal`, seed `2026060255` | PASS, absolute error 2.68e-6 | 5,926 × 10 | 5,664 × 10 |
| `fit_081` | Equal-arm TD, `build-td-equal`, seed `2026069815` | PASS, absolute error 2.92e-6 | 5,615 × 10 | 5,921 × 10 |
| `fit_083` | Unequal-arm TD, `build-td-unequal`, seed `2026069415` | PASS, absolute error 5.36e-7 | 5,581 × 10 | 5,743 × 10 |

All three use the full XYZ model and 360 segments. The fresh runs use `nlive=1000`, `dlogz=0.1`, `walks=64` and sampler seed `20261017`, confirmed in the fresh posterior HDF5 files. The JSON records the generation input and response/noise table paths from the pinned inference manifest, the actual fitted bundle path from the A800 command, and the SHA-256 agreement between the campaign and runtime records. The audit rehashed the four production archives, the extracted fresh posteriors, the local author posteriors and the plotted outputs. It also checked finite fresh draws and the two external links back to each fitted bundle. [Production archives and runtime records](../../../taiji-sgwb-time-domain/formal-sampling/README.md) · [Pinned inference manifest](../../../../external/taiji-sgwb-time-domain/reference/inference_manifest.json)

The fit entry is upstream `infer.py`. The author Figure 8 replay uses the upstream Figure 8 plotting cell and archived full/null posteriors. The fresh overlay uses the fresh posterior files and the paper's plotting conventions. The fresh overlay omits Bayes factors. [Author replay](../../../taiji-sgwb-time-domain/reference-replay/README.md) · [Fresh figures and comparison](../../../taiji-sgwb-time-domain/formal-sampling/posterior-figures/README.md) · [Fresh plotting entry](../../../../scripts/reproduction/taiji-sgwb-time-domain/plot-fresh-figure-8.py)

## Input availability and P1.1 status

| Fit | Current storage check |
| --- | --- |
| `fit_079` | A same-name local bundle exists, with a different SHA-256 from the production record. Its observed hash and size are in the audit. |
| `fit_081` | The production bundle is absent from the local upstream data tree. The locally verified author posterior is a separate artifact. |
| `fit_083` | The production bundle is absent from the local upstream data tree. |

Production bundle paths and hashes for all three are recorded from the A800 evidence. The A800 closed the SSH connection during the read-only check, so current server availability remains unverified. **Three-case provenance is verified. The P1.1 acceptance item requiring a currently readable `fit_081` production input is pending.** Once the bundle is available, check its production hash and reopen the required datasets before the formal likelihood comparison. Historical truth-likelihood checks describe the earlier production runs.

Run the audit from the repository root. Use `--bundle-root` to check a restored production data tree rooted at a directory containing `data/`.

```sh
environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/shared/audit-figure-8-provenance.py
```

## Route A follow-on

Start the source-population P scenario with `fit_081`'s equal-arm time-domain response, and then extend it to the unequal-arm time-domain response. For the static equal-arm frequency-domain case, a candidate P input is the Fourier representation of coherently summed DWD waveforms evaluated under the static equal-arm geometry and TDI convention. Check the transformation and retained frequency bins against a small direct calculation before admitting that case to a three-configuration P overlay. The archived chains are the original Gaussian reference.
