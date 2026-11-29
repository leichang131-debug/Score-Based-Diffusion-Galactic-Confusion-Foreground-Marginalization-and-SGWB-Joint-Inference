# Route A P1.4 — Detached white dwarf binary catalogue check

The Sangria v2 training file passed a full detached-source catalogue scan and a two-source Taiji response test. The source input is `/sky/dgb/cat`, with 26,000,000 rows. The original HDF5 stays in ignored data storage. Its size, official MD5 and local SHA-256 were independently rechecked. [Dataset and checksum](https://zenodo.org/records/7132178) · [Executable configuration](../../../../configs/research/shared/catalogue.json) · [Verification report](verification.json)

| Field | Meaning and units |
| --- | --- |
| `Name` | Integer catalogue identifier. The immutable file hash and zero-based row give an unambiguous index for a repeatable pilot. |
| `Amplitude` | Dimensionless source-frame strain amplitude. Apply inclination factors when constructing the two polarizations. |
| `Frequency`, `FrequencyDerivative` | Initial gravitational-wave frequency in Hz and first derivative in Hz/s, respectively. The HDF5 labels the latter `Hz2`. |
| `EclipticLongitude`, `EclipticLatitude` | Barycentric ecliptic angles in radians. |
| `Inclination`, `InitialPhase`, `Polarization` | Inclination, initial GW phase and polarization angles in radians. |

All eight floating-point fields were finite across the complete detached table. The scan checked frequency and amplitude positivity, catalogue ranges and the frequency after 360 days of linear chirp. The waveform uses the signs of the Sangria manual's source-frame convention, with phase `2*pi*f0*t + pi*fdot*t**2 - phi0` and the catalogue polarization passed to Triangle's ecliptic basis rotation. Frequency and phase refer to Sangria's initial SSB time. The pilot associates it with the Taiji campaign's relative time zero and carries phase across segments with the global offset for each day. Absolute calendar-epoch alignment is not established. [Sangria waveform conventions](https://lisa-ldc.lal.in2p3.fr/static/data/pdf/LDC-manual-Sangria.pdf) · [Waveform adapter](../../../../src/sgwb_diffusion/physics/dwd.py)

## Coverage and foreground scope

- Initial frequencies span **0.08869–42.96794 mHz**. After a linear 360-day evolution the maximum is **43.05373 mHz**. All scanned source frequencies stay below the Taiji sampling Nyquist frequency of 200 mHz under this chirp model.
- **23,386,284** sources start inside the nominal 0.1–150 mHz band. **23,386,273** start inside that band and outside the notch intervals. These are counts of initial frequencies. Apply the PE mask after projecting and transforming the data so that source drift, sidebands and leakage can contribute across edges.
- **1,712 of the 3,419** retained PE bins are above the highest catalogue initial frequency. These bins cannot be filled by assigning direct source carriers from the catalogue. For P1.5, define supported calibration bands and identify empty or sparsely populated bands explicitly before computing weights. Expanding the generation support or changing the controlled foreground model is a separate choice. Guard-band widths for a reduced source pool require convergence tests in P2.
- The controlled first experiment retains detached sources within the chosen simulation support regardless of brightness. The pilot chooses the largest catalogue amplitude in each of two specified intervals to make the response check easy to measure. A subtraction threshold would require a Taiji detectability model. The interacting and verification-binary groups remain separate from the detached pool.

## Taiji interface check

Two catalogue rows at approximately 1.795 and 3.391 mHz were evaluated independently and together on days 1 and 360, using the hashed equal-arm orbit files from `fit_081`. The noise-free test used the pinned simulator's link response, proper-time-to-TCB conversion, second-generation Michelson combinations, and P1.3 preprocessing. Each XYZ output was finite and nonzero with shape `(34560, 3)`. Each spectral peak was within one FFT bin of the expected source frequency. The coherent two-source result agreed with the sum of the individual XYZ responses to a relative peak error of at most `2.13e-15`. The waveform also matched at a common SSB time represented in adjacent segments. The supplied LISA TDI records were used only to check the original dataset timing metadata. This check establishes the small-source interface under Taiji geometry.

With the author orbit data and the pinned Sangria file available, run from the repository root.

```sh
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/sgwb-p13-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/shared/verify-dwd-catalogue.py
```
