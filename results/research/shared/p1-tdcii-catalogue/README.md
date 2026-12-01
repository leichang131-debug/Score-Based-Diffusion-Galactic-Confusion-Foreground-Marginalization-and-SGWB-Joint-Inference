# P1-TDCII.3 — source fields and reference epoch

**Pass for the controlled TDC II injection interface.** The [catalogue contract](../../../../configs/research/shared/tdcii-gb-catalogue.json), [official notebook review](source-review.json), and [verification record](verification.json) fix the row format and phase convention. Source identity is the archive-member SHA-256 and zero-based row number. The full catalogue has 45,798,127 rows and the bright catalogue has 18,984 rows.

| Column (zero-based) | Quantity | Unit | Triangle input |
| ---: | --- | --- | --- |
| 0 | Strain amplitude | Dimensionless | `A` |
| 1 | GW frequency at the reference epoch | Hz | `f0` |
| 2 | First frequency derivative | Hz/s | `fdot0` |
| 3 | Numerically consistent with the second frequency derivative | Hz/s² | Derived internally |
| 4 | Inclination | rad | `inclination` |
| 5 | Initial GW phase | rad | `phase0` |
| 6 | Sky longitude in the ecliptic-frame convention of the supplied orbit | rad | `longitude` |
| 7 | Sky latitude in the same frame | rad | `latitude` |
| 8 | Polarization angle | rad | `psi` |

Both official generation notebooks pass the same eight columns directly to `TDIFlyGB`. Column 3 was checked on every row in the two files against Triangle's internally derived `(11/3) * fdot0**2 / f0`; its maximum measured relative difference was zero. The adapter preserves all eight input values, including the amplitude and the sign of the initial phase.

## Time and phase

The two official notebooks pass a 5 s grid beginning at zero as `tcb_times`. In the pinned `TDIFlyGB`, the source phase is the catalogue phase plus the frequency polynomial in those TCB seconds. Therefore `phase0`, `f0`, and `fdot0` are evaluated at zero on that simulation coordinate. Record the catalogue phase reference, the orbit grid start argument, and the published HDF5 time origin separately. The absolute calendar/Julian epoch of the catalogue phase is unresolved. The controlled injection uses the relative simulation origin and supplies monotonically increasing global TCB seconds across blocks.

The public EQ foreground notebook is a placeholder. The documented field and phase interface supports controlled injections on the published EQ orbit. The precise source selection and phase realization behind the released EQ foreground remain unverified.

[Official full-catalogue generation](https://github.com/TriangleDataCenter/TDCII_Training_Sets/blob/main/Scripts/TDCII1.1/GB.ipynb) · [Official non-EQ bright-source generation](https://github.com/TriangleDataCenter/TDCII_Training_Sets/blob/main/Scripts/TDCII2.8/Foreground.ipynb) · [Official EQ foreground notebook](https://github.com/TriangleDataCenter/TDCII_Training_Sets/blob/main/Scripts/TDCII2.8_EQ/Foreground.ipynb) · [Pinned Triangle implementation](https://github.com/TriangleDataCenter/Triangle-Simulator/blob/ab796358e9a36c8987f6bb53a97230d603bfdfd5/Triangle/TDIFly.py)

## Waveform interface check and replay

Two rows per catalogue were evaluated with the pinned EQ orbit and Triangle's `X2/Y2/Z2` response on 512 samples spanning the first midnight. The resulting array has shape `(3, 4, 512)` and is elementwise identical to a direct application of the official column indices. Each probe has a finite, nonzero response. The actual Triangle phase agrees with independent polynomial evaluation to within `1.82e-12 rad`; resetting the block clock would move the wrapped starting phases by up to `0.663 rad` in this probe.

The test explicitly uses `drop_points=1`. In the pinned time-domain method, `drop_points=0` makes the trailing slice start at zero and clears the series. P1-TDCII.4 will validate the required delay coverage and the choice of crop for subsequent simulations.

```sh
MPLCONFIGDIR=/tmp/tdcii-p13-mpl \
  environments/tdc/.venv/bin/python scripts/research/shared/verify-tdcii-gb-catalogue.py
```
