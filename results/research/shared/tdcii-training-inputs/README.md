# TDC II training inputs for Route A/B

The source is [Zenodo record 17538642](https://zenodo.org/records/17538642). The selected products are listed in acquisition order.

| Product | Bytes | Official MD5 |
| --- | ---: | --- |
| `TDCII2.8_EQ.h5` | 658,310,880 | `789a895e552a504b55357e6716cb4b2f` |
| `ComponentParameters.zip` | 4,943,555,411 | `bfcf4249b10d76cdacfd219d29318879` |
| `one_year_avg_transfer_function_data_equal.pkl` | 635,781 | `b63c24df69519072645079dc5f3760ea` |
| `one_year_avg_transfer_function_data_unequal.pkl` | 635,781 | `791b8b45fd14641b7869c4c752368624` |

The two selected archive members are under `ComponentParameters/TDCII1.1/` after extraction.

- `GB_Catalog_Alternative.npy` is the full source catalogue used by the official 1.1 GB generation notebook.
- `Bright_GB_Catalog_Alternative.npy` is the bright-source catalogue used by the official non-EQ 2.8 foreground notebook. That notebook subtracts its generated bright-source signal from the full 1.1 GB time series. The public EQ foreground notebook is a placeholder, and the EQ combination notebook reads a pre-generated EQ foreground. A separate waveform-and-injection run is required to validate an EQ source-level reconstruction.

[Full catalogue generation notebook](https://github.com/TriangleDataCenter/TDCII_Training_Sets/blob/main/Scripts/TDCII1.1/GB.ipynb) · [Non-EQ foreground notebook](https://github.com/TriangleDataCenter/TDCII_Training_Sets/blob/main/Scripts/TDCII2.8/Foreground.ipynb) · [EQ combination notebook](https://github.com/TriangleDataCenter/TDCII_Training_Sets/blob/main/Scripts/TDCII2.8_EQ/Combination.ipynb)

## Reproduce the acquisition and checks

Run from the repository root. The downloader requires Python 3 and curl. Structural checks use the existing TaijiSGWB Python environment with NumPy and h5py, plus the pinned Triangle-Simulator orbit files.

```sh
python3 scripts/reproduction/download-tdcii-training-inputs.py
environments/taiji-sgwb/.venv/bin/python scripts/reproduction/check-tdcii-training-inputs.py
```

The downloader compares the pinned sizes and MD5 values with the release API. Large files use validated HTTP ranges and are published under their original names after their complete MD5 passes. Selected ZIP members are read through the ZIP CRC check and get independent SHA-256 values. Use `--verify-only` and `--raw` to recheck a copy at a different data root.

- [Download manifest](manifest.json) records verified file sizes and hashes.
- [Structural validation](validation.json) records the HDF5 dataset paths, shapes, dtypes and finite-value checks, the observation time step and component closure, the source catalogue columns and ranges, both transfer-function frequency grids and field structures, and the pinned EQ orbit coverage.

## Local validation results

- The EQ file has 40 HDF5 datasets under `data` and `spectra`. XYZ and all three component arrays have shape `(3, 6311629)`; the time axis runs from 0 to 31,558,140 s at 5 s cadence. All numeric datasets are finite. The published sum `noise + sgwb + foreground` reproduced XYZ exactly using the combination notebook's addition order.
- The full and bright catalogues have 45,798,127 and 18,984 rows, respectively; both have nine finite numeric columns. The reported counts describe the distributed files before analysis-band selection and bright-source subtraction.
- Each annual transfer table contains 1,000 frequencies from `1e-5` to `0.1` Hz, with finite XYZ and AET responses and six-link ACC/OMS entries. The official annual tables and the likelihood's separate segment covariance are distinct products.

Raw files are staged under `data/raw/tdcii-training/` on the Mac and `/home/disk/sgwb-research/data/tdcii-training/` on the A800 server. The [A800 staging report](server-verification.json) confirms that the server recomputed all four release hashes, independently extracted both catalogues and matched their SHA-256 values to the local manifest. The official data provide an observational and component benchmark. The controlled ten-parameter experiment uses its own injection contract and requires the subsequent source-level waveform validation.
