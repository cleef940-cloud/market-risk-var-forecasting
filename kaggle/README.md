# Kaggle notebook

1. Replace `KAGGLE_USERNAME` in `kernel-metadata.json` with your Kaggle username.
2. Keep internet enabled. The notebook installs `arch` and `yfinance` if needed and downloads SPY, TLT, GLD and EFA prices.
3. No Kaggle dataset is required. If you prefer an offline attachment, upload `data/etf_adjusted_close.csv` and `data/vixcls_fred.csv`; the notebook looks under `/kaggle/input` before calling the live APIs.
4. Push with the Kaggle API from this folder after copying the notebook next to the metadata file, or set `code_file` to the notebook path you upload.

```bash
kaggle kernels push -p kaggle
```
