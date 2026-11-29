# Data

| File | Size | In repo? | Purpose |
|---|---|---|---|
| `sample_transactions.csv` | 30,000 rows (~2 MB) | Yes | Random sample (`random_state=42`) of the full file, keeping only the columns the code uses. Lets anyone run the code in seconds. Numbers will differ slightly from the full-data results. |
| `fraudTrain.csv` | ~1.29M rows, ~350 MB | **No** (too big for GitHub) | The full dataset used for all reported results. |

## Getting the full dataset

The full data is the Kaggle dataset **"Credit Card Transactions Fraud Detection Dataset"** (file `fraudTrain.csv`):
https://www.kaggle.com/datasets/kartik2112/fraud-detection

Download `fraudTrain.csv` and place it in this `data/` folder.

> The transactions in this dataset are **simulated** (generated with the Sparkov data generator), not real bank data.
> Results show the methodology works; they should not be read as real-world fraud-detection performance.
