# Data Directory

This directory stores the **Credit Card Fraud Detection** dataset (`creditcard.csv`) used by the evaluation notebook and dashboard.

## Dataset Details

- **Source:** [Kaggle — Credit Card Fraud Detection (`mlg-ulb/creditcardfraud`)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (also mirrored identically as OpenML Dataset ID `1597`)
- **Total Records:** 284,807 transactions
- **Legitimate Transactions (`Class = 0`):** 284,315 (99.827%)
- **Fraudulent Transactions (`Class = 1`):** 492 (0.173%)
- **Features:** `Time`, `V1`–`V28` (anonymized PCA components), `Amount`
- **Target:** `Class` (`0` = Legitimate, `1` = Fraudulent)

## Obtaining the Dataset

### Option 1: Automatic Download via OpenML (Built into Notebook)
When you run `notebooks/Model_Evaluation_Analysis.ipynb`, if `data/creditcard.csv` is not already present, the notebook automatically fetches the exact authentic ULB dataset via `sklearn.datasets.fetch_openml(data_id=1597, as_frame=True)` and caches it to `data/creditcard.csv`.

### Option 2: Manual Download from Kaggle
If you prefer downloading directly from Kaggle (or if Kaggle authentication is required in your environment):
1. Visit [https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and sign in to your Kaggle account.
2. Click **Download** to download `creditcardfraud.zip`.
3. Extract `creditcard.csv` into this `data/` directory (`data/creditcard.csv`).

### Option 3: Kaggle CLI
If you have `~/.kaggle/kaggle.json` configured:
```bash
pip install kaggle
kaggle datasets download -d mlg-ulb/creditcardfraud -p data --unzip
```
