# Credit Card Fraud Detection - Data Analysis & Machine Learning

Exploratory analysis, statistical testing, and a comparison of three machine learning models for detecting fraudulent credit card transactions in a highly imbalanced dataset (0.58% fraud).

**Tech:** Python, Pandas, NumPy, SciPy, Scikit-learn, Matplotlib

## Key results

Evaluated on **259,335 unseen transactions from the most recent period** (Mar-Jun 2020), using a time-based split (details below).

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic Regression | 0.968 | 0.252 | 0.373 | 0.575 | 0.452 |
| Random Forest | 0.996 | 0.870 | 0.880 | 0.778 | 0.826 |
| **Gradient Boosting** | **0.999** | **0.924** | **0.937** | **0.798** | **0.862** |

Best model (Gradient Boosting) on the test set: caught **1,228 of 1,538 fraud cases** (79.8% recall) with **83 false alarms** among 257,797 legitimate transactions.

> **Why not report accuracy?** Always predicting "legit" already scores 99.41% accuracy here. The model's 99.85% accuracy looks similar, so precision, recall, and PR-AUC are the honest measures for this problem.

| Precision-Recall curves | Confusion matrix (best model) |
|---|---|
| ![PR curves](outputs/figures/pr_curves.png) | ![Confusion matrix](outputs/figures/confusion_matrix.png) |

## Key findings from the analysis

- **Amount is the strongest signal.** Median fraud amount is **$396.50** vs **$47.28** for legitimate transactions. A random fraud transaction is larger than a random legit one 83.5% of the time.
- **Fraud concentrates in certain categories:** online shopping (1.76%), online misc (1.45%) and grocery POS (1.41%) vs 0.58% overall.
- **Fraud peaks late at night:** about 2.9% of transactions at 22:00-23:00 are fraud, vs 0.58% overall.
- **Distance between customer and merchant does not separate fraud** (p = 0.82, effect size 0.50 = no difference). I tested it because it is a common fraud feature; here it is not useful.
- **Statistical significance vs effect size:** with 1.3M rows nearly every test gives p ≈ 0, so I also report effect sizes (Cramer's V is 0.07 for category and 0.12 for hour: real but modest association).

| Fraud rate by category | Fraud rate by hour | Top model features |
|---|---|---|
| ![Category](outputs/figures/fraud_rate_by_category.png) | ![Hour](outputs/figures/fraud_rate_by_hour.png) | ![Features](outputs/figures/feature_importance.png) |

## Methodology

1. **Data:** 1,296,675 simulated card transactions (Jan 2019 - Jun 2020), 7,506 fraud cases, no missing values.
2. **Feature engineering:** log amount, hour, day of week, night flag, customer age at transaction, log city population, customer-to-merchant distance (haversine), merchant category, gender.
3. **Time-based split (60/20/20):** train on the oldest transactions, tune on the next, test on the newest. This mimics real use (train on the past, predict the future) and avoids the leakage a random split would create.
   - Train: 778,005 rows (Jan-Nov 2019) | Validation: 259,335 rows | Test: 259,335 rows (Mar-Jun 2020, 1,538 fraud)
4. **No leakage:** scaling and encoding are fitted on the training set only.
5. **Class imbalance:** handled with class weights, not by deleting data.
6. **Decision threshold** for each model is chosen on the **validation** set (maximising F1). The test set is used only once, for the final numbers.
7. **Models:** Logistic Regression (baseline), Random Forest, Histogram Gradient Boosting.
8. **Evaluation:** ROC-AUC, PR-AUC, precision, recall, F1, confusion matrix, permutation feature importance.

## Run it yourself

```bash
git clone https://github.com/ramanyadavone/fraud-detection-analysis.git
cd fraud-detection-analysis
pip install -r requirements.txt

python src/eda.py            # statistics + charts  -> outputs/
python src/train_models.py   # model comparison     -> outputs/
```

Without the full dataset, the scripts automatically use the included 30,000-row sample (runs in seconds; numbers will differ from those above). To reproduce the results in this README, download `fraudTrain.csv` into `data/` - see [`data/README.md`](data/README.md).

## Project structure

```
fraud-detection-analysis/
├── data/
│   ├── README.md                  # how to get the full dataset
│   └── sample_transactions.csv    # 30k-row random sample for quick runs
├── src/
│   ├── features.py                # loading + feature engineering
│   ├── eda.py                     # statistical tests + charts
│   └── train_models.py            # time-based split, 3 models, evaluation
├── outputs/
│   ├── figures/                   # all charts
│   └── results/                   # model_metrics.csv, eda_summary.json, model_summary.json
└── requirements.txt
```

## Limitations (please read)

- **The data is simulated** (Sparkov generator), not real bank data. Results show the method works, not how it would perform at a real bank. Fraud patterns in simulated data (e.g. the strong amount signal) can be cleaner than real fraud.
- **Single time-based split.** Results come from one train/validation/test split; I did not do repeated or rolling-window validation.
- **Limited tuning.** Hyperparameters were set to reasonable defaults, not searched.
- **Missed fraud.** The best model still misses about 20% of fraud cases (310 of 1,538 in the test period).
- **Not calibrated or deployed.** This is an analysis project, not a production system.

## Background

Started as a Foundations of Data Science course lab project and was rebuilt as a standalone project. The rebuild fixed three issues in the original version: it used an 800-row sample that was not random (only 20 fraud cases in its test set), a random train/test split on time-ordered data, and only a single model with no comparison.

## Author

Raman Yadav - [GitHub](https://github.com/ramanyadavone) | [LinkedIn](https://www.linkedin.com/in/raman-yadav-157354319/)
