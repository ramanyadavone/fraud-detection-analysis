"""Exploratory data analysis + statistical tests.

Usage:
    python src/eda.py                       # uses data/fraudTrain.csv if present, else the sample
    python src/eda.py --data path/to.csv --out outputs
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu

from features import NUMERIC_FEATURES, TARGET, load_transactions, resolve_data_path

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10})
LEGIT, FRAUD = "#4C72B0", "#C44E52"


def mannwhitney_auc(fraud_vals, legit_vals):
    """Mann-Whitney U test + 'probability a random fraud value exceeds a random legit value'.
    0.5 = no difference; far from 0.5 = strong separation. Effect size, unlike a p-value,
    does not shrink to zero just because the dataset is large."""
    u, p = mannwhitneyu(fraud_vals, legit_vals, alternative="two-sided")
    return float(u / (len(fraud_vals) * len(legit_vals))), float(p)


def cramers_v(table):
    chi2, p, dof, _ = chi2_contingency(table)
    n = table.to_numpy().sum()
    v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))
    return float(chi2), float(p), int(dof), float(v)


def main(data_path, out_dir):
    out = Path(out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "results").mkdir(parents=True, exist_ok=True)

    df = load_transactions(data_path)
    fraud, legit = df[df[TARGET] == 1], df[df[TARGET] == 0]
    summary = {
        "rows": len(df),
        "date_range": [str(df.timestamp.min()), str(df.timestamp.max())],
        "fraud_count": int(df[TARGET].sum()),
        "fraud_rate_pct": round(100 * df[TARGET].mean(), 3),
        "missing_values": int(df.isna().sum().sum()),
    }

    # ---- Statistical tests -------------------------------------------------
    tests = {}
    for col in ["amt", "distance_km", "age"]:
        auc, p = mannwhitney_auc(fraud[col].to_numpy(), legit[col].to_numpy())
        tests[col] = {
            "median_fraud": round(float(fraud[col].median()), 2),
            "median_legit": round(float(legit[col].median()), 2),
            "mannwhitney_p": p,
            "prob_fraud_value_higher": round(auc, 3),
        }
    for col in ["category", "hour", "gender"]:
        chi2, p, dof, v = cramers_v(pd.crosstab(df[col], df[TARGET]))
        tests[f"{col}_vs_fraud"] = {"chi2": round(chi2, 1), "p": p, "dof": dof,
                                    "cramers_v": round(v, 3)}
    summary["tests"] = tests

    rate_cat = (df.groupby("category")[TARGET].agg(["mean", "sum", "count"])
                  .sort_values("mean", ascending=False))
    rate_hour = df.groupby("hour")[TARGET].mean()
    summary["fraud_rate_by_category_pct"] = (100 * rate_cat["mean"]).round(2).to_dict()
    summary["top_fraud_hours"] = (100 * rate_hour.sort_values(ascending=False).head(5)).round(2).to_dict()

    # ---- Figures -----------------------------------------------------------
    # 1. Amount distribution (log x-axis because amounts are heavily right-skewed)
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.logspace(0, np.log10(df["amt"].max()), 50)
    ax.hist(legit["amt"].clip(lower=1), bins=bins, alpha=0.6, color=LEGIT,
            density=True, label="Legit")
    ax.hist(fraud["amt"].clip(lower=1), bins=bins, alpha=0.6, color=FRAUD,
            density=True, label="Fraud")
    ax.set_xscale("log")
    ax.set(xlabel="Transaction amount ($, log scale)", ylabel="Density",
           title="Amount distribution: fraud vs legit")
    ax.legend()
    fig.tight_layout(); fig.savefig(out / "figures/amount_distribution.png"); plt.close(fig)

    # 2. Fraud rate by category
    fig, ax = plt.subplots(figsize=(7, 4.5))
    (100 * rate_cat["mean"]).sort_values().plot.barh(ax=ax, color=FRAUD)
    ax.axvline(100 * df[TARGET].mean(), color="black", ls="--", lw=1, label="Overall rate")
    ax.set(xlabel="Fraud rate (%)", ylabel="", title="Fraud rate by merchant category")
    ax.legend()
    fig.tight_layout(); fig.savefig(out / "figures/fraud_rate_by_category.png"); plt.close(fig)

    # 3. Fraud rate by hour
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(rate_hour.index, 100 * rate_hour.values, color=FRAUD)
    ax.set(xlabel="Hour of day", ylabel="Fraud rate (%)",
           title="Fraud rate by hour of day", xticks=range(0, 24, 2))
    fig.tight_layout(); fig.savefig(out / "figures/fraud_rate_by_hour.png"); plt.close(fig)

    # 4. Monthly trend
    monthly = df.set_index("timestamp")[TARGET].resample("MS").agg(["mean", "count"])
    monthly = monthly[monthly["count"] > 0]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(monthly.index, 100 * monthly["mean"], marker="o", color=FRAUD)
    ax.set(ylabel="Fraud rate (%)", title="Monthly fraud rate")
    fig.autofmt_xdate(); fig.tight_layout()
    fig.savefig(out / "figures/monthly_fraud_rate.png"); plt.close(fig)

    # 5. Correlation heatmap
    cols = NUMERIC_FEATURES + [TARGET]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, label="Pearson correlation")
    ax.set_title("Correlation of numeric features")
    fig.tight_layout(); fig.savefig(out / "figures/correlation_heatmap.png"); plt.close(fig)

    (out / "results/eda_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    main(resolve_data_path(a.data), a.out)
