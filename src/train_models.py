"""Train and compare fraud-detection models with a leakage-safe, time-based split.

Why a time-based split? In real life a fraud model is trained on the past and used on
the future. A random split would let the model "see" transactions from the same days it
is tested on, which makes results look better than they would be in practice.

Split (by time, oldest -> newest):  60% train | 20% validation | 20% test
 - train: fit the models
 - validation: choose each model's decision threshold (maximise F1)
 - test: report final metrics ONCE, never used for tuning

Usage:
    python src/train_models.py
    python src/train_models.py --data path/to.csv --out outputs
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from features import (CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET,
                      load_transactions, resolve_data_path)

SEED = 42
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10})


def best_f1_threshold(y_true, scores):
    p, r, thr = precision_recall_curve(y_true, scores)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(thr[np.argmax(f1)])


def main(data_path, out_dir):
    out = Path(out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "results").mkdir(parents=True, exist_ok=True)

    df = load_transactions(data_path)          # already sorted by time
    n = len(df)
    i_val, i_test = int(0.6 * n), int(0.8 * n)
    train, val, test = df.iloc[:i_val], df.iloc[i_val:i_test], df.iloc[i_test:]
    split_info = {
        name: {"rows": len(d), "fraud": int(d[TARGET].sum()),
               "fraud_rate_pct": round(100 * d[TARGET].mean(), 3),
               "from": str(d.timestamp.min().date()), "to": str(d.timestamp.max().date())}
        for name, d in [("train", train), ("validation", val), ("test", test)]
    }
    print(json.dumps(split_info, indent=2))

    # Preprocessing is fitted on TRAIN only, then applied to val/test (no leakage).
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         CATEGORICAL_FEATURES),
    ])
    feats = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X_train = prep.fit_transform(train[feats]).astype(np.float32)
    X_val = prep.transform(val[feats]).astype(np.float32)
    X_test = prep.transform(test[feats]).astype(np.float32)
    names = [s.split("__", 1)[1] for s in prep.get_feature_names_out()]
    y_train, y_val, y_test = (train[TARGET].to_numpy(), val[TARGET].to_numpy(),
                              test[TARGET].to_numpy())

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=SEED),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=12, min_samples_leaf=10, max_samples=0.25,
            class_weight="balanced_subsample", n_jobs=-1, random_state=SEED),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.1, random_state=SEED),
    }

    rows, test_scores = [], {}
    for name, model in models.items():
        t0 = time.time()
        if name == "Gradient Boosting":
            model.fit(X_train, y_train,
                      sample_weight=compute_sample_weight("balanced", y_train))
        else:
            model.fit(X_train, y_train)
        val_scores = model.predict_proba(X_val)[:, 1]
        scores = model.predict_proba(X_test)[:, 1]
        thr = best_f1_threshold(y_val, val_scores)      # chosen on validation only
        pred = (scores >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        test_scores[name] = scores
        rows.append({
            "model": name,
            "roc_auc": roc_auc_score(y_test, scores),
            "pr_auc": average_precision_score(y_test, scores),
            "threshold": thr, "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / max(prec + rec, 1e-12),
            "accuracy": (tp + tn) / len(y_test),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "fit_seconds": round(time.time() - t0, 1),
        })
        print(f"{name}: done in {time.time() - t0:.0f}s")

    baseline_acc = 1 - y_test.mean()
    metrics = pd.DataFrame(rows).round(4)
    metrics.to_csv(out / "results/model_metrics.csv", index=False)
    print(metrics.to_string(index=False))
    print(f"\nBaseline 'always predict legit' accuracy on test: {baseline_acc:.4f}")

    best = metrics.sort_values("pr_auc", ascending=False).iloc[0]
    best_name = best["model"]

    # ---- Figures -----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name, s in test_scores.items():
        p, r, _ = precision_recall_curve(y_test, s)
        ax.plot(r, p, label=f"{name} (PR-AUC {average_precision_score(y_test, s):.2f})")
    ax.axhline(y_test.mean(), color="gray", ls="--", lw=1, label="Random guess")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curves (test set)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "figures/pr_curves.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name, s in test_scores.items():
        fpr, tpr, _ = roc_curve(y_test, s)
        ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y_test, s):.3f})")
    ax.plot([0, 1], [0, 1], color="gray", ls="--", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title="ROC curves (test set)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "figures/roc_curves.png"); plt.close(fig)

    cm = np.array([[best["tn"], best["fp"]], [best["fn"], best["tp"]]], dtype=int)
    fig, ax = plt.subplots(figsize=(4.8, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["Legit", "Fraud"]); ax.set_yticks([0, 1], ["Legit", "Fraud"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=13,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set(xlabel="Predicted", ylabel="Actual",
           title=f"Confusion matrix - {best_name}\n(test set, tuned threshold)")
    fig.tight_layout(); fig.savefig(out / "figures/confusion_matrix.png"); plt.close(fig)

    # Permutation importance of the best model on a test subsample
    rng = np.random.RandomState(SEED)
    idx = rng.choice(len(y_test), size=min(60000, len(y_test)), replace=False)
    pi = permutation_importance(models[best_name], X_test[idx], y_test[idx],
                                scoring="average_precision", n_repeats=3,
                                random_state=SEED, n_jobs=1)
    imp = pd.Series(pi.importances_mean, index=names).sort_values().tail(10)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    imp.plot.barh(ax=ax, color="#55A868")
    ax.set(xlabel="Drop in PR-AUC when feature is shuffled",
           title=f"Top features - {best_name}")
    fig.tight_layout(); fig.savefig(out / "figures/feature_importance.png"); plt.close(fig)

    (out / "results/model_summary.json").write_text(json.dumps({
        "split": split_info, "best_model_by_pr_auc": best_name,
        "baseline_always_legit_accuracy": round(baseline_acc, 4),
        "top_features": imp.sort_values(ascending=False).round(4).to_dict(),
    }, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    main(resolve_data_path(a.data), a.out)
