"""
Experiments for imbalanced data and validation stability.

1) Data leakage: SMOTE before vs after the train/test split.
2) Hold-out vs Stratified K-Fold on the Wine dataset.

Run: python experiment.py

Outputs:
  results/exp1_bar.png
  results/exp2_lines.png
  results/results.json
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.datasets import load_wine, make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.tree import DecisionTreeClassifier

RESULTS = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS, exist_ok=True)


def experiment_1():
    """SMOTE on all data (wrong) vs SMOTE only on train (right)."""
    X, y = make_classification(n_samples=5000, weights=[0.95], random_state=42)

    # Wrong: SMOTE on all data, then split.
    X_res, y_res = SMOTE(random_state=42).fit_resample(X, y)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_res, y_res, test_size=0.2, stratify=y_res, random_state=42
    )
    m1 = RandomForestClassifier(random_state=42).fit(X_tr, y_tr)
    p1 = m1.predict(X_te)
    wrong = {
        "accuracy": accuracy_score(y_te, p1),
        "recall": recall_score(y_te, p1),
        "f1": f1_score(y_te, p1),
    }
    wrong_size = len(y_te)
    wrong_pos = int(y_te.sum())

    # Right: split first, then SMOTE only on train.
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_tr2, y_tr2 = SMOTE(random_state=42).fit_resample(X_tr, y_tr)
    m2 = RandomForestClassifier(random_state=42).fit(X_tr2, y_tr2)
    p2 = m2.predict(X_te)
    right = {
        "accuracy": accuracy_score(y_te, p2),
        "recall": recall_score(y_te, p2),
        "f1": f1_score(y_te, p2),
    }
    right_size = len(y_te)
    right_pos = int(y_te.sum())

    labels = ["Accuracy", "Recall", "F1"]
    a = [wrong["accuracy"], wrong["recall"], wrong["f1"]]
    b = [right["accuracy"], right["recall"], right["f1"]]
    x = np.arange(3)
    w = 0.36
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - w / 2, a, w, label="SMOTE on all data (wrong)", color="#B91C1C")
    ax.bar(x + w / 2, b, w, label="SMOTE on train only (right)", color="#0F4C81")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score on test")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for i, v in enumerate(a):
        ax.text(i - w / 2, v + 0.02, f"{v:.3f}", ha="center")
    for i, v in enumerate(b):
        ax.text(i + w / 2, v + 0.02, f"{v:.3f}", ha="center")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS, "exp1_bar.png"), dpi=200)
    plt.close(fig)

    return (
        wrong,
        right,
        {"wrong": (wrong_size, wrong_pos), "right": (right_size, right_pos)},
    )


def experiment_2():
    """Hold-out vs Stratified K-Fold on Wine, 10 seeds."""
    Xw, yw = load_wine(return_X_y=True)
    hold, kf_mean = [], []
    for seed in range(10):
        Xtr, Xte, ytr, yte = train_test_split(
            Xw, yw, test_size=0.2, stratify=yw, random_state=seed
        )
        tree = DecisionTreeClassifier(random_state=42).fit(Xtr, ytr)
        hold.append(float(tree.score(Xte, yte)))
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        scores = cross_val_score(
            DecisionTreeClassifier(random_state=42), Xw, yw, cv=cv
        )
        kf_mean.append(float(scores.mean()))

    def stats(v):
        return {
            "min": float(min(v)),
            "max": float(max(v)),
            "mean": float(np.mean(v)),
            "std": float(np.std(v)),
        }

    s1, s2 = stats(hold), stats(kf_mean)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(range(10), hold, "o-", color="#D97706", label="Hold-out 80/20")
    ax.plot(range(10), kf_mean, "s-", color="#0D9488", label="Stratified K-Fold 5")
    ax.set_xticks(range(10))
    ax.set_xlabel("seed")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.5, 1.02)
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS, "exp2_lines.png"), dpi=200)
    plt.close(fig)

    return hold, kf_mean, s1, s2


def main():
    wrong, right, sizes = experiment_1()
    hold, kf_mean, s1, s2 = experiment_2()

    out = {
        "experiment_1": {
            "wrong": {k: round(v, 4) for k, v in wrong.items()},
            "right": {k: round(v, 4) for k, v in right.items()},
            "test_size_wrong": sizes["wrong"][0],
            "positives_in_test_wrong": sizes["wrong"][1],
            "test_size_right": sizes["right"][0],
            "positives_in_test_right": sizes["right"][1],
        },
        "experiment_2": {
            "hold_out": [round(v, 4) for v in hold],
            "k_fold": [round(v, 4) for v in kf_mean],
            "hold_out_stats": {k: round(v, 4) for k, v in s1.items()},
            "k_fold_stats": {k: round(v, 4) for k, v in s2.items()},
        },
    }

    with open(os.path.join(RESULTS, "results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
