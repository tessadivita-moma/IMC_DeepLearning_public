#!/usr/bin/env python
"""
Evaluation helper for Architecture 4 (marker-wise ResNet50 features + SPCA + SVM).

It:
  1) Reads cv_summary.json (if present) and plots per-fold AUROC.
  2) For each fold:
       - loads test_features, test_labels
       - loads SPCA + SVM
       - gets probabilities for the positive class
  3) Aggregates across folds and plots:
       - ROC + AUC
       - Precision–Recall + PR-AUC
       - Prints best-F1 threshold

Usage from CLI:
    python eval_arch4_spca_svm.py \
        --run_dir runs_post_resnet50_paper_style \
        --label "POST – Arch4 SPCA+SVM – Grade" \
        --n_folds 5

Or import and call:
    from eval_arch4_spca_svm import analyze_arch4_spca_svm
    all_true, all_prob, folds_df = analyze_arch4_spca_svm(
        run_dir="runs_post_resnet50_paper_style",
        label="POST – Arch4 SPCA+SVM – Grade",
        n_folds=5,
    )
"""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    classification_report,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def analyze_arch4_spca_svm(run_dir: str,
                           label: str = "Arch4 SPCA+SVM",
                           n_folds: int = 5):
    """
    Evaluate Architecture 4 runs (SPCA + SVM) over all folds.

    Parameters
    ----------
    run_dir : str
        Directory with cv_summary.json and per-fold artifacts.
    label : str
        Label used in plot titles / logs.
    n_folds : int
        Number of CV folds (typically 5).

    Returns
    -------
    all_true : np.ndarray or None
        Concatenated ground-truth labels across all folds.
    all_prob : np.ndarray or None
        Concatenated predicted probabilities across all folds.
    folds_df : pd.DataFrame or None
        Fold-level summary loaded from cv_summary.json (if present).
    """
    run_dir = Path(run_dir)

    # ---------- 1) Per-fold AUROC from cv_summary ----------
    folds_df = None
    cv_path = run_dir / "cv_summary.json"
    if cv_path.is_file():
        summary = json.load(open(cv_path))
        folds_df = pd.DataFrame(summary.get("folds", []))
        if "auroc" in folds_df.columns:
            aurocs = folds_df["auroc"].astype(float)

            plt.figure(figsize=(6, 4))
            x = np.arange(1, len(aurocs) + 1)
            y = aurocs.values
            yerr = float(aurocs.std()) if len(aurocs) > 1 else 0.0
            plt.errorbar(x, y, yerr=yerr, fmt="o-", capsize=4)
            plt.title(f"{label}: Fold AUROC across CV")
            plt.xlabel("Fold")
            plt.ylabel("AUROC")
            plt.ylim(0, 1)
            plt.grid(True, alpha=0.3)
            plt.show()

            print("\nPer-fold metrics:")
            print(folds_df.describe())
        else:
            print("cv_summary.json present but no 'auroc' column in folds.")
    else:
        print("No cv_summary.json found; skipping per-fold AUROC plot.")

    # ---------- 2) Aggregate test predictions across folds ----------
    all_true, all_prob = [], []

    for k in range(n_folds):
        fold_dir = run_dir / f"fold_{k}"

        X_te_path = run_dir / f"fold_{k}_test_features.npy"
        y_te_path = run_dir / f"fold_{k}_test_labels.npy"
        spca_path = fold_dir / "spca.joblib"
        svm_path = fold_dir / "svm_rbf.joblib"

        if not (X_te_path.is_file() and y_te_path.is_file()
                and spca_path.is_file() and svm_path.is_file()):
            print(f"Skipping fold {k}: missing one of "
                  f"{X_te_path.name}, {y_te_path.name}, "
                  f"{spca_path.name}, {svm_path.name}")
            continue

        print(f"\n=== Evaluating fold {k} ===")
        X_te_raw = np.load(X_te_path)
        y_te = np.load(y_te_path)

        spca = joblib.load(spca_path)
        clf = joblib.load(svm_path)

        X_te_pc = spca.transform(X_te_raw)

        if hasattr(clf, "predict_proba"):
            prob = clf.predict_proba(X_te_pc)[:, 1]
        else:
            # fallback if probability is disabled
            dfscore = clf.decision_function(X_te_pc)
            prob = (dfscore - dfscore.min()) / (dfscore.ptp() + 1e-8)

        y_pred = (prob >= 0.5).astype(int)
        fold_auc = roc_auc_score(y_te, prob) if len(np.unique(y_te)) > 1 else float("nan")
        fold_f1 = f1_score(y_te, y_pred)
        print(f"Fold {k} – AUROC @0.5 = {fold_auc:.4f}, F1 @0.5 = {fold_f1:.4f}")
        print("Classification report (fold test):")
        print(classification_report(y_te, y_pred, target_names=["Low", "High"], zero_division=0))

        all_true.append(y_te)
        all_prob.append(prob)

    if not all_true:
        print("No folds scored; check run_dir and saved npy/joblib files.")
        return None, None, folds_df

    all_true = np.concatenate(all_true)
    all_prob = np.concatenate(all_prob)

    # ---------- 3) ROC ----------
    fpr, tpr, _ = roc_curve(all_true, all_prob)
    rocA = roc_auc_score(all_true, all_prob)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"AUC={rocA:.3f}")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlim(0, 1)
    plt.ylim(0, 1.05)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"{label}: Aggregate ROC")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.show()

    # ---------- 4) PR + best-F1 threshold ----------
    prec, rec, _ = precision_recall_curve(all_true, all_prob)
    prA = auc(rec, prec)

    best_t, best_f1 = 0.0, -1.0
    for t in np.linspace(0, 1, 1001):
        preds = (all_prob >= t).astype(int)
        f1 = f1_score(all_true, preds)
        if f1 > best_f1:
            best_t, best_f1 = t, f1

    print(f"\n[{label}] Aggregate metrics")
    print(f"  ROC-AUC   = {rocA:.3f}")
    print(f"  PR-AUC    = {prA:.3f}")
    print(f"  Best F1   = {best_f1:.3f} @ threshold {best_t:.3f}")

    plt.figure(figsize=(5, 4))
    plt.plot(rec, prec, label=f"AUC={prA:.3f}")
    plt.xlim(0, 1)
    plt.ylim(0, 1.05)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"{label}: Aggregate Precision–Recall")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.show()

    return all_true, all_prob, folds_df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Evaluate Architecture 4 (SPCA+SVM) across CV folds."
    )
    parser.add_argument(
        "--run_dir",
        type=str,
        required=True,
        help="Directory containing cv_summary.json and per-fold artifacts",
    )
    parser.add_argument(
        "--label",
        type=str,
        default="Arch4 SPCA+SVM",
        help="Label used in plots/logs",
    )
    parser.add_argument(
        "--n_folds",
        type=int,
        default=5,
        help="Number of CV folds (default: 5)",
    )

    args = parser.parse_args()

    analyze_arch4_spca_svm(
        run_dir=args.run_dir,
        label=args.label,
        n_folds=args.n_folds,
    )
