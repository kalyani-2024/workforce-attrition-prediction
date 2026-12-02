"""Train and compare attrition models.

3 model families x 3 imbalance strategies (none / class weights / SMOTE).
Each combination is tuned with 5-fold stratified CV on the training split (scored on
PR-AUC, which suits a 1-in-5 positive class), then evaluated once on a held-out 20% test set.
The winner's decision threshold is tuned on out-of-fold training predictions (max F1),
never on the test set.
"""
import json
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import viz_style
viz_style.apply()
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve, brier_score_loss, ConfusionMatrixDisplay)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split

from config import (CATEGORICAL, FEATURES, FIGURES, MODELS, N_FOLDS, NUMERIC, PROCESSED,
                    RANDOM_STATE, REPORTS, TARGET, TEST_SIZE)
from modeling import MODEL_NAMES, PARAM_GRIDS, STRATEGIES, make_pipeline

warnings.filterwarnings("ignore", category=UserWarning)
SCORING = {"roc_auc": "roc_auc", "pr_auc": "average_precision", "recall": "recall",
           "precision": "precision", "f1": "f1"}


def metrics_at(y, p, thr):
    pred = (p >= thr).astype(int)
    return {"threshold": round(float(thr), 3),
            "recall": recall_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, p),
            "pr_auc": average_precision_score(y, p), "flagged_pct": float(pred.mean())}


def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    i = int(np.nanargmax(f1[:-1]))
    return float(thr[i])


def load_model_frame():
    df = pd.read_csv(PROCESSED / "employee_features.csv")
    df = df[df["has_reviews"]].reset_index(drop=True)
    return df


def main():
    df = load_model_frame()
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, stratify=y,
                                              random_state=RANDOM_STATE)
    pos_weight = float((y_tr == 0).sum() / (y_tr == 1).sum())
    cv = StratifiedKFold(N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    print(f"Train {len(X_tr)} / test {len(X_te)}; attrition rate {y.mean():.1%}; pos_weight {pos_weight:.2f}")

    rows, fitted = [], {}
    for name in MODEL_NAMES:
        for strat in STRATEGIES:
            pipe = make_pipeline(name, strat, NUMERIC, CATEGORICAL, pos_weight)
            gs = GridSearchCV(pipe, PARAM_GRIDS[name], scoring=SCORING, refit="pr_auc", cv=cv, n_jobs=-1)
            gs.fit(X_tr, y_tr)
            i = gs.best_index_
            cvm = {f"cv_{k}": gs.cv_results_[f"mean_test_{k}"][i] for k in SCORING}
            cvm.update({f"cv_{k}_sd": gs.cv_results_[f"std_test_{k}"][i] for k in SCORING})
            p_te = gs.best_estimator_.predict_proba(X_te)[:, 1]
            tm = {f"test_{k}": v for k, v in metrics_at(y_te, p_te, 0.5).items() if k != "threshold"}
            rows.append({"model": name, "imbalance": strat,
                         "best_params": json.dumps({k.replace("model__", ""): v for k, v in gs.best_params_.items()}),
                         **cvm, **tm})
            fitted[(name, strat)] = (gs.best_estimator_, p_te)
            print(f"  {name:<20} {strat:<13} CV PR-AUC {cvm['cv_pr_auc']:.3f}  CV ROC-AUC {cvm['cv_roc_auc']:.3f}  "
                  f"test recall {tm['test_recall']:.3f} F1 {tm['test_f1']:.3f} ROC-AUC {tm['test_roc_auc']:.3f}")

    res = pd.DataFrame(rows)
    res.to_csv(REPORTS / "model_comparison.csv", index=False)

    # Winner chosen on CV only (test set stays untouched for selection)
    best = res.sort_values("cv_pr_auc", ascending=False).iloc[0]
    key = (best["model"], best["imbalance"])
    best_pipe, p_te = fitted[key]
    print(f"\nSelected: {key} (highest CV PR-AUC {best['cv_pr_auc']:.3f})")

    # Threshold tuned on out-of-fold TRAIN predictions
    p_oof = cross_val_predict(best_pipe, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    thr = best_f1_threshold(y_tr, p_oof)
    test_default = metrics_at(y_te, p_te, 0.5)
    test_tuned = metrics_at(y_te, p_te, thr)
    cm = confusion_matrix(y_te, (p_te >= thr).astype(int)).tolist()
    print(f"Tuned threshold {thr:.3f}: test recall {test_tuned['recall']:.3f} precision "
          f"{test_tuned['precision']:.3f} F1 {test_tuned['f1']:.3f}")

    # Best variant per family on test, for the three-way comparison chart
    per_family = res.loc[res.groupby("model")["cv_pr_auc"].idxmax()]
    _plots(fitted, per_family, y_te, p_te, thr, key)

    summary = {
        "n_employees_modelled": int(len(df)), "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
        "attrition_rate": float(y.mean()), "pos_weight": pos_weight,
        "selected_model": key[0], "selected_imbalance": key[1],
        "selected_params": json.loads(best["best_params"]),
        "threshold_f1_tuned": thr,
        "test_at_0.5": test_default, "test_at_tuned": test_tuned,
        "test_confusion_matrix_tuned": cm,
        "test_brier": float(brier_score_loss(y_te, p_te)),
        "per_family_best": per_family[["model", "imbalance", "cv_pr_auc", "cv_roc_auc",
                                       "test_recall", "test_f1", "test_roc_auc", "test_pr_auc"]].to_dict("records"),
    }
    (REPORTS / "metrics_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    joblib.dump({"pipeline": best_pipe, "threshold": thr, "key": key}, MODELS / "selected_model_trainsplit.joblib")
    print(f"Wrote {REPORTS / 'model_comparison.csv'} and metrics_summary.json")


def _plots(fitted, per_family, y_te, p_best, thr, key):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for _, r in per_family.iterrows():
        _, p = fitted[(r["model"], r["imbalance"])]
        fpr, tpr, _ = roc_curve(y_te, p)
        prec, rec, _ = precision_recall_curve(y_te, p)
        lbl = f"{r['model']} ({r['imbalance']})"
        axes[0].plot(fpr, tpr, label=f"{lbl}  AUC={roc_auc_score(y_te, p):.3f}")
        axes[1].plot(rec, prec, label=f"{lbl}  AP={average_precision_score(y_te, p):.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0].set(title="ROC curve (test set)", xlabel="False positive rate", ylabel="True positive rate")
    axes[1].axhline(y_te.mean(), color="k", ls="--", lw=0.8, label=f"Base rate {y_te.mean():.2f}")
    axes[1].set(title="Precision-recall curve (test set)", xlabel="Recall", ylabel="Precision")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURES / "roc_pr_curves.png", dpi=130); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay(confusion_matrix(y_te, (p_best >= thr).astype(int)),
                           display_labels=["Stayed", "Left"]).plot(ax=axes[0], colorbar=False, cmap="Blues")
    axes[0].set_title(f"{key[0]} ({key[1]}) @ threshold {thr:.2f}")
    frac, mean_pred = calibration_curve(y_te, p_best, n_bins=8, strategy="quantile")
    axes[1].plot(mean_pred, frac, "o-", label="Model (raw score)")
    axes[1].plot([0, 1], [0, 1], "k--", lw=0.8, label="Perfect calibration")
    axes[1].set(title="Calibration (test set)", xlabel="Mean predicted score", ylabel="Observed attrition rate")
    axes[1].legend()
    fig.tight_layout(); fig.savefig(FIGURES / "confusion_calibration.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
