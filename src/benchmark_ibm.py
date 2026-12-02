"""Robustness check: run the same model comparison on the original IBM HR Attrition dataset.

Same model families, same imbalance strategies, same protected-attribute exclusions and
analogous engineered features (compa-ratio, promotion gap, satisfaction average). IBM has no
review history, so it has no timing leakage, which makes it a clean reference point.
"""
import json
import warnings

import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

from config import N_FOLDS, RANDOM_STATE, RAW_IBM, REPORTS, TEST_SIZE
from modeling import MODEL_NAMES, PARAM_GRIDS, STRATEGIES, make_pipeline
from train_models import SCORING, metrics_at

warnings.filterwarnings("ignore")

CAT = ["Department", "JobRole", "BusinessTravel", "EducationField", "OverTime"]
NUM = ["DistanceFromHome", "Education", "JobLevel", "MonthlyIncome", "StockOptionLevel", "NumCompaniesWorked",
       "PercentSalaryHike", "TotalWorkingYears", "TrainingTimesLastYear", "YearsAtCompany", "YearsInCurrentRole",
       "YearsSinceLastPromotion", "YearsWithCurrManager", "EnvironmentSatisfaction", "JobSatisfaction",
       "RelationshipSatisfaction", "WorkLifeBalance", "JobInvolvement", "PerformanceRating",
       # engineered
       "income_vs_role_median", "promotion_gap_ratio", "overall_satisfaction"]


def main():
    df = pd.read_csv(RAW_IBM)
    df["attrited"] = (df["Attrition"] == "Yes").astype(int)
    df["income_vs_role_median"] = df["MonthlyIncome"] / df.groupby("JobRole")["MonthlyIncome"].transform("median")
    df["promotion_gap_ratio"] = df["YearsSinceLastPromotion"] / (df["YearsAtCompany"] + 1)
    df["overall_satisfaction"] = df[["EnvironmentSatisfaction", "JobSatisfaction",
                                     "RelationshipSatisfaction", "WorkLifeBalance"]].mean(axis=1)
    X, y = df[NUM + CAT], df["attrited"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    pos_weight = float((y_tr == 0).sum() / (y_tr == 1).sum())
    cv = StratifiedKFold(N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    rows = []
    for name in MODEL_NAMES:
        for strat in STRATEGIES:
            gs = GridSearchCV(make_pipeline(name, strat, NUM, CAT, pos_weight), PARAM_GRIDS[name],
                              scoring=SCORING, refit="pr_auc", cv=cv, n_jobs=-1).fit(X_tr, y_tr)
            i = gs.best_index_
            p = gs.best_estimator_.predict_proba(X_te)[:, 1]
            m = metrics_at(y_te, p, 0.5)
            rows.append({"model": name, "imbalance": strat,
                         "cv_pr_auc": gs.cv_results_["mean_test_pr_auc"][i],
                         "cv_roc_auc": gs.cv_results_["mean_test_roc_auc"][i],
                         **{f"test_{k}": v for k, v in m.items() if k != "threshold"}})
            print(f"  IBM {name:<20} {strat:<13} CV PR-AUC {rows[-1]['cv_pr_auc']:.3f} "
                  f"test ROC-AUC {m['roc_auc']:.3f} recall {m['recall']:.3f} F1 {m['f1']:.3f}")
    res = pd.DataFrame(rows)
    res.to_csv(REPORTS / "ibm_benchmark.csv", index=False)
    print(f"IBM attrition rate {y.mean():.1%}; wrote {REPORTS / 'ibm_benchmark.csv'}")


if __name__ == "__main__":
    main()
