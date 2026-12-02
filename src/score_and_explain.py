"""Retention risk scoring + SHAP explanations.

Every employee is scored OUT-OF-FOLD: 5-fold stratified CV, and each employee's
probability and SHAP values come from the model trained on the other four folds. This avoids the
classic snapshot-data trap where active employees are training negatives and so get artificially
low scores from a model that has memorised them.

Raw model scores are calibrated with Platt scaling (fitted on the out-of-fold scores) so the
dashboard shows a real probability. Bands:
  High   >= 0.50   more likely to leave than stay
  Medium 0.20-0.50 above the ~18% base rate
  Low    <  0.20   at or below the base rate

Outputs (outputs/):
  risk_scores.csv          one row per employee: probability, band, top-3 drivers, suggested action
  shap_values_long.csv     employee x feature SHAP contributions (dashboard drill-down)
  risk_band_summary.csv    band sizes and observed attrition per band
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
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from config import (CATEGORICAL, FEATURE_LABELS, FEATURES, FIGURES, ID_COL, MODELS, N_FOLDS,
                    NUMERIC, OUTPUTS, PROCESSED, RANDOM_STATE, REPORTS, TARGET)
from modeling import make_pipeline, shap_by_feature

warnings.filterwarnings("ignore", category=UserWarning)
BANDS = [(0.50, "High"), (0.20, "Medium"), (0.0, "Low")]

ACTIONS = {
    "over_time": "Review workload: cut sustained overtime, rebalance assignments or add headcount support.",
    "salary": "Benchmark pay against the role median; consider a market adjustment.",
    "salary_vs_role_median": "Pay is below peers in the same role: prioritise for a compensation review.",
    "salary_vs_dept_median": "Pay trails the department: review band placement and next increase.",
    "stock_option_level": "Consider an equity / long-term incentive grant to build retention value.",
    "years_at_company": "Early-tenure risk: strengthen onboarding, assign a mentor, hold 30/60/90-day check-ins.",
    "years_since_last_promotion": "Hold a career conversation and agree a concrete promotion path and timeline.",
    "promotion_gap_ratio": "Career progression stalled relative to tenure: agree a development/promotion plan.",
    "promotion_stagnant": "No promotion in 5+ years: discuss growth options, stretch assignments or lateral moves.",
    "years_in_most_recent_role": "Explore internal mobility or role enrichment to renew engagement.",
    "role_tenure_ratio": "Explore internal mobility or role enrichment to renew engagement.",
    "years_with_curr_manager": "Check the manager relationship; schedule a skip-level 1:1.",
    "manager_tenure_ratio": "Check the manager relationship; schedule a skip-level 1:1.",
    "env_satisfaction": "Run a stay interview focused on team environment and working conditions.",
    "job_satisfaction": "Run a stay interview on job content; look for more meaningful or varied work.",
    "relationship_satisfaction": "Address team relationships: manager coaching, team-building, mediation if needed.",
    "work_life_balance": "Offer flexibility (hybrid days, schedule control) and review workload.",
    "overall_satisfaction": "Run a stay interview to surface and act on satisfaction concerns.",
    "training_ratio": "Agree a personal development plan and protect time for training.",
    "training_taken": "Agree a personal development plan and protect time for training.",
    "training_offered": "Offer more relevant learning opportunities linked to career goals.",
    "self_rating": "Calibrate performance feedback so expectations are aligned.",
    "manager_rating": "Clarify performance expectations and provide coaching support.",
    "rating_gap": "Self and manager ratings disagree: hold a feedback calibration conversation.",
    "distance_from_home_km": "Long commute: offer hybrid/remote days or commuting support.",
    "business_travel": "Reduce or rotate travel load; review travel policy for this role.",
    "department": "Structural department-level risk: include in the department retention review.",
    "job_role": "Structural role-level risk: review pay, workload and career path for this role.",
    "education_field": "Review whether the role uses the employee's skills; consider a better-matched move.",
    "education": "Review development opportunities matched to qualification level.",
}


def action_for(feature, value, row) -> str | None:
    """Pick an action that fits the direction of the driver, or None if it is not actionable.

    Example: 'years since last promotion = 0' raises risk only because the person is a new
    hire, so it maps to the early-tenure action rather than a promotion conversation.
    """
    early = row["years_at_company"] <= 2
    if feature in ("years_since_last_promotion", "promotion_gap_ratio", "promotion_stagnant"):
        if row["years_since_last_promotion"] >= 3:
            return ACTIONS[feature]
        return ACTIONS["years_at_company"] if early else None
    if feature in ("years_in_most_recent_role", "role_tenure_ratio",
                   "years_with_curr_manager", "manager_tenure_ratio"):
        if early:
            return ACTIONS["years_at_company"]
        return ACTIONS[feature]
    if feature == "years_at_company":
        return ACTIONS[feature] if early else "Long-tenured employee: refresh the role with new scope or recognition."
    if feature in ("salary", "salary_vs_role_median", "salary_vs_dept_median"):
        return ACTIONS[feature] if row["salary_vs_role_median"] < 1.0 else None
    if feature == "over_time":
        return ACTIONS[feature] if value == "Yes" else None
    if feature == "stock_option_level":
        return ACTIONS[feature] if value <= 1 else None
    return ACTIONS.get(feature)


def band(p: float) -> str:
    return next(lbl for cut, lbl in BANDS if p >= cut)


def fmt_value(feature, value) -> str:
    if feature in CATEGORICAL:
        return str(value)
    if feature in ("salary_vs_role_median", "salary_vs_dept_median"):
        return f"{value:.0%} of median"
    if feature == "salary":
        return f"${value:,.0f}"
    if feature in ("promotion_gap_ratio", "role_tenure_ratio", "manager_tenure_ratio", "training_ratio"):
        return f"{value:.2f}"
    if feature == "promotion_stagnant":
        return "Yes" if value else "No"
    if isinstance(value, float) and not float(value).is_integer():
        return f"{value:.2f}"
    return f"{value:g}" if isinstance(value, (int, float, np.number)) else str(value)


def main():
    summary = json.loads((REPORTS / "metrics_summary.json").read_text())
    model_name, strategy = summary["selected_model"], summary["selected_imbalance"]
    params = {f"model__{k}": v for k, v in summary["selected_params"].items()}

    full = pd.read_csv(PROCESSED / "employee_features.csv")
    df = full[full["has_reviews"]].reset_index(drop=True)
    X, y = df[FEATURES], df[TARGET]
    pos_weight = float((y == 0).sum() / (y == 1).sum())

    def new_pipe():
        return make_pipeline(model_name, strategy, NUMERIC, CATEGORICAL, pos_weight).set_params(**params)

    # ---- out-of-fold probabilities + SHAP --------------------------------------------------
    raw = np.zeros(len(df))
    shap_parts = []
    cv = StratifiedKFold(N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    for k, (tr, te) in enumerate(cv.split(X, y), 1):
        pipe = new_pipe().fit(X.iloc[tr], y.iloc[tr])
        raw[te] = pipe.predict_proba(X.iloc[te])[:, 1]
        bg = X.iloc[tr].sample(min(200, len(tr)), random_state=RANDOM_STATE)
        shap_parts.append(shap_by_feature(pipe, bg, X.iloc[te], NUMERIC, CATEGORICAL))
        print(f"  fold {k}: scored {len(te)} employees")
    shap_df = pd.concat(shap_parts).sort_index()

    # ---- Platt calibration of the raw score -----------------------------------------------
    logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    calibrator = LogisticRegression().fit(logit(raw).reshape(-1, 1), y)
    prob = calibrator.predict_proba(logit(raw).reshape(-1, 1))[:, 1]
    print(f"OOF ROC-AUC {roc_auc_score(y, prob):.3f} | Brier raw {brier_score_loss(y, raw):.4f} "
          f"-> calibrated {brier_score_loss(y, prob):.4f}")

    # ---- final model on all labelled data (for scoring new hires / future snapshots) -------
    final = new_pipe().fit(X, y)
    joblib.dump({"pipeline": final, "calibrator": calibrator, "features": FEATURES,
                 "bands": BANDS, "model": model_name, "imbalance": strategy},
                MODELS / "attrition_model.joblib")

    # ---- per-employee output ----------------------------------------------------------------
    df["attrition_probability"] = prob.round(4)
    df["risk_score"] = (prob * 100).round(1)
    df["risk_band"] = [band(p) for p in prob]

    driver_cols = {f"{p}_{i}": [] for i in (1, 2, 3) for p in ("driver", "driver_value", "driver_impact")}
    protect, actions = [], []
    for idx in df.index:
        s = shap_df.loc[idx].sort_values(ascending=False)
        pos = s[s > 0].head(3)
        for i in (1, 2, 3):
            if i <= len(pos):
                f = pos.index[i - 1]
                driver_cols[f"driver_{i}"].append(FEATURE_LABELS[f])
                driver_cols[f"driver_value_{i}"].append(fmt_value(f, df.at[idx, f]))
                driver_cols[f"driver_impact_{i}"].append(round(float(pos.iloc[i - 1]), 3))
            else:
                for p in ("driver", "driver_value", "driver_impact"):
                    driver_cols[f"{p}_{i}"].append(None)
        neg = s[s < 0]
        protect.append(f"{FEATURE_LABELS[neg.index[-1]]} = {fmt_value(neg.index[-1], df.at[idx, neg.index[-1]])}"
                       if len(neg) else None)
        seen, acts = set(), []
        for f in pos.index[:4]:
            a = action_for(f, df.at[idx, f], df.loc[idx])
            if a and a not in seen and len(acts) < 2:
                seen.add(a); acts.append(a)
        actions.append(" ".join(acts) if acts else "No specific risk driver; maintain regular check-ins.")
    for c, v in driver_cols.items():
        df[c] = v
    df["main_protective_factor"] = protect
    df["suggested_action"] = actions

    keep = [ID_COL, "first_name", "last_name", "department", "job_role", "status", "gender", "age_band",
            "tenure_band", "years_at_company", "years_since_last_promotion", "salary", "salary_vs_role_median",
            "over_time", "overall_satisfaction", "training_ratio", "attrition_probability", "risk_score",
            "risk_band"] + list(driver_cols) + ["main_protective_factor", "suggested_action"]
    scored = df[keep]
    unscored = full[~full["has_reviews"]].assign(attrition_probability=np.nan, risk_score=np.nan,
                                                 risk_band="Insufficient data",
                                                 suggested_action="No pre-exit performance review on file: collect a review before scoring.")
    out = pd.concat([scored, unscored.reindex(columns=keep)], ignore_index=True)
    out["salary_vs_role_median"] = out["salary_vs_role_median"].round(3)
    out["overall_satisfaction"] = out["overall_satisfaction"].round(2)
    out["training_ratio"] = out["training_ratio"].round(2)
    out = out.sort_values("attrition_probability", ascending=False, na_position="last")
    out.to_csv(OUTPUTS / "risk_scores.csv", index=False)

    long = shap_df.copy()
    long[ID_COL] = df[ID_COL]
    long = long.melt(id_vars=ID_COL, var_name="feature", value_name="shap_value")
    long["feature_label"] = long["feature"].map(FEATURE_LABELS)
    vals = df.set_index(ID_COL)[FEATURES]
    long["feature_value"] = [fmt_value(f, vals.at[e, f]) for e, f in zip(long[ID_COL], long["feature"])]
    long["shap_value"] = long["shap_value"].round(4)
    long.to_csv(OUTPUTS / "shap_values_long.csv", index=False)

    bands = (df.groupby("risk_band").agg(employees=(ID_COL, "size"), actual_leavers=(TARGET, "sum"),
                                         observed_attrition_rate=(TARGET, "mean"),
                                         active_employees=("status", lambda s: (s == "Active").sum()))
               .reindex(["High", "Medium", "Low"]))
    bands["share_of_all_leavers"] = bands["actual_leavers"] / bands["actual_leavers"].sum()
    bands.round(3).to_csv(OUTPUTS / "risk_band_summary.csv")
    print(bands.round(3).to_string())

    _global_shap_plots(shap_df, X)
    _fairness(df, prob, y)
    _band_plot(bands)

    meta = {"oof_roc_auc": float(roc_auc_score(y, prob)), "brier_raw": float(brier_score_loss(y, raw)),
            "brier_calibrated": float(brier_score_loss(y, prob)),
            "global_importance": (shap_df.abs().mean().sort_values(ascending=False)
                                  .rename(index=FEATURE_LABELS).round(4).to_dict()),
            "bands": bands.round(4).reset_index().to_dict("records"),
            "active_high_risk": int(((df["risk_band"] == "High") & (df["status"] == "Active")).sum()),
            "active_medium_risk": int(((df["risk_band"] == "Medium") & (df["status"] == "Active")).sum()),
            "unscored": int((~full["has_reviews"]).sum())}
    (REPORTS / "scoring_summary.json").write_text(json.dumps(meta, indent=2, default=float))
    print(f"Wrote {OUTPUTS / 'risk_scores.csv'} ({len(out)} rows), shap_values_long.csv, risk_band_summary.csv")


def _global_shap_plots(shap_df: pd.DataFrame, X: pd.DataFrame):
    Xp = X.copy()
    for c in CATEGORICAL:                       # colour categories by code for the beeswarm
        Xp[c] = Xp[c].astype("category").cat.codes
    names = [FEATURE_LABELS[c] for c in shap_df.columns]
    plt.figure()
    shap.summary_plot(shap_df.values, Xp[shap_df.columns].values, feature_names=names,
                      max_display=15, show=False)
    plt.title("What drives attrition risk (SHAP, out-of-fold)")
    plt.tight_layout(); plt.savefig(FIGURES / "shap_beeswarm.png", dpi=130, bbox_inches="tight"); plt.close()

    imp = shap_df.abs().mean().sort_values().tail(15).rename(index=FEATURE_LABELS)
    fig, ax = plt.subplots(figsize=(8, 6))
    imp.plot.barh(ax=ax, color=viz_style.BLUE, edgecolor="white", linewidth=2)
    ax.set(title="Global feature importance (mean |SHAP|)", xlabel="Mean |SHAP value| (log-odds)")
    fig.tight_layout(); fig.savefig(FIGURES / "shap_importance.png", dpi=130); plt.close(fig)


def _fairness(df, prob, y):
    """Flag rate and recall by protected group (attributes NOT used by the model)."""
    flagged = (prob >= 0.5).astype(int)
    rows = []
    for attr in ["gender", "age_band", "ethnicity"]:
        for g, idx in df.groupby(attr, observed=True).groups.items():
            yy, ff = y.loc[idx], flagged[idx]
            rows.append({"attribute": attr, "group": g, "employees": len(idx),
                         "actual_attrition_rate": yy.mean(), "flagged_high_rate": ff.mean(),
                         "recall": recall_score(yy, ff, zero_division=0) if yy.sum() else np.nan,
                         "leavers": int(yy.sum())})
    pd.DataFrame(rows).round(3).to_csv(REPORTS / "fairness_check.csv", index=False)


def _band_plot(bands):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    colors = viz_style.STATUS
    ax.bar(bands.index, bands["observed_attrition_rate"], color=[colors[b] for b in bands.index])
    for i, (b, r) in enumerate(bands.iterrows()):
        ax.text(i, r["observed_attrition_rate"] + 0.01, f"{r['observed_attrition_rate']:.0%}\n(n={int(r['employees'])})",
                ha="center", va="bottom", fontsize=9)
    ax.set(title="Observed attrition by risk band (out-of-fold)", ylabel="Share who actually left", ylim=(0, 1.05))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}")); ax.grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(FIGURES / "risk_bands.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
