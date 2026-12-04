"""Live inference for the demo UI: the saved XGBoost model, SHAP explanations and LLM notes, run on demand.

Nothing here is precomputed: every call scores the employee with the trained pipeline, explains the score
with TreeSHAP, and (on request) asks the LLM for a retention note built from those SHAP drivers.
"""
import json
import os

import joblib
import numpy as np
import pandas as pd

from config import CATEGORICAL, FEATURE_LABELS, FEATURES, MODELS, NUMERIC, PROCESSED
from modeling import shap_by_feature


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class LiveModel:
    def __init__(self):
        bundle = joblib.load(MODELS / "attrition_model.joblib")
        self.pipe = bundle["pipeline"]
        self.calibrator = bundle["calibrator"]
        self.bands = bundle["bands"]
        self.name = f"{bundle['model']} + {bundle['imbalance']}"
        self.data = pd.read_csv(PROCESSED / "employee_features.csv")
        self.role_median = self.data.groupby("job_role")["salary"].median()
        self.dept_median = self.data.groupby("department")["salary"].median()

    # ---- scoring -------------------------------------------------------------------------
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        raw = self.pipe.predict_proba(X[FEATURES])[:, 1]
        return self.calibrator.predict_proba(_logit(raw).reshape(-1, 1))[:, 1]

    def band(self, p: float) -> str:
        return next(lbl for cut, lbl in self.bands if p >= cut)

    def explain(self, X: pd.DataFrame) -> pd.DataFrame:
        """SHAP contribution of every source feature (log-odds), one row per employee."""
        return shap_by_feature(self.pipe, X[FEATURES], X[FEATURES], NUMERIC, CATEGORICAL)

    # ---- what-if ---------------------------------------------------------------------------
    def row(self, employee_id: str) -> pd.Series:
        return self.data.loc[self.data["employee_id"] == employee_id].iloc[0].copy()

    def recompute_derived(self, r: pd.Series) -> pd.Series:
        """Recompute engineered features exactly as features.py does after the user edits raw inputs."""
        r = r.copy()
        r["salary_vs_role_median"] = r["salary"] / self.role_median[r["job_role"]]
        r["salary_vs_dept_median"] = r["salary"] / self.dept_median[r["department"]]
        t = r["years_at_company"] + 1
        r["promotion_gap_ratio"] = r["years_since_last_promotion"] / t
        r["promotion_stagnant"] = int(r["years_since_last_promotion"] >= 5)
        r["role_tenure_ratio"] = r["years_in_most_recent_role"] / t
        r["manager_tenure_ratio"] = r["years_with_curr_manager"] / t
        r["overall_satisfaction"] = np.mean([r["env_satisfaction"], r["job_satisfaction"],
                                             r["relationship_satisfaction"], r["work_life_balance"]])
        r["training_ratio"] = min(r["training_taken"] / r["training_offered"], 2) if r["training_offered"] else 0
        r["rating_gap"] = r["self_rating"] - r["manager_rating"]
        return r

    # ---- LLM context -----------------------------------------------------------------------
    def llm_context(self, r: pd.Series, prob: float, shap_row: pd.Series) -> dict:
        """Same shape as ai_insights.build_context, but from live SHAP and with no rule-based hint.
        Only job facts and model drivers are sent: no names or protected attributes."""
        s = shap_row.sort_values(ascending=False)

        def fmt(f):
            v = r[f]
            return f"{v:.2f}" if isinstance(v, (float, np.floating)) and not float(v).is_integer() else str(v)

        return {
            "employee_id": r["employee_id"],
            "department": r["department"],
            "job_role": r["job_role"],
            "tenure_years": int(r["years_at_company"]),
            "predicted_probability_of_leaving": round(float(prob), 3),
            "risk_band": self.band(prob),
            "top_risk_drivers": [{"factor": FEATURE_LABELS[f], "value": fmt(f), "impact": round(float(v), 3)}
                                 for f, v in s[s > 0].head(5).items()],
            "protective_factors": [{"factor": FEATURE_LABELS[f], "value": fmt(f), "impact": round(float(v), 3)}
                                   for f, v in s[s < 0].tail(3).iloc[::-1].items()],
        }


def generate_note(ctx: dict) -> dict:
    """Call the configured LLM (Claude if ANTHROPIC_API_KEY, else Gemini if GEMINI_API_KEY)."""
    import ai_insights
    if os.environ.get("ANTHROPIC_API_KEY"):
        backend, _ = ai_insights.pick_backend("claude")
    elif os.environ.get("GEMINI_API_KEY"):
        backend, _ = ai_insights.pick_backend("gemini")
    else:
        raise RuntimeError("No LLM key configured. Set GEMINI_API_KEY or ANTHROPIC_API_KEY.")
    return backend(ctx)


def llm_available() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("GEMINI_API_KEY"))


if __name__ == "__main__":
    m = LiveModel()
    X = m.data[m.data["has_reviews"]].head(3)
    print(m.name, m.predict(X).round(3))
    print(json.dumps(m.llm_context(X.iloc[0], m.predict(X.head(1))[0], m.explain(X.head(1)).iloc[0]), indent=2))
