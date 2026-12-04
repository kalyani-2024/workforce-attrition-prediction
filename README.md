# Workforce Analytics & Employee Attrition Prediction: ML workstream

Capstone Project 9. Predicts which employees are likely to leave, scores retention risk, explains each score
with SHAP, and writes a plain-English retention note for every high-risk employee (Claude).

**Success question:** which employees are likely to leave, and what actions can prevent it?
Answer: see [reports/ml_evaluation_report.md](reports/ml_evaluation_report.md), section 1.

## Quick start

```bash
pip install -r requirements.txt
python run_all.py                       # full pipeline, ~3 minutes
python run_all.py --bands High Medium   # also write AI notes for Medium-risk employees
```

Raw data is not committed. `run_all.py` downloads it into `data/raw/` with `kagglehub` on first run
(`mahmoudemadabdallah/hr-analytics-employee-attrition-and-performance`, plus `pavansubhasht/ibm-hr-analytics-attrition-dataset` for the benchmark).

**AI notes (bonus):** create a `.env` file in the project root with an LLM key:

```
GEMINI_API_KEY=your-key            # Google Gemini (default model gemini-3.5-flash; override with GEMINI_MODEL)
# or ANTHROPIC_API_KEY=your-key    # Claude (claude-opus-5-5), used first if both are set
```

`.env` is git-ignored. Without a key, the step writes template notes from the same SHAP drivers (`source = template`)
and everything else still runs. To regenerate only the notes: `cd src && python ai_insights.py --refresh`
(add `--provider gemini|claude|template` to force one).

## UI demo (live ML + AI)

```bash
streamlit run app.py        # http://localhost:8501
```

The app runs the trained model live: **XGBoost** scores each employee, **TreeSHAP** explains the score, and an
**LLM** (Gemini or Claude) writes a retention plan from those SHAP drivers when you click *Generate*. Views:
**Overview**, **Risk watchlist**, **Employee AI analysis** (SHAP drivers, live AI retention plan, what-if simulator
that rescores the employee as you change salary, overtime, travel, promotion, training, satisfaction) and
**Model & fairness**. The model, processed features and warehouse are committed so the app runs without the pipeline.

**Hosting (Streamlit Community Cloud):** share.streamlit.io → *Create app* → this repo, branch `main`, file `app.py`,
Python 3.12 → *Advanced settings → Secrets*: `GEMINI_API_KEY = "..."` (or `ANTHROPIC_API_KEY`). Without a key
everything works except live AI plan generation.

## What's where

| Deliverable | File |
|---|---|
| Employee analytics warehouse (SQLite star schema + KPI views) | `data/warehouse/hr_warehouse.db`, built by `src/build_warehouse.py` |
| EDA notebook: all four student clues + data-quality audit | `notebooks/01_eda.ipynb` (executed, outputs saved) |
| Feature engineering | `src/features.py` → `data/processed/employee_features.csv` |
| Model comparison (LR / RF / XGBoost × none / class weights / SMOTE) | `src/train_models.py` → `reports/model_comparison.csv` |
| Retention risk scores for the dashboard | `outputs/risk_scores.csv` |
| SHAP explanations | `outputs/shap_values_long.csv`, `reports/figures/shap_*.png` |
| AI retention notes | `outputs/retention_notes.csv`, `outputs/retention_notes.md` |
| ML evaluation report | `reports/ml_evaluation_report.md` |
| IBM robustness benchmark | `reports/ibm_benchmark.csv` |
| Fairness check | `reports/fairness_check.csv` |
| Saved model (pipeline + calibrator) | `models/attrition_model.joblib` |

## For the CHRO dashboard (Person A)

**`outputs/risk_scores.csv`**: one row per employee (1,470), sorted by risk.

| Column | Meaning |
|---|---|
| `employee_id`, `first_name`, `last_name`, `department`, `job_role` | Identity / org |
| `status` | `Active` or `Left`. **Filter to Active for action lists**; leavers are kept for validation visuals |
| `gender`, `age_band`, `tenure_band` | Slicers (not model inputs) |
| `years_at_company`, `years_since_last_promotion`, `salary`, `salary_vs_role_median`, `over_time`, `overall_satisfaction`, `training_ratio` | KPI fields |
| `attrition_probability` | Calibrated probability of leaving (0-1), scored out-of-fold |
| `risk_score` | Same, 0-100 |
| `risk_band` | `High` (≥ 0.50), `Medium` (0.20-0.50), `Low` (< 0.20), `Insufficient data` (no pre-exit review, 191 people) |
| `driver_1..3`, `driver_value_1..3`, `driver_impact_1..3` | Top three factors raising this person's risk, their value, and SHAP impact (log-odds) |
| `main_protective_factor` | Strongest factor lowering risk |
| `suggested_action` | Rule-based retention action matched to the drivers |

**`outputs/shap_values_long.csv`**: `employee_id, feature, feature_label, feature_value, shap_value` (one row per employee × feature) for a "why is this person at risk" drill-down.
**`outputs/risk_band_summary.csv`**: band sizes and observed attrition per band.
**`outputs/retention_notes.csv`**: `headline`, `why_at_risk`, `recommended_actions`, `conversation_starter` per High-risk active employee.
**Warehouse views** for the KPI tiles: `vw_kpi_overview`, `vw_attrition_by_department`, `vw_attrition_by_role`, `vw_employee_review_summary`.

## Important: data leakage in the source data

The performance-review table keeps producing reviews for employees **after they leave** (677 post-exit reviews), so review
counts and all-review averages reveal the label (a first model hit ROC-AUC 0.996). The pipeline uses only each employee's
**latest review before exit** and excludes hire date. Details: report section 2 and notebook section 1.

## Pipeline

```
data/raw CSVs ─► build_warehouse.py ─► hr_warehouse.db ─► features.py ─► employee_features.csv
                                                                   │
        build_eda_notebook.py ◄────────────────────────────────────┤
        train_models.py  (tune + compare 9 variants, pick on CV PR-AUC, tune threshold on OOF)
        score_and_explain.py (5-fold out-of-fold scores + SHAP, Platt calibration, bands)
        ai_insights.py   (Claude notes for High-risk active employees)
        benchmark_ibm.py (same pipeline on IBM data)
        make_report.py   (writes reports/ml_evaluation_report.md from saved metrics)
```
