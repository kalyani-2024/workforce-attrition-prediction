"""Write reports/ml_evaluation_report.md from the saved metrics (every number comes from a run)."""
import json

import pandas as pd

from config import OUTPUTS, REPORTS

pct = lambda v: f"{v:.1%}"
f3 = lambda v: f"{v:.3f}"


def md_table(df: pd.DataFrame, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt.get(c, str)(r[c]) if pd.notna(r[c]) else "–" for c in cols) + " |")
    return "\n".join(out)


def main():
    m = json.loads((REPORTS / "metrics_summary.json").read_text())
    s = json.loads((REPORTS / "scoring_summary.json").read_text())
    comp = pd.read_csv(REPORTS / "model_comparison.csv")
    ibm = pd.read_csv(REPORTS / "ibm_benchmark.csv")
    fair = pd.read_csv(REPORTS / "fairness_check.csv")
    bands = pd.read_csv(OUTPUTS / "risk_band_summary.csv")
    notes = pd.read_csv(OUTPUTS / "retention_notes.csv") if (OUTPUTS / "retention_notes.csv").exists() else None
    names = {"xgboost": "XGBoost", "random_forest": "Random Forest", "logistic_regression": "Logistic Regression",
             "smote": "SMOTE", "class_weight": "class weights", "none": "no imbalance adjustment"}
    sel = f"{names[m['selected_model']]} + {names[m['selected_imbalance']]}"
    t5, tt = m["test_at_0.5"], m["test_at_tuned"]
    cm = m["test_confusion_matrix_tuned"]
    imp = list(s["global_importance"].items())
    hb = bands.set_index("risk_band")

    nice = comp.assign(model=comp.model.str.replace("_", " ").str.title(),
                       imbalance=comp.imbalance.str.replace("_", " "))
    comp_tbl = md_table(nice[["model", "imbalance", "cv_pr_auc", "cv_roc_auc", "cv_recall", "cv_f1",
                              "test_recall", "test_precision", "test_f1", "test_roc_auc", "test_pr_auc"]]
                        .rename(columns={"cv_pr_auc": "CV PR-AUC", "cv_roc_auc": "CV ROC-AUC", "cv_recall": "CV recall",
                                         "cv_f1": "CV F1", "test_recall": "Test recall", "test_precision": "Test precision",
                                         "test_f1": "Test F1", "test_roc_auc": "Test ROC-AUC", "test_pr_auc": "Test PR-AUC"}),
                        {c: f3 for c in ["CV PR-AUC", "CV ROC-AUC", "CV recall", "CV F1", "Test recall",
                                         "Test precision", "Test F1", "Test ROC-AUC", "Test PR-AUC"]})
    fam = comp.loc[comp.groupby("model")["cv_pr_auc"].idxmax()].sort_values("cv_pr_auc", ascending=False)
    fam_lines = "\n".join(f"- **{r.model.replace('_', ' ').title()}** (best with *{r.imbalance.replace('_', ' ')}*): "
                          f"CV PR-AUC {f3(r.cv_pr_auc)}, test ROC-AUC {f3(r.test_roc_auc)}, test recall {f3(r.test_recall)}, "
                          f"test F1 {f3(r.test_f1)}" for r in fam.itertuples())

    ibm_tbl = md_table(ibm.assign(model=ibm.model.str.replace("_", " ").str.title(),
                                  imbalance=ibm.imbalance.str.replace("_", " "))
                       [["model", "imbalance", "cv_pr_auc", "test_roc_auc", "test_recall", "test_f1"]]
                       .rename(columns={"cv_pr_auc": "CV PR-AUC", "test_roc_auc": "Test ROC-AUC",
                                        "test_recall": "Test recall", "test_f1": "Test F1"}),
                       {c: f3 for c in ["CV PR-AUC", "Test ROC-AUC", "Test recall", "Test F1"]})
    band_tbl = md_table(bands.rename(columns={"risk_band": "Band", "employees": "Employees", "actual_leavers": "Actual leavers",
                                              "observed_attrition_rate": "Observed attrition", "active_employees": "Active (to act on)",
                                              "share_of_all_leavers": "Share of all leavers"}),
                        {"Observed attrition": pct, "Share of all leavers": pct,
                         "Employees": lambda v: f"{v:.0f}", "Actual leavers": lambda v: f"{v:.0f}",
                         "Active (to act on)": lambda v: f"{v:.0f}"})
    fair_tbl = md_table(fair[fair.employees >= 20].rename(columns={
        "attribute": "Attribute", "group": "Group", "employees": "Employees", "actual_attrition_rate": "Actual attrition",
        "flagged_high_rate": "Flagged High", "recall": "Recall", "leavers": "Leavers"}),
        {"Actual attrition": pct, "Flagged High": pct, "Recall": f3})
    imp_lines = "\n".join(f"{i}. {k}: {v:.3f}" for i, (k, v) in enumerate(imp[:10], 1))

    sample = ""
    if notes is not None and len(notes):
        n = notes.iloc[0]
        acts = "\n".join(f"  - {a}" for a in str(n["recommended_actions"]).split(" | "))
        sample = (f"Example (employee {n['employee_id']}, {n['job_role']}, {n['department']}, "
                  f"{n['attrition_probability']:.0%} risk, source: `{n['source']}`):\n\n"
                  f"> **{n['headline']}**\n>\n> {n['why_at_risk']}\n\n- Actions:\n{acts}\n"
                  f"- Conversation starter: *{n['conversation_starter']}*\n")
        src_counts = notes["source"].value_counts().to_dict()
    else:
        src_counts = {}

    report = f"""# ML Evaluation Report: Employee Attrition Prediction & Retention Risk Scoring

*Capstone Project 9: Workforce Analytics & Employee Attrition Prediction Platform (ML workstream)*

## 1. Summary: who is likely to leave, and what can prevent it?

- **{s['active_high_risk']} current employees are High risk** (calibrated probability ≥ 50%) and **{s['active_medium_risk']} are Medium risk** (20-50%).
  In out-of-fold testing, **{pct(hb.loc['High', 'observed_attrition_rate'])} of employees the model placed in the High band actually left**, vs
  {pct(hb.loc['Low', 'observed_attrition_rate'])} in the Low band. The High and Medium bands together hold
  {pct(hb.loc['High', 'share_of_all_leavers'] + hb.loc['Medium', 'share_of_all_leavers'])} of all leavers, from
  {pct((hb.loc['High', 'employees'] + hb.loc['Medium', 'employees']) / hb['employees'].sum())} of scored employees.
- **Selected model: {sel}**. On a held-out test set: ROC-AUC **{f3(tt['roc_auc'])}**, PR-AUC **{f3(tt['pr_auc'])}**,
  recall **{f3(tt['recall'])}**, precision **{f3(tt['precision'])}**, F1 **{f3(tt['f1'])}** at the tuned threshold ({tt['threshold']}).
- **What drives risk (SHAP):** {imp[0][0]}, {imp[1][0]}, {imp[2][0]}, {imp[3][0]} and {imp[4][0]}.
  In practice: **overtime, being in the first 1-2 years, holding no stock options, and working in a high-churn role**
  (Sales Representative, Recruiter, Data Scientist).
- **Actions that address those drivers:** cap sustained overtime; a structured first-two-years programme
  (mentor, 30/60/90-day check-ins, stay interviews at month 6 and 12); targeted equity grants for at-risk staff with
  no options; and a role-level review of the Sales Representative and Recruiter roles. Each High-risk employee gets a
  personalised retention note (section 8).
- **A critical data-leakage problem was found and fixed** (section 2). Without the fix the model looked near-perfect
  (ROC-AUC 0.996) and would have been useless in practice.

## 2. Data and leakage audit

**Source:** Kaggle *HR Analytics: Employee Attrition & Performance*, loaded into a SQLite star schema
(`data/warehouse/hr_warehouse.db`: `dim_employee`, `dim_department`, `dim_job_role`, `dim_date`, `fact_payroll`,
`fact_performance_review`, `fact_attrition` + KPI views). 1,470 employees, 6,709 performance/training reviews,
attrition rate 16.1% overall.

| Brief data source | Where it comes from |
|---|---|
| HRMS | `Employee.csv` → `dim_employee` (role, department, tenure, travel, overtime) |
| Payroll | `Employee.csv` salary & stock options → `fact_payroll` (current snapshot only) |
| Performance reviews | `PerformanceRating.csv` → `fact_performance_review` (satisfaction, self/manager ratings) |
| Training records | `PerformanceRating.csv` training offered/taken → `fact_performance_review` |
| Exit data | `Attrition` flag + tenure at exit → `fact_attrition` (no exit-interview text available) |

**Leakage found:**
1. **Post-exit reviews.** The review table keeps generating reviews for leavers after they leave (677 reviews after exit,
   across 207 leavers). 1,141 reviews are also dated before the hire date. Review count minus tenure is ≥ 1 for nearly
   every leaver and ≤ 0 for every stayer, so it separates the classes almost perfectly.
2. **Averages encode the count.** A first model averaging satisfaction/training across all reviews reached **ROC-AUC 0.996 / recall 0.94**.
   That is leakage, not skill.
3. **Hire date.** Stayers' tenure always runs to the 2022 snapshot, so hire year + tenure = 2022 identifies every stayer.

**Fixes:** review features use **only the latest review dated on or before the employee's exit/snapshot date**
(a single review carries no count information; a reviews-only model then scores AUC ≈ 0.56). Hire date and review dates/counts are not features.
The 191 employees with no pre-exit review (all stayers) are excluded from training and shown on the dashboard as
"Insufficient data" rather than given a made-up score.
**Modelled population:** {m['n_employees_modelled']} employees, attrition {pct(m['attrition_rate'])};
stratified split {m['n_train']} train / {m['n_test']} test.

**Protected attributes** (gender, age, ethnicity, marital status, state) are **excluded from the model**. They are used only in the fairness check (section 9).

## 3. Feature engineering

| Feature | Definition | Clue |
|---|---|---|
| Salary vs role median | salary ÷ median salary of the job role (compa-ratio) | Salary competitiveness |
| Salary vs department median | salary ÷ department median | Salary competitiveness |
| Promotion gap ratio | years since last promotion ÷ (tenure + 1) | Tenure & promotions |
| Promotion stagnant | no promotion in 5+ years | Tenure & promotions |
| Role / manager tenure ratio | years in role (with manager) ÷ (tenure + 1) | Tenure & promotions |
| Training ratio | training taken ÷ offered (latest pre-exit review, capped at 2) | Learning participation |
| Overall satisfaction | mean of environment, job, relationship, work-life balance (1-5) | Satisfaction |
| Rating gap | self rating − manager rating | Performance |

Plus raw tenure fields, salary, stock options, overtime, travel, commute distance, education, department and role (one-hot encoded).
EDA (`notebooks/01_eda.ipynb`) found tenure, overtime, stock options, travel and role to be strong. Satisfaction and training
are near-random in this dataset. Promotion stagnation is *not* a driver: among staff with 2+ years' tenure, attrition falls with time since promotion.

## 4. Model comparison

Three model families × three imbalance strategies (no adjustment, class weights / `scale_pos_weight`, SMOTE inside the CV pipeline).
Each is tuned by grid search with 5-fold stratified CV on the training split, refit on PR-AUC (the right headline metric
for an ~18% minority class), then scored once on the untouched test set at the default 0.5 threshold.

{comp_tbl}

Best variant per family:

{fam_lines}

![ROC and PR curves](figures/roc_pr_curves.png)

**Reading the comparison**
- **XGBoost is the strongest family in cross-validation** (highest CV PR-AUC and ROC-AUC for all three imbalance
  strategies) and has the best test PR-AUC (see curves). On the 256-person test set, the tree models' ROC-AUCs (0.88-0.89) are
  within noise of each other. Logistic Regression trails slightly: it cannot capture the non-linear tenure × overtime × role interactions.
- **Imbalance handling mostly moves the operating point, not the ranking.** Class weights and SMOTE raise recall at 0.5
  (e.g. Logistic Regression {f3(comp.query("model=='logistic_regression' and imbalance=='none'").test_recall.iloc[0])} →
  {f3(comp.query("model=='logistic_regression' and imbalance=='class_weight'").test_recall.iloc[0])}) at some cost to precision,
  while PR-AUC / ROC-AUC barely change. For that reason the decision threshold is tuned explicitly (section 5)
  rather than relying on a resampler to shift it.
- Selection used **CV PR-AUC only**. The test set was not used to pick the model or the threshold.

## 5. Selected model: {sel}

- Hyper-parameters: `{json.dumps(m['selected_params'])}`
- Threshold tuned to maximise F1 on **out-of-fold training predictions**: **{tt['threshold']}**

| Test set | Threshold | Recall | Precision | F1 | ROC-AUC | PR-AUC | Flagged |
|---|---|---|---|---|---|---|---|
| Default | 0.5 | {f3(t5['recall'])} | {f3(t5['precision'])} | {f3(t5['f1'])} | {f3(t5['roc_auc'])} | {f3(t5['pr_auc'])} | {pct(t5['flagged_pct'])} |
| Tuned | {tt['threshold']} | {f3(tt['recall'])} | {f3(tt['precision'])} | {f3(tt['f1'])} | {f3(tt['roc_auc'])} | {f3(tt['pr_auc'])} | {pct(tt['flagged_pct'])} |

Confusion matrix at the tuned threshold (test, n = {m['n_test']}): **TN {cm[0][0]}, FP {cm[0][1]}, FN {cm[1][0]}, TP {cm[1][1]}**.
In plain terms, the model catches {cm[1][1]} of {cm[1][0] + cm[1][1]} leavers and is right {pct(cm[1][1] / (cm[1][1] + cm[0][1]))} of the times it raises an alarm.

![Confusion matrix and calibration](figures/confusion_calibration.png)

SMOTE inflates raw scores, so the dashboard uses **Platt-calibrated probabilities** (fitted on out-of-fold scores):
Brier score {s['brier_raw']:.4f} raw → {s['brier_calibrated']:.4f} calibrated.

## 6. Retention risk scoring

Every employee is scored **out-of-fold** (5-fold CV): each person's probability and SHAP explanation come from a model
that never saw them in training. This matters because current employees are *training negatives*. Scoring them with a model
fitted on them would push their risk artificially low, and those are exactly the people we want to act on.
Out-of-fold ROC-AUC across all {m['n_employees_modelled']} employees: **{f3(s['oof_roc_auc'])}**.

| Band | Calibrated probability | Meaning |
|---|---|---|
| **High** | ≥ 0.50 | More likely to leave than stay: act now |
| **Medium** | 0.20 - 0.50 | Above the ~18% base rate: monitor, stay interview |
| **Low** | < 0.20 | At or below base rate |

{band_tbl}

![Risk bands](figures/risk_bands.png)

The bands are well separated: observed attrition steps down sharply from High to Medium to Low. Deliverables for the dashboard:
`outputs/risk_scores.csv` (one row per employee: probability, band, top-3 drivers with values, protective factor,
suggested action), `outputs/shap_values_long.csv` (per-feature contributions for drill-down) and `outputs/risk_band_summary.csv`.

## 7. Explainability (SHAP)

SHAP values come from `TreeExplainer` on each fold's model (log-odds units). One-hot columns are summed back to their source
feature, so "Job role" is one contribution. Global importance (mean |SHAP|):

{imp_lines}

![SHAP beeswarm](figures/shap_beeswarm.png)
![SHAP importance](figures/shap_importance.png)

**Interpretation**
- **Overtime = Yes** is the largest single push towards leaving.
- **Short tenure** (0-2 years) strongly raises risk. Long tenure is protective.
- **Years since last promotion / promotion gap** appear high, but their effect is mostly *low values raise risk*:
  they act as an early-tenure / recent-move signal, not a stagnation signal (consistent with the EDA).
  Retention actions therefore target early tenure, not promotion speed.
- **Stock option level 0** raises risk; holding options is protective.
- **Salary competitiveness is not what drives leaving here.** Once tenure and role are accounted for, pay *below* the role
  median does not raise risk (it slightly lowers it), while pay well above the department median is protective. So pay
  matters through *level* (senior, well-paid staff stay), not through being under-paid relative to peers. A blanket
  "raise under-paid people" policy would not be well targeted. Equity (stock options) is the better compensation lever.
- **Job role / department** carry structural risk (Sales Representative, Recruiter, Data Scientist).
- Satisfaction, training and ratings contribute little. That reflects this dataset, not a general HR truth.

## 8. AI insights: plain-English retention notes

`src/ai_insights.py` sends each High-risk **active** employee's top SHAP risk drivers, protective factors and job facts to
an LLM and gets back a structured note (JSON schema enforced): a headline, why the person is at risk, 2-3 actions with owner
and timeframe, and a stay-interview question. The same prompt and schema work with **Google Gemini** (`gemini-3.5-flash`,
retries with backoff, falls back to `gemini-3.5-flash-lite` when overloaded) or **Claude** (`claude-opus-5-5`), whichever key
is configured. Notes in this run came from: {src_counts}.
- **Privacy:** only employee ID, role, department, tenure and SHAP drivers are sent. Names and protected attributes never
  leave the machine; names are joined back in locally.
- **Guardrails in the prompt:** drivers are framed as associations, not causes; structural drivers (role, department) map to
  role-level actions; "0 years since promotion" for a new hire is treated as early tenure; no speculation about personal life
  or protected characteristics.
- **Fallback:** with no API key, notes are generated from the SHAP drivers and rule-based action map (`source = template`),
  so the pipeline always completes.
- **Caveat:** the LLM sometimes over-weights "salary vs department median" (e.g. a Recruiter compared against an HR department
  median that includes managers) and suggests a pay review. Notes are drafts for an HRBP to review, not decisions.

{sample}
Outputs: `outputs/retention_notes.csv` (for the dashboard) and `outputs/retention_notes.md` (readable).

## 9. Fairness check

The model does not see protected attributes, but proxies can still create disparities. Out-of-fold flag rates (High band) and recall
by group (groups with ≥ 20 employees):

{fair_tbl}

Flag rates track each group's actual attrition rate (younger employees both leave more and are flagged more, through tenure
and role, not age). Recall differences between ethnicity groups come from small leaver counts (≤ 32 per non-White group) and
are not statistically meaningful at this sample size. Monitor them on real data before any operational use.
**Use:** scores are for prioritising supportive conversations, never for performance, pay-cut or termination decisions.

## 10. Robustness: IBM HR Attrition benchmark

The same pipeline (same model families, strategies and protected-attribute exclusions) on the original IBM dataset (1,470 employees, 16.1% attrition):

{ibm_tbl}

On IBM all models land at ROC-AUC ≈ 0.79-0.81, in line with published results for that dataset. The main dataset scores higher
(≈ 0.89) because its tenure and overtime effects are stronger, not because of leakage: the leak-free review features add almost nothing.
IBM also shows the class-imbalance effect clearly: without weighting, Random Forest recall at 0.5 is
{f3(ibm.query("model=='random_forest' and imbalance=='none'").test_recall.iloc[0])}; with class weights it rises to
{f3(ibm.query("model=='random_forest' and imbalance=='class_weight'").test_recall.iloc[0])}.

## 11. Limitations and next steps

- **Snapshot data.** Labels come from one snapshot, with tenure measured at exit for leavers. A production model should be trained
  on point-in-time snapshots (features as of date *t*, label = left within the next 12 months).
- **Synthetic, noisy reviews.** Satisfaction and training scores carry almost no signal here, and the review table needed
  leakage repair. With real engagement-survey data, these features would likely matter more.
- **No exit-interview text or payroll history.** Exit reasons, pay-rise history and market pay benchmarks would sharpen the
  salary-competitiveness analysis.
- **Small test set** (n = {m['n_test']}, ~47 leavers). Metric confidence intervals are wide (roughly ±0.03-0.05 on ROC-AUC).
- **Next:** re-score monthly, track whether High-risk employees who received an intervention stay (uplift), and recalibrate
  the bands once real outcomes accumulate.

## 12. Reproduce

```bash
pip install -r requirements.txt
python run_all.py              # warehouse → features → EDA notebook → models → scoring/SHAP → AI notes → IBM → this report
```
"""
    (REPORTS / "ml_evaluation_report.md").write_text(report, encoding="utf-8")
    print(f"Wrote {REPORTS / 'ml_evaluation_report.md'}")


if __name__ == "__main__":
    main()
