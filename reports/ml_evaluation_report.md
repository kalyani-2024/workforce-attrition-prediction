# ML Evaluation Report: Employee Attrition Prediction & Retention Risk Scoring

*Capstone Project 9: Workforce Analytics & Employee Attrition Prediction Platform (ML workstream)*

## 1. Summary: who is likely to leave, and what can prevent it?

- **33 current employees are High risk** (calibrated probability ≥ 50%) and **129 are Medium risk** (20-50%).
  In out-of-fold testing, **80.7% of employees the model placed in the High band actually left**, vs
  5.9% in the Low band. The High and Medium bands together hold
  76.7% of all leavers, from
  26.8% of scored employees.
- **Selected model: XGBoost + SMOTE**. On a held-out test set: ROC-AUC **0.891**, PR-AUC **0.776**,
  recall **0.681**, precision **0.744**, F1 **0.711** at the tuned threshold (0.455).
- **What drives risk (SHAP):** Overtime, Tenure (years), Promotion gap (share of tenure), Years since last promotion and Stock option level.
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
**Modelled population:** 1279 employees, attrition 18.5%;
stratified split 1023 train / 256 test.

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

| model | imbalance | CV PR-AUC | CV ROC-AUC | CV recall | CV F1 | Test recall | Test precision | Test F1 | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | none | 0.763 | 0.902 | 0.593 | 0.664 | 0.638 | 0.714 | 0.674 | 0.874 | 0.759 |
| Logistic Regression | class weight | 0.759 | 0.906 | 0.794 | 0.640 | 0.766 | 0.522 | 0.621 | 0.877 | 0.751 |
| Logistic Regression | smote | 0.762 | 0.905 | 0.778 | 0.652 | 0.766 | 0.537 | 0.632 | 0.875 | 0.745 |
| Random Forest | none | 0.756 | 0.888 | 0.476 | 0.615 | 0.489 | 0.852 | 0.622 | 0.892 | 0.756 |
| Random Forest | class weight | 0.763 | 0.894 | 0.534 | 0.644 | 0.553 | 0.839 | 0.667 | 0.883 | 0.735 |
| Random Forest | smote | 0.753 | 0.893 | 0.587 | 0.663 | 0.617 | 0.784 | 0.690 | 0.890 | 0.739 |
| Xgboost | none | 0.796 | 0.913 | 0.555 | 0.666 | 0.574 | 0.871 | 0.692 | 0.894 | 0.785 |
| Xgboost | class weight | 0.785 | 0.910 | 0.741 | 0.680 | 0.723 | 0.596 | 0.654 | 0.893 | 0.776 |
| Xgboost | smote | 0.798 | 0.917 | 0.619 | 0.671 | 0.617 | 0.806 | 0.699 | 0.891 | 0.776 |

Best variant per family:

- **Xgboost** (best with *smote*): CV PR-AUC 0.798, test ROC-AUC 0.891, test recall 0.617, test F1 0.699
- **Random Forest** (best with *class weight*): CV PR-AUC 0.763, test ROC-AUC 0.883, test recall 0.553, test F1 0.667
- **Logistic Regression** (best with *none*): CV PR-AUC 0.763, test ROC-AUC 0.874, test recall 0.638, test F1 0.674

![ROC and PR curves](figures/roc_pr_curves.png)

**Reading the comparison**
- **XGBoost is the strongest family in cross-validation** (highest CV PR-AUC and ROC-AUC for all three imbalance
  strategies) and has the best test PR-AUC (see curves). On the 256-person test set, the tree models' ROC-AUCs (0.88-0.89) are
  within noise of each other. Logistic Regression trails slightly: it cannot capture the non-linear tenure × overtime × role interactions.
- **Imbalance handling mostly moves the operating point, not the ranking.** Class weights and SMOTE raise recall at 0.5
  (e.g. Logistic Regression 0.638 →
  0.766) at some cost to precision,
  while PR-AUC / ROC-AUC barely change. For that reason the decision threshold is tuned explicitly (section 5)
  rather than relying on a resampler to shift it.
- Selection used **CV PR-AUC only**. The test set was not used to pick the model or the threshold.

## 5. Selected model: XGBoost + SMOTE

- Hyper-parameters: `{"learning_rate": 0.03, "max_depth": 2, "n_estimators": 400}`
- Threshold tuned to maximise F1 on **out-of-fold training predictions**: **0.455**

| Test set | Threshold | Recall | Precision | F1 | ROC-AUC | PR-AUC | Flagged |
|---|---|---|---|---|---|---|---|
| Default | 0.5 | 0.617 | 0.806 | 0.699 | 0.891 | 0.776 | 14.1% |
| Tuned | 0.455 | 0.681 | 0.744 | 0.711 | 0.891 | 0.776 | 16.8% |

Confusion matrix at the tuned threshold (test, n = 256): **TN 198, FP 11, FN 15, TP 32**.
In plain terms, the model catches 32 of 47 leavers and is right 74.4% of the times it raises an alarm.

![Confusion matrix and calibration](figures/confusion_calibration.png)

SMOTE inflates raw scores, so the dashboard uses **Platt-calibrated probabilities** (fitted on out-of-fold scores):
Brier score 0.0820 raw → 0.0801 calibrated.

## 6. Retention risk scoring

Every employee is scored **out-of-fold** (5-fold CV): each person's probability and SHAP explanation come from a model
that never saw them in training. This matters because current employees are *training negatives*. Scoring them with a model
fitted on them would push their risk artificially low, and those are exactly the people we want to act on.
Out-of-fold ROC-AUC across all 1279 employees: **0.898**.

| Band | Calibrated probability | Meaning |
|---|---|---|
| **High** | ≥ 0.50 | More likely to leave than stay: act now |
| **Medium** | 0.20 - 0.50 | Above the ~18% base rate: monitor, stay interview |
| **Low** | < 0.20 | At or below base rate |

| Band | Employees | Actual leavers | Observed attrition | Active (to act on) | Share of all leavers |
|---|---|---|---|---|---|
| High | 171 | 138 | 80.7% | 33 | 58.5% |
| Medium | 172 | 43 | 25.0% | 129 | 18.2% |
| Low | 936 | 55 | 5.9% | 881 | 23.3% |

![Risk bands](figures/risk_bands.png)

The bands are well separated: observed attrition steps down sharply from High to Medium to Low. Deliverables for the dashboard:
`outputs/risk_scores.csv` (one row per employee: probability, band, top-3 drivers with values, protective factor,
suggested action), `outputs/shap_values_long.csv` (per-feature contributions for drill-down) and `outputs/risk_band_summary.csv`.

## 7. Explainability (SHAP)

SHAP values come from `TreeExplainer` on each fold's model (log-odds units). One-hot columns are summed back to their source
feature, so "Job role" is one contribution. Global importance (mean |SHAP|):

1. Overtime: 0.706
2. Tenure (years): 0.648
3. Promotion gap (share of tenure): 0.418
4. Years since last promotion: 0.415
5. Stock option level: 0.407
6. Job role: 0.317
7. Department: 0.266
8. Salary vs role median: 0.260
9. Business travel: 0.253
10. Salary vs department median: 0.188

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
is configured. Notes in this run came from: {'gemini-3.5-flash': 21, 'gemini-3.5-flash-lite': 12}.
- **Privacy:** only employee ID, role, department, tenure and SHAP drivers are sent. Names and protected attributes never
  leave the machine; names are joined back in locally.
- **Guardrails in the prompt:** drivers are framed as associations, not causes; structural drivers (role, department) map to
  role-level actions; "0 years since promotion" for a new hire is treated as early tenure; no speculation about personal life
  or protected characteristics.
- **Fallback:** with no API key, notes are generated from the SHAP drivers and rule-based action map (`source = template`),
  so the pipeline always completes.
- **Caveat:** the LLM sometimes over-weights "salary vs department median" (e.g. a Recruiter compared against an HR department
  median that includes managers) and suggests a pay review. Notes are drafts for an HRBP to review, not decisions.

Example (employee B0C8-E3DF, Recruiter, Human Resources, 86% risk, source: `gemini-3.5-flash`):

> **Early-tenure Recruiter facing high attrition risk due to salary gap and travel frequency.**
>
> As a new team member with one year of tenure, this individual is in an early-career window where employees in similar positions tend to re-evaluate their fit. This risk is further heightened by frequent business travel and a compensation level currently at 37% of the department median. On a positive note, we can build on strong protective factors such as stock option ownership and standard working hours without overtime.

- Actions:
  - Review compensation relative to department peers and evaluate potential equity or salary adjustments. (Owner: Compensation Team & HRBP; Within 2 weeks)
  - Assess travel frequency and discuss potential adjustments or travel support to prevent burnout. (Owner: Line Manager; Within 30 days)
  - Establish a formal mentoring pairing and structured quarterly career development check-ins. (Owner: Line Manager; Immediate (next 14 days))
- Conversation starter: *How are you finding the balance with your current travel routine, and what support or development opportunities would help you feel more settled in your role?*

Outputs: `outputs/retention_notes.csv` (for the dashboard) and `outputs/retention_notes.md` (readable).

## 9. Fairness check

The model does not see protected attributes, but proxies can still create disparities. Out-of-fold flag rates (High band) and recall
by group (groups with ≥ 20 employees):

| Attribute | Group | Employees | Actual attrition | Flagged High | Recall | Leavers |
|---|---|---|---|---|---|---|
| gender | Female | 595 | 17.5% | 12.4% | 0.558 | 104 |
| gender | Male | 560 | 20.2% | 15.0% | 0.619 | 113 |
| gender | Non-Binary | 109 | 17.4% | 11.9% | 0.526 | 19 |
| age_band | 26-30 | 329 | 26.1% | 14.0% | 0.512 | 86 |
| age_band | 31-35 | 125 | 8.0% | 4.0% | 0.200 | 10 |
| age_band | 36+ | 305 | 7.5% | 4.6% | 0.478 | 23 |
| age_band | <=25 | 520 | 22.5% | 20.4% | 0.692 | 117 |
| ethnicity | American Indian or Alaska Native | 50 | 22.0% | 12.0% | 0.364 | 11 |
| ethnicity | Asian or Asian American | 113 | 15.9% | 10.6% | 0.611 | 18 |
| ethnicity | Black or African American | 186 | 16.7% | 9.7% | 0.516 | 31 |
| ethnicity | Mixed or multiple ethnic groups | 198 | 16.2% | 7.6% | 0.438 | 32 |
| ethnicity | Native Hawaiian | 25 | 20.0% | 4.0% | 0.200 | 5 |
| ethnicity | White | 691 | 19.8% | 17.1% | 0.664 | 137 |

Flag rates track each group's actual attrition rate (younger employees both leave more and are flagged more, through tenure
and role, not age). Recall differences between ethnicity groups come from small leaver counts (≤ 32 per non-White group) and
are not statistically meaningful at this sample size. Monitor them on real data before any operational use.
**Use:** scores are for prioritising supportive conversations, never for performance, pay-cut or termination decisions.

## 10. Robustness: IBM HR Attrition benchmark

The same pipeline (same model families, strategies and protected-attribute exclusions) on the original IBM dataset (1,470 employees, 16.1% attrition):

| model | imbalance | CV PR-AUC | Test ROC-AUC | Test recall | Test F1 |
|---|---|---|---|---|---|
| Logistic Regression | none | 0.661 | 0.797 | 0.319 | 0.423 |
| Logistic Regression | class weight | 0.630 | 0.791 | 0.660 | 0.488 |
| Logistic Regression | smote | 0.631 | 0.788 | 0.638 | 0.472 |
| Random Forest | none | 0.588 | 0.787 | 0.128 | 0.207 |
| Random Forest | class weight | 0.581 | 0.791 | 0.468 | 0.463 |
| Random Forest | smote | 0.613 | 0.796 | 0.277 | 0.366 |
| Xgboost | none | 0.645 | 0.813 | 0.277 | 0.406 |
| Xgboost | class weight | 0.629 | 0.793 | 0.660 | 0.488 |
| Xgboost | smote | 0.627 | 0.793 | 0.298 | 0.394 |

On IBM all models land at ROC-AUC ≈ 0.79-0.81, in line with published results for that dataset. The main dataset scores higher
(≈ 0.89) because its tenure and overtime effects are stronger, not because of leakage: the leak-free review features add almost nothing.
IBM also shows the class-imbalance effect clearly: without weighting, Random Forest recall at 0.5 is
0.128; with class weights it rises to
0.468.

## 11. Limitations and next steps

- **Snapshot data.** Labels come from one snapshot, with tenure measured at exit for leavers. A production model should be trained
  on point-in-time snapshots (features as of date *t*, label = left within the next 12 months).
- **Synthetic, noisy reviews.** Satisfaction and training scores carry almost no signal here, and the review table needed
  leakage repair. With real engagement-survey data, these features would likely matter more.
- **No exit-interview text or payroll history.** Exit reasons, pay-rise history and market pay benchmarks would sharpen the
  salary-competitiveness analysis.
- **Small test set** (n = 256, ~47 leavers). Metric confidence intervals are wide (roughly ±0.03-0.05 on ROC-AUC).
- **Next:** re-score monthly, track whether High-risk employees who received an intervention stay (uplift), and recalibrate
  the bands once real outcomes accumulate.

## 12. Reproduce

```bash
pip install -r requirements.txt
python run_all.py              # warehouse → features → EDA notebook → models → scoring/SHAP → AI notes → IBM → this report
```
