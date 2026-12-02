"""Generate and execute notebooks/01_eda.ipynb (outputs saved in the notebook)."""
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

from config import ROOT

NB = ROOT / "notebooks" / "01_eda.ipynb"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Workforce Analytics: Exploratory Data Analysis

**Success question:** which employees are likely to leave, and what actions can prevent it?

This notebook covers the four student clues before any modelling:
1. Tenure and promotions
2. Salary competitiveness
3. Learning participation
4. Department-level attrition

It also covers satisfaction and a **data-quality audit** that changed how the model is built.
Data comes from the SQLite warehouse (`data/warehouse/hr_warehouse.db`), built from the Kaggle
*HR Analytics: Employee Attrition & Performance* dataset (HRMS + payroll + performance/training reviews + exit flag).
""")

code("""
import sys, sqlite3
sys.path.insert(0, '../src')
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import viz_style
from viz_style import rate_bars, BLUE, SERIES, DIVERGING
from config import WAREHOUSE
from features import build_features, load_from_warehouse, review_quality
viz_style.apply()
pd.set_option('display.float_format', '{:.3f}'.format)

df = build_features(save=False)
emp, reviews = load_from_warehouse()
BASE = df['attrited'].mean()
rate = lambda g: df.groupby(g, observed=True)['attrited'].agg(['mean', 'size']).rename(columns={'mean': 'attrition_rate', 'size': 'employees'})
print(f'{len(df)} employees, {df.attrited.sum()} leavers, attrition rate {BASE:.1%}')
""")

md("## 0. Warehouse KPI overview")
code("""
with sqlite3.connect(WAREHOUSE) as con:
    display(pd.read_sql('SELECT * FROM vw_kpi_overview', con))
    display(pd.read_sql('SELECT * FROM vw_attrition_by_department ORDER BY attrition_rate_pct DESC', con))
""")

md("""
## 1. Data-quality audit: performance-review timing

Before trusting review-based features (satisfaction, training), we check that each review falls
inside the employee's employment window. Exit date = hire date + years at company; stayers run to the 31-Dec-2022 snapshot.
""")
code("""
q = review_quality(emp, reviews)
print(q)
n_rev = reviews.groupby('employee_id').size().rename('n_reviews')
chk = emp.set_index('employee_id').join(n_rev).fillna({'n_reviews': 0})
chk['reviews_minus_tenure'] = (chk['n_reviews'] - chk['years_at_company']).clip(-3, 4)
pd.crosstab(chk['reviews_minus_tenure'], chk['attrited'].map({0: 'Stayed', 1: 'Left'}))
""")
md("""
**Finding:** the source table keeps generating reviews for leavers *after* they leave (677 post-exit reviews
across ~200 leavers), and 1,141 reviews are dated before the hire date. As a result, *review count minus tenure*
separates leavers from stayers almost perfectly (every row ≥ 1 is a leaver, every row ≤ −1 a stayer).

A first model that averaged over all reviews scored **ROC-AUC 0.996**. That is leakage, not insight.
**Fix used throughout:** take only each employee's *latest review dated on or before their exit/snapshot date*.
A single review carries no count signal; a reviews-only model drops to AUC ≈ 0.56.
Hire date is also excluded from modelling, because hire year + tenure = 2022 for every stayer.
""")

md("## 2. Clue 1: Tenure and promotions")
code("""
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
t = rate('tenure_band'); rate_bars(axes[0], t.index, t.attrition_rate.values, t.employees.values, BASE)
axes[0].set(title='Attrition by tenure', ylabel='Attrition rate')
p = rate(df['years_since_last_promotion'].clip(upper=8).rename('ysp'))
rate_bars(axes[1], [f'{i}' if i < 8 else '8+' for i in p.index], p.attrition_rate.values, None, BASE)
axes[1].set(title='Attrition by years since last promotion', xlabel='Years since last promotion')
r = rate(df['years_in_most_recent_role'].clip(upper=6).rename('yr'))
rate_bars(axes[2], [f'{i}' if i < 6 else '6+' for i in r.index], r.attrition_rate.values, None, BASE)
axes[2].set(title='Attrition by years in current role', xlabel='Years in current role')
plt.tight_layout(); plt.show()
""")
code("""
# Is a 'recent promotion' really a promotion, or just a new hire? Split by tenure.
x = df.assign(new_hire=np.where(df.years_at_company <= 1, 'Tenure 0-1 yrs', 'Tenure 2+ yrs'),
              promo=pd.cut(df.years_since_last_promotion, [-1, 0, 2, 4, 10], labels=['0', '1-2', '3-4', '5+']))
x.pivot_table(index='new_hire', columns='promo', values='attrited', aggfunc='mean', observed=True).style.format('{:.0%}')
""")
md("""
**Findings: tenure and promotions**
- Attrition is concentrated early: **33% of employees with 0-1 years' tenure have left**, falling to 5% at 6-10 years.
- *Years since last promotion = 0* looks risky, but 256 of the 301 such employees are new hires (their promotion clock equals tenure).
- Among employees with 2+ years' tenure, attrition actually **falls** with time since promotion: 24% if promoted this year,
  10% at 3-4 years, 5% at 5+ years. **Promotion stagnation is not a driver in this data.** Recently promoted or
  re-roled people leave more, possibly because a promotion often precedes a move to another employer.
  **Early tenure is the dominant risk.**
- The model gets ratio features (promotion gap ÷ tenure, role and manager tenure ÷ tenure) to separate "new" from "stuck".
""")

md("## 3. Clue 2: Salary competitiveness")
code("""
df['pay_vs_role'] = pd.cut(df.salary_vs_role_median, [0, 0.8, 0.95, 1.05, 1.25, 10],
                           labels=['<80%', '80-95%', '95-105%', '105-125%', '>125%'])
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
s = rate('pay_vs_role'); rate_bars(axes[0], s.index, s.attrition_rate.values, s.employees.values, BASE)
axes[0].set(title='Attrition by pay vs role median', xlabel='Salary as % of role median', ylabel='Attrition rate')
so = rate('stock_option_level'); rate_bars(axes[1], so.index, so.attrition_rate.values, so.employees.values, BASE)
axes[1].set(title='Attrition by stock option level', xlabel='Stock option level')
med = df.groupby(['job_role', 'attrited'])['salary'].median().unstack().rename(columns={0: 'Stayed', 1: 'Left'}).dropna()
med = med.sort_values('Stayed'); yy = np.arange(len(med))
axes[2].hlines(yy, med.min(axis=1), med.max(axis=1), color='#cccccc', lw=2)
axes[2].scatter(med['Stayed'], yy, color=SERIES[0], s=40, label='Stayed', zorder=3)
axes[2].scatter(med['Left'], yy, color=SERIES[1], s=40, label='Left', zorder=3)
axes[2].set_yticks(yy, med.index, fontsize=8); axes[2].legend(loc='lower right')
axes[2].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'${v/1000:.0f}k'))
axes[2].set(title='Median salary: leavers vs stayers by role')
plt.tight_layout(); plt.show()
rate('pay_vs_role')
""")
md("""
**Findings: salary competitiveness**
- **Pay relative to the role median is a weak, non-linear signal**: 13-20% attrition across all bands, with the
  80-95% band highest. Leavers' median salary matches stayers' in most roles. In several manager roles leavers earn *more*.
- Leavers do earn less overall (r = −0.15), but mainly because they sit in junior, lower-paid roles with short tenure.
- **Stock options are the clearest pay lever**: 24% attrition with no options vs 8-9% at levels 1-2.
  An equity grant is a cheap, targeted retention tool.
""")

md("## 4. Clue 3: Learning participation")
code("""
d = df[df.has_reviews].copy()
d['training_band'] = pd.cut(d.training_ratio, [-0.01, 0, 0.5, 0.99, 2], labels=['None taken', '1-50%', '51-99%', '100%+'])
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
tb = d.groupby('training_band', observed=True)['attrited'].agg(['mean', 'size'])
rate_bars(axes[0], tb.index, tb['mean'].values, tb['size'].values, BASE)
axes[0].set(title='Attrition by training uptake (taken / offered)', ylabel='Attrition rate')
tt = d.assign(training_taken=d.training_taken.astype(int)).groupby('training_taken')['attrited'].agg(['mean', 'size'])
rate_bars(axes[1], tt.index, tt['mean'].values, tt['size'].values, BASE)
axes[1].set(title='Attrition by training sessions taken (latest review)', xlabel='Sessions taken')
plt.tight_layout(); plt.show()
print('Training effectiveness KPI (company-wide uptake):', round(reviews.training_taken.sum() / reviews.training_offered.sum(), 2))
""")
md("""
**Findings: learning participation**
- Attrition does not move consistently with training uptake (12-21% across bands, no trend), nor with sessions taken (15-21%).
- In this dataset, **learning participation is not a meaningful attrition signal**. It is still worth
  tracking as a KPI (uptake ≈ 0.5 of offered sessions), but it is not a lever the model can vouch for.
""")

md("## 5. Clue 4: Department-level attrition")
code("""
fig, axes = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={'width_ratios': [1, 1.6]})
dp = rate('department').sort_values('attrition_rate')
rate_bars(axes[0], dp.index, dp.attrition_rate.values, dp.employees.values, BASE, horizontal=True)
axes[0].set(title='Attrition by department')
jr = rate(['job_role']).sort_values('attrition_rate')
rate_bars(axes[1], jr.index, jr.attrition_rate.values, jr.employees.values, BASE, horizontal=True)
axes[1].set(title='Attrition by job role'); axes[1].tick_params(axis='y', labelsize=8)
plt.tight_layout(); plt.show()
""")
code("""
ot = df.pivot_table(index='department', columns='over_time', values='attrited', aggfunc='mean')
bt = df.pivot_table(index='department', columns='business_travel', values='attrited', aggfunc='mean')
fig, axes = plt.subplots(1, 2, figsize=(14, 3.6), gridspec_kw={'wspace': 0.08})
for ax, tab, ttl in [(axes[0], ot, 'Attrition: department x overtime'), (axes[1], bt, 'Attrition: department x business travel')]:
    im = ax.imshow(tab.values, cmap='Blues', vmin=0, vmax=0.5, aspect='auto')
    ax.set_xticks(range(tab.shape[1]), tab.columns)
    ax.set_yticks(range(tab.shape[0]), tab.index if ax is axes[0] else [''] * tab.shape[0])
    ax.grid(False); ax.set_title(ttl)
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            v = tab.values[i, j]; ax.text(j, i, f'{v:.0%}', ha='center', va='center', color='white' if v > 0.3 else '#191919')
fig.colorbar(im, ax=axes, shrink=0.8, format=plt.FuncFormatter(lambda v, _: f'{v:.0%}'))
plt.show()
""")
md("""
**Findings: department attrition**
- **Sales (21%)** and **HR (19%)** run above **Technology (14%)**. The role view is sharper:
  **Sales Representatives (40%)**, **Recruiters (38%)** and **Data Scientists (24%)** are the hotspots, and all manager roles sit at 0-6%.
- **Overtime raises attrition 2-3x in every department** (Sales 14% → 38%, Technology 9% → 27%). It is the strongest operational driver.
- **Frequent travellers** leave at 20-36% vs 0-9% for non-travellers.
""")

md("## 6. Employee satisfaction")
code("""
d = df[df.has_reviews]
sat_cols = ['env_satisfaction', 'job_satisfaction', 'relationship_satisfaction', 'work_life_balance', 'overall_satisfaction']
display(d.groupby('status')[sat_cols].mean().T.rename(columns=lambda c: f'{c} (mean, 1-5)'))
fig, axes = plt.subplots(1, 4, figsize=(16, 3.6), sharey=True)
for ax, c in zip(axes, sat_cols[:4]):
    g = d.groupby(c)['attrited'].agg(['mean', 'size'])
    rate_bars(ax, g.index, g['mean'].values, None, BASE); ax.set(title=c.replace('_', ' ').capitalize(), xlabel='Score (1-5)')
axes[0].set_ylabel('Attrition rate'); plt.tight_layout(); plt.show()
""")
md("""
**Findings: satisfaction**
- Pre-exit satisfaction scores are almost identical for leavers and stayers (≈3.5 / 5 on every dimension).
  Low scores do not predict leaving here. That is unusual for real HR data, and a sign that the review scores
  in this dataset are close to random. Satisfaction stays on the dashboard as a KPI, but the model does not lean on it.
""")

md("## 7. Correlations")
code("""
num = ['attrited', 'years_at_company', 'years_since_last_promotion', 'years_in_most_recent_role', 'years_with_curr_manager',
       'salary', 'salary_vs_role_median', 'stock_option_level', 'distance_from_home_km', 'overall_satisfaction',
       'training_ratio', 'manager_rating', 'rating_gap']
c = df[df.has_reviews][num].assign(over_time=(df.over_time == 'Yes').astype(int)).corr()
fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(c, cmap=DIVERGING, vmin=-1, vmax=1); ax.grid(False)
ax.set_xticks(range(len(c)), c.columns, rotation=60, ha='right', fontsize=8); ax.set_yticks(range(len(c)), c.columns, fontsize=8)
for i in range(len(c)):
    for j in range(len(c)):
        if abs(c.values[i, j]) >= 0.15: ax.text(j, i, f'{c.values[i, j]:.2f}', ha='center', va='center', fontsize=7)
fig.colorbar(im, shrink=0.8); ax.set_title('Correlation matrix (|r| >= 0.15 labelled)'); plt.show()
c['attrited'].drop('attrited').sort_values()
""")

md("""
## 8. Summary for modelling

| Clue | What the data says | Model implication |
|---|---|---|
| Tenure & promotions | Attrition is front-loaded (33% in years 0-1). Stagnation is *not* a driver | Keep tenure; add promotion-gap and role/manager tenure ratios |
| Salary competitiveness | Compa-ratio weak; no stock options = 3x attrition | Compa-ratio vs role & department median, stock level |
| Learning participation | Little signal | Keep training ratio, expect low importance |
| Department | Sales Reps, Recruiters, Data Scientists highest; overtime 2-3x risk everywhere | One-hot department & role, overtime, travel |
| Satisfaction | Near-random in this dataset | Keep, expect low importance |
| **Data quality** | Review count / timing leaks the label | Use one pre-exit review; drop hire date; exclude 191 with no pre-exit review |

Protected attributes (gender, age, ethnicity, marital status, state) are **not** model inputs. They are used only for the fairness check in the evaluation report.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
NB.parent.mkdir(exist_ok=True)
ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(NB.parent)}})
nbf.write(nb, NB)
print(f"Executed notebook -> {NB}")
