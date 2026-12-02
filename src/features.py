"""Feature engineering: build one modelling row per employee from the warehouse.

Engineered features (brief requirements in brackets):
  salary_vs_role_median / salary_vs_dept_median  [salary vs role median / competitiveness]
  promotion_gap_ratio, promotion_stagnant        [promotion gap]
  training_ratio (taken / offered)               [training ratio / learning participation]
  overall_satisfaction (mean of 4 dimensions)    [satisfaction averages]
  rating_gap (self - manager)                    [perception gap]

LEAKAGE GUARDS (see reports/ml_evaluation_report.md, section 2):
 1. Hire date is not a feature. Stayers' tenure always runs to the 2022 snapshot while
    leavers' stops at exit, so hire year + tenure reveals the label.
 2. Review features come from ONE review per employee: the latest review dated on or
    before the employee's exit date (stayers: the 31-Dec-2022 snapshot). The source
    PerformanceRating table keeps generating reviews for leavers after they leave
    (677 post-exit reviews) and its review count separates leavers from stayers almost
    perfectly. Averages across all reviews encode that count, which pushed ROC-AUC to
    0.996. A single pre-exit review carries no count information.
"""
import sqlite3

import numpy as np
import pandas as pd

from config import WAREHOUSE, PROCESSED

SNAPSHOT = pd.Timestamp("2022-12-31")


def load_from_warehouse() -> tuple[pd.DataFrame, pd.DataFrame]:
    with sqlite3.connect(WAREHOUSE) as con:
        emp = pd.read_sql("""
            SELECT e.*, d.department_name AS department, r.job_role_name AS job_role,
                   ed.education_level,
                   p.salary, p.stock_option_level,
                   a.attrited, a.years_at_company, a.years_in_most_recent_role,
                   a.years_since_last_promotion, a.years_with_curr_manager
            FROM dim_employee e
            JOIN dim_department d USING (department_key)
            JOIN dim_job_role r USING (job_role_key)
            JOIN dim_education ed USING (education_key)
            JOIN fact_payroll p USING (employee_id)
            JOIN fact_attrition a USING (employee_id)
        """, con)
        reviews = pd.read_sql("SELECT * FROM fact_performance_review", con)
    emp = emp.rename(columns={"education_key": "education"})
    emp["hire_date"] = pd.to_datetime(emp["hire_date_key"].astype(str))
    emp["end_date"] = [h + pd.DateOffset(years=int(t)) for h, t in zip(emp["hire_date"], emp["years_at_company"])]
    emp.loc[emp["attrited"] == 0, "end_date"] = SNAPSHOT
    reviews["review_date"] = pd.to_datetime(reviews["review_date_key"].astype(str))
    return emp, reviews


def review_quality(emp: pd.DataFrame, reviews: pd.DataFrame) -> dict:
    """Counts of review-date anomalies, reported in EDA and the evaluation report."""
    m = reviews.merge(emp[["employee_id", "hire_date", "end_date", "attrited"]], on="employee_id")
    return {
        "reviews_total": int(len(m)),
        "reviews_before_hire": int((m["review_date"] < m["hire_date"]).sum()),
        "reviews_after_exit": int((m["review_date"] > m["end_date"]).sum()),
        "leavers_with_post_exit_reviews": int(m.loc[m["review_date"] > m["end_date"], "employee_id"].nunique()),
    }


def latest_review_features(emp: pd.DataFrame, reviews: pd.DataFrame) -> pd.DataFrame:
    m = reviews.merge(emp[["employee_id", "end_date"]], on="employee_id")
    m = m[m["review_date"] <= m["end_date"]].sort_values("review_date")
    r = m.groupby("employee_id").tail(1).set_index("employee_id")
    out = pd.DataFrame({
        "env_satisfaction": r["env_satisfaction_key"],
        "job_satisfaction": r["job_satisfaction_key"],
        "relationship_satisfaction": r["relationship_satisfaction_key"],
        "work_life_balance": r["work_life_balance_key"],
        "training_offered": r["training_offered"],
        "training_taken": r["training_taken"],
        "self_rating": r["self_rating_key"],
        "manager_rating": r["manager_rating_key"],
        "latest_review_date": r["review_date"].dt.date.astype(str),
    })
    out["overall_satisfaction"] = out[["env_satisfaction", "job_satisfaction",
                                       "relationship_satisfaction", "work_life_balance"]].mean(axis=1)
    # Taken can exceed offered (self-sourced learning); cap at 2 so outliers don't dominate.
    out["training_ratio"] = (out["training_taken"] / out["training_offered"].replace(0, np.nan)).fillna(0).clip(upper=2)
    out["rating_gap"] = out["self_rating"] - out["manager_rating"]
    return out.reset_index()


def build_features(save: bool = True) -> pd.DataFrame:
    emp, reviews = load_from_warehouse()
    df = emp.merge(latest_review_features(emp, reviews), on="employee_id", how="left")
    df["has_reviews"] = df["overall_satisfaction"].notna()

    # Salary competitiveness (compa-ratio). Label-free, so computing on the full population is safe.
    df["salary_vs_role_median"] = df["salary"] / df.groupby("job_role")["salary"].transform("median")
    df["salary_vs_dept_median"] = df["salary"] / df.groupby("department")["salary"].transform("median")

    # Promotion / role mobility
    df["promotion_gap_ratio"] = df["years_since_last_promotion"] / (df["years_at_company"] + 1)
    df["promotion_stagnant"] = (df["years_since_last_promotion"] >= 5).astype(int)
    df["role_tenure_ratio"] = df["years_in_most_recent_role"] / (df["years_at_company"] + 1)
    df["manager_tenure_ratio"] = df["years_with_curr_manager"] / (df["years_at_company"] + 1)

    df["tenure_band"] = pd.cut(df["years_at_company"], [-1, 1, 3, 5, 10],
                               labels=["0-1 yrs", "2-3 yrs", "4-5 yrs", "6-10 yrs"])
    df["age_band"] = pd.cut(df["age"], [0, 25, 30, 35, 100], labels=["<=25", "26-30", "31-35", "36+"])
    df["status"] = np.where(df["attrited"] == 1, "Left", "Active")
    df = df.drop(columns=["hire_date_key", "end_date"])

    if save:
        df.to_csv(PROCESSED / "employee_features.csv", index=False)
        print(f"Features: {df.shape[0]} employees, {int(df['has_reviews'].sum())} with a pre-exit review "
              f"-> {PROCESSED / 'employee_features.csv'}")
        print("Review data quality:", review_quality(emp, reviews))
    return df


if __name__ == "__main__":
    build_features()
