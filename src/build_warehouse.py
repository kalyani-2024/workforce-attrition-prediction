"""Build the employee analytics warehouse (SQLite star schema) from the raw CSVs.

Star schema
  dim_employee            one row per employee (HRMS attributes)
  dim_department, dim_job_role, dim_education, dim_satisfaction_level,
  dim_rating_level, dim_date
  fact_payroll            current salary / stock options (payroll snapshot)
  fact_performance_review one row per review (performance + training records)
  fact_attrition          attrition flag + tenure at exit/snapshot (exit data)
Views (KPI layer, reusable by the CHRO dashboard)
  vw_attrition_by_department, vw_attrition_by_role, vw_employee_review_summary,
  vw_kpi_overview
"""
import sqlite3

import pandas as pd

from config import RAW_HR, WAREHOUSE, PROCESSED


def _read(name: str) -> pd.DataFrame:
    df = pd.read_csv(RAW_HR / f"{name}.csv", encoding="utf-8-sig")
    return df.apply(lambda s: s.str.strip() if s.dtype == object or str(s.dtype) == "str" else s)


def load_raw():
    emp = _read("Employee")
    perf = _read("PerformanceRating")
    edu = _read("EducationLevel")
    rating = _read("RatingLevel")
    sat = _read("SatisfiedLevel")
    emp["HireDate"] = pd.to_datetime(emp["HireDate"])
    perf["ReviewDate"] = pd.to_datetime(perf["ReviewDate"], format="%m/%d/%Y")
    return emp, perf, edu, rating, sat


def build():
    emp, perf, edu, rating, sat = load_raw()

    dim_department = (emp[["Department"]].drop_duplicates().sort_values("Department")
                      .reset_index(drop=True).rename(columns={"Department": "department_name"}))
    dim_department.insert(0, "department_key", range(1, len(dim_department) + 1))

    dim_job_role = (emp[["JobRole", "Department"]].drop_duplicates().sort_values(["Department", "JobRole"])
                    .reset_index(drop=True).rename(columns={"JobRole": "job_role_name", "Department": "department_name"}))
    dim_job_role.insert(0, "job_role_key", range(1, len(dim_job_role) + 1))

    dim_education = edu.rename(columns={"EducationLevelID": "education_key", "EducationLevel": "education_level"})
    dim_sat = sat.rename(columns={"SatisfactionID": "satisfaction_key", "SatisfactionLevel": "satisfaction_level"})
    dim_rating = rating.rename(columns={"RatingID": "rating_key", "RatingLevel": "rating_level"})

    dates = pd.concat([emp["HireDate"], perf["ReviewDate"]]).drop_duplicates().sort_values()
    dim_date = pd.DataFrame({
        "date_key": dates.dt.strftime("%Y%m%d").astype(int),
        "date": dates.dt.date.astype(str),
        "year": dates.dt.year, "quarter": dates.dt.quarter, "month": dates.dt.month,
    })

    e = emp.merge(dim_department, left_on="Department", right_on="department_name") \
           .merge(dim_job_role, left_on=["JobRole", "Department"], right_on=["job_role_name", "department_name"])
    dim_employee = pd.DataFrame({
        "employee_id": e["EmployeeID"],
        "first_name": e["FirstName"], "last_name": e["LastName"],
        "gender": e["Gender"], "age": e["Age"], "ethnicity": e["Ethnicity"],
        "marital_status": e["MaritalStatus"], "state": e["State"],
        "education_key": e["Education"], "education_field": e["EducationField"],
        "department_key": e["department_key"], "job_role_key": e["job_role_key"],
        "business_travel": e["BusinessTravel"], "distance_from_home_km": e["DistanceFromHome (KM)"],
        "over_time": e["OverTime"], "hire_date_key": e["HireDate"].dt.strftime("%Y%m%d").astype(int),
    })
    fact_payroll = pd.DataFrame({
        "employee_id": e["EmployeeID"], "salary": e["Salary"], "stock_option_level": e["StockOptionLevel"],
    })
    fact_attrition = pd.DataFrame({
        "employee_id": e["EmployeeID"],
        "attrited": (e["Attrition"] == "Yes").astype(int),
        "years_at_company": e["YearsAtCompany"],
        "years_in_most_recent_role": e["YearsInMostRecentRole"],
        "years_since_last_promotion": e["YearsSinceLastPromotion"],
        "years_with_curr_manager": e["YearsWithCurrManager"],
    })
    fact_review = pd.DataFrame({
        "review_id": perf["PerformanceID"], "employee_id": perf["EmployeeID"],
        "review_date_key": perf["ReviewDate"].dt.strftime("%Y%m%d").astype(int),
        "env_satisfaction_key": perf["EnvironmentSatisfaction"],
        "job_satisfaction_key": perf["JobSatisfaction"],
        "relationship_satisfaction_key": perf["RelationshipSatisfaction"],
        "work_life_balance_key": perf["WorkLifeBalance"],
        "training_offered": perf["TrainingOpportunitiesWithinYear"],
        "training_taken": perf["TrainingOpportunitiesTaken"],
        "self_rating_key": perf["SelfRating"], "manager_rating_key": perf["ManagerRating"],
    })

    tables = {
        "dim_department": dim_department, "dim_job_role": dim_job_role, "dim_education": dim_education,
        "dim_satisfaction_level": dim_sat, "dim_rating_level": dim_rating, "dim_date": dim_date,
        "dim_employee": dim_employee, "fact_payroll": fact_payroll,
        "fact_attrition": fact_attrition, "fact_performance_review": fact_review,
    }
    WAREHOUSE.unlink(missing_ok=True)
    with sqlite3.connect(WAREHOUSE) as con:
        for name, df in tables.items():
            df.to_sql(name, con, index=False)
        con.executescript(VIEWS)
    print(f"Warehouse written to {WAREHOUSE}")
    for name, df in tables.items():
        print(f"  {name:<26} {len(df):>6} rows")


VIEWS = """
CREATE VIEW vw_employee_review_summary AS
SELECT employee_id,
       COUNT(*)                                   AS n_reviews,
       AVG(env_satisfaction_key)                  AS avg_env_satisfaction,
       AVG(job_satisfaction_key)                  AS avg_job_satisfaction,
       AVG(relationship_satisfaction_key)         AS avg_relationship_satisfaction,
       AVG(work_life_balance_key)                 AS avg_work_life_balance,
       SUM(training_offered)                      AS total_training_offered,
       SUM(training_taken)                        AS total_training_taken,
       AVG(self_rating_key)                       AS avg_self_rating,
       AVG(manager_rating_key)                    AS avg_manager_rating
FROM fact_performance_review GROUP BY employee_id;

CREATE VIEW vw_attrition_by_department AS
SELECT d.department_name, COUNT(*) AS headcount, SUM(a.attrited) AS leavers,
       ROUND(100.0 * SUM(a.attrited) / COUNT(*), 1) AS attrition_rate_pct,
       ROUND(AVG(p.salary), 0) AS avg_salary
FROM dim_employee e
JOIN fact_attrition a USING (employee_id)
JOIN fact_payroll p USING (employee_id)
JOIN dim_department d USING (department_key)
GROUP BY d.department_name;

CREATE VIEW vw_attrition_by_role AS
SELECT r.department_name, r.job_role_name, COUNT(*) AS headcount, SUM(a.attrited) AS leavers,
       ROUND(100.0 * SUM(a.attrited) / COUNT(*), 1) AS attrition_rate_pct
FROM dim_employee e
JOIN fact_attrition a USING (employee_id)
JOIN dim_job_role r USING (job_role_key)
GROUP BY r.department_name, r.job_role_name;

CREATE VIEW vw_kpi_overview AS
SELECT
  (SELECT COUNT(*) FROM dim_employee) AS headcount,
  (SELECT ROUND(100.0 * AVG(attrited), 1) FROM fact_attrition) AS attrition_rate_pct,
  (SELECT ROUND(AVG((env_satisfaction_key + job_satisfaction_key + relationship_satisfaction_key
                     + work_life_balance_key) / 4.0), 2) FROM fact_performance_review) AS avg_satisfaction_1to5,
  (SELECT ROUND(1.0 * SUM(training_taken) / NULLIF(SUM(training_offered), 0), 2)
     FROM fact_performance_review) AS training_uptake_ratio;
"""

if __name__ == "__main__":
    build()
