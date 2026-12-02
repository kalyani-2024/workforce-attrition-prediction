"""Shared paths and constants for the attrition pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW_HR = RAW / "hr_analytics"
RAW_IBM = RAW / "ibm" / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
WAREHOUSE = ROOT / "data" / "warehouse" / "hr_warehouse.db"
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

for d in (WAREHOUSE.parent, PROCESSED, OUTPUTS, MODELS, REPORTS, FIGURES):
    d.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_FOLDS = 5

TARGET = "attrited"
ID_COL = "employee_id"

# Columns kept OUT of the model on purpose:
#  - protected / sensitive attributes (used only in the fairness check)
#  - hire date and review dates/counts: they leak the label (see README "Leakage")
PROTECTED = ["gender", "ethnicity", "marital_status", "age", "state"]

CATEGORICAL = ["department", "job_role", "business_travel", "education_field", "over_time"]
NUMERIC = [
    "distance_from_home_km", "education", "salary", "stock_option_level",
    "years_at_company", "years_in_most_recent_role", "years_since_last_promotion",
    "years_with_curr_manager",
    # engineered
    "salary_vs_role_median", "salary_vs_dept_median", "promotion_gap_ratio",
    "promotion_stagnant", "role_tenure_ratio", "manager_tenure_ratio",
    "training_ratio", "training_taken", "training_offered",
    "env_satisfaction", "job_satisfaction", "relationship_satisfaction",
    "work_life_balance", "overall_satisfaction",
    "self_rating", "manager_rating", "rating_gap",
]
FEATURES = NUMERIC + CATEGORICAL

# Human-readable names for SHAP plots, the dashboard CSV and LLM prompts
FEATURE_LABELS = {
    "distance_from_home_km": "Commute distance (km)",
    "education": "Education level",
    "salary": "Salary",
    "stock_option_level": "Stock option level",
    "years_at_company": "Tenure (years)",
    "years_in_most_recent_role": "Years in current role",
    "years_since_last_promotion": "Years since last promotion",
    "years_with_curr_manager": "Years with current manager",
    "salary_vs_role_median": "Salary vs role median",
    "salary_vs_dept_median": "Salary vs department median",
    "promotion_gap_ratio": "Promotion gap (share of tenure)",
    "promotion_stagnant": "No promotion in 5+ years",
    "role_tenure_ratio": "Share of tenure in current role",
    "manager_tenure_ratio": "Share of tenure with current manager",
    "training_ratio": "Training uptake ratio (taken / offered)",
    "training_taken": "Training sessions taken (last yr)",
    "training_offered": "Training sessions offered (last yr)",
    "env_satisfaction": "Environment satisfaction",
    "job_satisfaction": "Job satisfaction",
    "relationship_satisfaction": "Relationship satisfaction",
    "work_life_balance": "Work-life balance",
    "overall_satisfaction": "Overall satisfaction (avg of 4 dimensions)",
    "self_rating": "Self rating",
    "manager_rating": "Manager rating",
    "rating_gap": "Self vs manager rating gap",
    "department": "Department",
    "job_role": "Job role",
    "business_travel": "Business travel",
    "education_field": "Education field",
    "over_time": "Overtime",
}
