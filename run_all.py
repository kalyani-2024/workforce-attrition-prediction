"""Run the full ML pipeline end to end."""
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).parent / "src"
STEPS = [
    ("Download data", "download_data.py"),
    ("Build warehouse", "build_warehouse.py"),
    ("Feature engineering", "features.py"),
    ("EDA notebook", "build_eda_notebook.py"),
    ("Train & compare models", "train_models.py"),
    ("Risk scoring + SHAP", "score_and_explain.py"),
    ("AI retention notes", "ai_insights.py"),
    ("IBM benchmark", "benchmark_ibm.py"),
    ("Evaluation report", "make_report.py"),
]

for title, script in STEPS:
    print(f"\n=== {title} ({script}) ===", flush=True)
    extra = sys.argv[1:] if script == "ai_insights.py" else []   # e.g. --bands High Medium
    r = subprocess.run([sys.executable, script, *extra], cwd=SRC)
    if r.returncode != 0:
        sys.exit(f"Step failed: {script}")
print("\nDone. See reports/ml_evaluation_report.md and outputs/.")
