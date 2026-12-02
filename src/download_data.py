"""Download both Kaggle datasets into data/raw/ (skipped if already present)."""
import os
import shutil

from config import RAW_HR, RAW_IBM

DATASETS = [
    ("mahmoudemadabdallah/hr-analytics-employee-attrition-and-performance", RAW_HR, RAW_HR / "Employee.csv"),
    ("pavansubhasht/ibm-hr-analytics-attrition-dataset", RAW_IBM.parent, RAW_IBM),
]


def main():
    for slug, dst, marker in DATASETS:
        if marker.exists():
            print(f"  {slug}: already in {dst}")
            continue
        import kagglehub
        path = kagglehub.dataset_download(slug)
        dst.mkdir(parents=True, exist_ok=True)
        for f in os.listdir(path):
            if f.endswith(".csv"):
                shutil.copy(os.path.join(path, f), dst)
        print(f"  {slug}: downloaded to {dst}")


if __name__ == "__main__":
    main()
