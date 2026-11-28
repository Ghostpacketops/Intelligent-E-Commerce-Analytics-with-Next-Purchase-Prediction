"""Print or explicitly execute the ordered retail analytics workflow."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from project_config import PROJECT_ROOT


STAGES: dict[str, tuple[str, ...]] = {
    "validate": (
        "quality_check.py",
        "duplicate_check.py",
        "check_dates.py",
        "financial_check.py",
    ),
    "build": (
        "clean_retail_data.py",
        "verify_cleaned.py",
        "eda_analysis.py",
        "create_visualizations.py",
    ),
    "forecast": (
        "prepare_forecasting_data.py",
        "train_sales_forecasting.py",
        "evaluate_forecasting_baseline.py",
        "forecasting_error_analysis.py",
        "forecasting_feature_importance.py",
    ),
    "refund": (
        "prepare_refund_data.py",
        "train_refund_prediction.py",
        "tune_refund_threshold.py",
        "final_refund_evaluation.py",
    ),
}


def selected_scripts(selected_stages: list[str]) -> list[str]:
    stages = list(STAGES) if "all" in selected_stages else selected_stages
    return [script for stage in stages for script in STAGES[stage]]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Display the project workflow by default. Use --execute only when "
            "you intentionally want to regenerate data, models, or reports."
        )
    )
    parser.add_argument(
        "--stage",
        action="append",
        choices=("validate", "build", "forecast", "refund", "all"),
        default=None,
        help="Workflow stage to include. Repeat for multiple stages.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Run the selected scripts. Without this flag, only print the plan.",
    )
    args = parser.parse_args()

    scripts = selected_scripts(args.stage or ["all"])
    print("\n===== RETAIL PIPELINE PLAN =====")
    for number, script in enumerate(scripts, start=1):
        print(f"{number:02d}. python scripts/{script}")

    if not args.execute:
        print("\nDry run only. No files were changed.")
        print("Add --execute only after backing up generated data, models, and reports.")
        return

    print("\nExecuting selected stage(s)...")
    for script in scripts:
        script_path = Path(PROJECT_ROOT, "scripts", script)
        print(f"\n>>> {script}")
        subprocess.run([sys.executable, str(script_path)], check=True, cwd=PROJECT_ROOT)


if __name__ == "__main__":
    main()
