from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the full PFA analysis and report pipeline."
    )
    parser.add_argument(
        "--data",
        type=Path,
        help="Path to the authorized CSV. Defaults to PFA_DATA_PATH or the scenario path.",
    )
    parser.add_argument(
        "--skip-report",
        action="store_true",
        help="Run the analysis stages without rebuilding the DOCX report.",
    )
    parser.add_argument(
        "--template",
        type=Path,
        help="Path to the course report template used by build_report.py.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_environment = os.environ.copy()
    path_entries = [
        str(PROJECT_ROOT / "src"),
        str(PROJECT_ROOT / ".deps"),
    ]
    existing = project_environment.get("PYTHONPATH")
    if existing:
        path_entries.append(existing)
    project_environment["PYTHONPATH"] = os.pathsep.join(path_entries)

    stages = [
        "01_data_audit.py",
        "02_modeling.py",
        "03_interpretability.py",
        "04_build_findings.py",
    ]
    data_stages = {"01_data_audit.py", "02_modeling.py", "03_interpretability.py"}
    for stage in stages:
        command = [sys.executable, str(PROJECT_ROOT / "scripts" / stage)]
        if args.data and stage in data_stages:
            command.extend(["--data", str(args.data.resolve())])
        print(f"Running {stage}...", flush=True)
        subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            env=project_environment,
            check=True,
        )

    if not args.skip_report:
        print("Building DOCX report...", flush=True)
        report_command = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "build_report.py"),
        ]
        if args.template:
            report_command.extend(["--template", str(args.template.resolve())])
        subprocess.run(
            report_command,
            cwd=PROJECT_ROOT,
            env=project_environment,
            check=True,
        )

    print("Pipeline completed successfully.")


if __name__ == "__main__":
    main()
