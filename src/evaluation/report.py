from __future__ import annotations

from pathlib import Path

from src.utils.io import ensure_dir, read_json, write_json


def build_experiment_report(experiments_dir: Path, output_dir: Path, config_path: Path | None = None) -> None:
    ensure_dir(output_dir)
    config = read_json(config_path) if config_path else {"report_name": "baseline_report"}

    experiment_rows = []
    if experiments_dir.exists():
        for baseline_dir in sorted(path for path in experiments_dir.iterdir() if path.is_dir()):
            for subject_dir in sorted(path for path in baseline_dir.iterdir() if path.is_dir()):
                status_file = subject_dir / "baseline_status.json"
                if status_file.exists():
                    payload = read_json(status_file)
                    experiment_rows.append(payload)

    report = {
        "report_name": config.get("report_name", "baseline_report"),
        "num_experiments": len(experiment_rows),
        "experiments": experiment_rows,
    }
    write_json(output_dir / f"{report['report_name']}.json", report)
