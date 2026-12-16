# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
﻿"""Experiment tracking helper (MLflow, local SQLite). Always run from the repo root.
Research / paper trading only. Not financial advice."""
import subprocess
from pathlib import Path

import mlflow
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DB = "sqlite:///mlflow.db"          # lives in the repo root (gitignored)


def _git_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _data_version():
    f = ROOT / "data" / "raw" / "prices_daily.parquet"
    return str(pd.read_parquet(f, columns=["downloaded_at"])["downloaded_at"].max())


def log_run(experiment, run_name, params, metrics, artifacts=(), tags=None):
    mlflow.set_tracking_uri(DB)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        mlflow.set_tags({"git_commit": _git_hash(), "data_downloaded_at": _data_version(),
                         **(tags or {})})
        for a in artifacts:
            mlflow.log_artifact(str(a))
    print(f"Logged run '{run_name}' to MLflow experiment '{experiment}'")
