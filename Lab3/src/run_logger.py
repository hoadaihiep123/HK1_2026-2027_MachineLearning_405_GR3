"""Append-only JSONL run log. One line per model run (schema: KE_HOACH_LAB3.md 7.1)."""
from __future__ import annotations

import json
import subprocess
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from typing import Any

import pandas as pd

from .config import LOG_FILE, RANDOM_STATE, ROOT

_PACKAGES = (
    "pandas",
    "numpy",
    "scikit-learn",
    "scipy",
    "matplotlib",
    "seaborn",
    "opencv-python",
    "scikit-learn-extra",
)


@lru_cache(maxsize=1)
def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else None


@lru_cache(maxsize=1)
def _package_versions() -> dict[str, str]:
    versions = {}
    for name in _PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return versions


def _json_default(obj: Any) -> Any:
    """Make numpy scalars/arrays and Paths JSON-safe."""
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "item"):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def log_run(
    notebook: str,
    algorithm: str,
    params: dict | None = None,
    metrics: dict | None = None,
    runtime_sec: float | None = None,
    artifacts: list[str] | None = None,
    dataset: dict | None = None,
    status: str = "ok",
    error: str | None = None,
    path: Path = LOG_FILE,
) -> dict:
    """Append one run record to the JSONL log and return it."""
    now = datetime.now(timezone.utc)
    record = {
        "run_id": f"{now:%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:6]}",
        "timestamp_utc": now.isoformat(timespec="seconds"),
        "notebook": notebook,
        "algorithm": algorithm,
        "params": params or {},
        "random_state": RANDOM_STATE,
        "dataset": dataset,
        "metrics": metrics or {},
        "runtime_sec": runtime_sec,
        "artifacts": artifacts or [],
        "git_commit": _git_commit(),
        "package_versions": _package_versions(),
        "status": status,
        "error": error,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, default=_json_default) + "\n")
    return record


def read_runs(path: Path = LOG_FILE) -> pd.DataFrame:
    """Read the run log back as a DataFrame (empty if the file does not exist)."""
    if not path.exists():
        return pd.DataFrame()
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        test_log = Path(tmp) / "runs.jsonl"
        first = log_run(
            "self-check",
            "dummy",
            params={"k": 2},
            metrics={"silhouette": 0.5},
            runtime_sec=0.01,
            path=test_log,
        )
        assert first["run_id"] and first["status"] == "ok"
        assert read_runs(test_log).shape[0] == 1
        log_run("self-check", "dummy", status="error", error="demo", path=test_log)
        assert read_runs(test_log).shape[0] == 2
    print("run_logger self-check OK")
