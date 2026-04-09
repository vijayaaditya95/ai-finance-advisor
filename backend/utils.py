"""CSV loading and validation for finance data."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_COLUMNS = ("date", "category", "amount", "description")


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def default_data_path() -> Path:
    return project_root() / "data.csv"


def load_transactions(path: Path | None = None) -> pd.DataFrame:
    p = path or default_data_path()
    if not p.exists():
        raise FileNotFoundError(f"Data file not found: {p}")
    df = pd.read_csv(p)
    return validate_and_normalize(df)


def validate_and_normalize(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}. Expected: {list(REQUIRED_COLUMNS)}")
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    if out["date"].isna().any():
        raise ValueError(f"Invalid dates in {int(out['date'].isna().sum())} row(s)")
    out["amount"] = pd.to_numeric(out["amount"], errors="coerce")
    if out["amount"].isna().any():
        raise ValueError("Amount column must be numeric")
    out["category"] = out["category"].astype(str).str.strip()
    out["description"] = out["description"].astype(str)
    return out.sort_values("date").reset_index(drop=True)


def dataframe_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    tmp = df.copy()
    tmp["date"] = tmp["date"].dt.strftime("%Y-%m-%d")
    return tmp.to_dict(orient="records")


def save_upload(content: bytes, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(content)
