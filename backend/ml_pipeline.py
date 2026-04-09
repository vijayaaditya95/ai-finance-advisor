"""Aggregations, insights, and training."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.model import MonthlySpendModel
from backend.utils import dataframe_to_records, load_transactions

MODEL_PATH = Path(__file__).resolve().parent / "trained_model.joblib"


def _monthly_for_json(monthly: pd.DataFrame) -> pd.DataFrame:
    out = monthly.copy()
    out["month"] = out["month"].dt.strftime("%Y-%m-%d")
    return out


def monthly_rollup(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()
    g = df.groupby("month", as_index=False).agg(
        income=("amount", lambda s: float(s[s > 0].sum())),
        expenses=("amount", lambda s: float(-s[s < 0].sum())),
        net=("amount", "sum"),
    )
    return g.sort_values("month").reset_index(drop=True)


def category_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    expenses = df[df["amount"] < 0].copy()
    if expenses.empty:
        return pd.DataFrame(columns=["category", "total"])
    expenses["abs_amount"] = -expenses["amount"]
    g = expenses.groupby("category", as_index=False)["abs_amount"].sum()
    return g.rename(columns={"abs_amount": "total"}).sort_values("total", ascending=False).reset_index(drop=True)


def build_training_matrix(monthly: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if len(monthly) < 3:
        raise ValueError("Need at least 3 months of data to train")
    m = monthly.copy()
    m["net_lag1"] = m["net"].shift(1)
    m["expenses_lag1"] = m["expenses"].shift(1)
    m = m.dropna()
    X = m[["net_lag1", "expenses_lag1"]].values
    y = m["net"].values
    return X, y, ["net_lag1", "expenses_lag1"]


def train_and_save(df: pd.DataFrame | None = None) -> dict[str, Any]:
    if df is None:
        df = load_transactions()
    monthly = monthly_rollup(df)
    X, y, names = build_training_matrix(monthly)
    model = MonthlySpendModel()
    model.fit(X, y, names)
    last = monthly.iloc[-1]
    lag_row = np.array([float(last["net"]), float(last["expenses"])])
    forecast = model.predict_next(lag_row)
    model.save(MODEL_PATH)
    return {
        "months_used": int(len(monthly)),
        "forecast_next_month_net": round(forecast, 2),
        "model_path": str(MODEL_PATH),
    }


def insights_payload(df: pd.DataFrame) -> dict[str, Any]:
    monthly = monthly_rollup(df)
    cats = category_breakdown(df)
    total_income = float(df.loc[df["amount"] > 0, "amount"].sum())
    total_expenses = float(-df.loc[df["amount"] < 0, "amount"].sum())
    net = float(df["amount"].sum())

    alerts: list[dict[str, str]] = []
    if total_expenses > total_income * 0.9 and total_income > 0:
        alerts.append(
            {
                "level": "warning",
                "title": "High spend ratio",
                "detail": "Expenses are above 90% of recorded income for this period.",
            }
        )
    top = cats.head(3)
    if not top.empty:
        top_cat = top.iloc[0]["category"]
        top_pct = float(top.iloc[0]["total"] / total_expenses * 100) if total_expenses > 0 else 0
        alerts.append(
            {
                "level": "info",
                "title": "Top spending category",
                "detail": f"{top_cat} accounts for about {top_pct:.0f}% of expenses.",
            }
        )

    forecast: float | None = None
    try:
        if len(monthly) >= 3:
            X, y, names = build_training_matrix(monthly)
            model = MonthlySpendModel()
            model.fit(X, y, names)
            last = monthly.iloc[-1]
            lag_row = np.array([float(last["net"]), float(last["expenses"])])
            forecast = round(model.predict_next(lag_row), 2)
    except (RuntimeError, ValueError):
        forecast = None

    return {
        "summary": {
            "total_income": round(total_income, 2),
            "total_expenses": round(total_expenses, 2),
            "net": round(net, 2),
        },
        "monthly": _monthly_for_json(monthly).to_dict(orient="records"),
        "by_category": cats.to_dict(orient="records"),
        "alerts": alerts,
        "forecast_next_month_net": forecast,
        "transactions": dataframe_to_records(df),
    }
