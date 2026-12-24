"""Recurring-payment / subscription detection.

Groups lines by (account, merchant key, direction) and looks at the gaps
between consecutive dates. A series is recurring when it has at least
``min_occurrences`` lines, the median gap matches a known cadence and the
gaps and amounts are stable enough.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CADENCES = {  # name: (median gap low, high, nominal days)
    "weekly": (6, 8, 7),
    "biweekly": (13, 15, 14),
    "monthly": (27, 33, 30.44),
    "quarterly": (85, 96, 91.3),
    "yearly": (355, 375, 365.25),
}


def classify_cadence(gaps_days: np.ndarray) -> str | None:
    if len(gaps_days) == 0:
        return None
    med = float(np.median(gaps_days))
    for name, (lo, hi, _nominal) in CADENCES.items():
        if lo <= med <= hi:
            return name
    return None


def _collapse_close(g: pd.DataFrame, collapse_days: int) -> pd.DataFrame:
    """Keep one line per cluster of lines that are <= collapse_days apart (pending/posted pairs)."""
    keep, last = [], None
    for idx, d in zip(g.index, g["date"]):
        if last is None or (d - last).days > collapse_days:
            keep.append(idx)
            last = d
    return g.loc[keep]


def detect_recurring(df: pd.DataFrame, min_occurrences: int = 3, max_gap_cv: float = 0.25,
                     max_amount_cv: float = 0.30, collapse_days: int = 3) -> pd.DataFrame:
    """Return one row per detected recurring series.

    Required columns: account_id, date, amount, merchant_key. ``category``
    and ``merchant`` are carried through when present.
    """
    cols = ["account_id", "merchant", "merchant_key", "direction", "category", "cadence",
            "occurrences", "avg_amount", "amount_cv", "first_date", "last_date", "next_expected",
            "is_fixed_amount", "annualized_cost"]
    if df.empty:
        return pd.DataFrame(columns=cols)
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"])
    work["direction"] = np.where(work["amount"] > 0, "credit", "debit")
    rows = []
    for (acct, key, direction), g in work.groupby(["account_id", "merchant_key", "direction"]):
        if len(g) < min_occurrences or not key:
            continue
        g = _collapse_close(g.sort_values("date"), collapse_days)
        if len(g) < min_occurrences:
            continue
        gaps = g["date"].diff().dt.days.dropna().to_numpy(dtype=float)
        gaps = gaps[gaps > 0]
        if len(gaps) < min_occurrences - 1:
            continue
        cadence = classify_cadence(gaps)
        if cadence is None:
            continue
        gap_cv = float(np.std(gaps) / np.mean(gaps))
        amounts = g["amount"].abs().to_numpy(dtype=float)
        amount_cv = float(np.std(amounts) / np.mean(amounts)) if np.mean(amounts) else 0.0
        if gap_cv > max_gap_cv or amount_cv > max_amount_cv:
            continue
        nominal = CADENCES[cadence][2]
        last = g["date"].iloc[-1]
        cat = g["category"].mode().iloc[0] if "category" in g else ""
        merchant = g["merchant"].mode().iloc[0] if "merchant" in g else key.title()
        avg = float(np.mean(amounts))
        rows.append({
            "account_id": acct, "merchant": merchant, "merchant_key": key, "direction": direction,
            "category": cat, "cadence": cadence, "occurrences": int(len(g)),
            "avg_amount": round(avg, 2), "amount_cv": round(amount_cv, 4),
            "first_date": g["date"].iloc[0].date(), "last_date": last.date(),
            "next_expected": (last + pd.Timedelta(days=round(nominal))).date(),
            "is_fixed_amount": amount_cv < 0.01,
            "annualized_cost": round(avg * 365.25 / nominal, 2),
        })
    out = pd.DataFrame(rows, columns=cols)
    return out.sort_values(["account_id", "annualized_cost"], ascending=[True, False]).reset_index(drop=True)
