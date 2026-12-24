"""Monthly P&L-style summary per category."""
from __future__ import annotations

import pandas as pd

from .accounts import CHART_OF_ACCOUNTS, EXPENSE, INCOME, NON_PL


def monthly_pnl(df: pd.DataFrame) -> pd.DataFrame:
    """Rows = accounts grouped by section (+ subtotal rows), columns = YYYY-MM + Total.

    Income is shown positive, expenses positive (as costs). Non-P&L movements
    (owner transfers) are listed below Net Income and excluded from it.
    Lines still in the review queue are included using their suggested
    category; callers can filter ``needs_review`` first if preferred.
    """
    work = df.copy()
    work["month"] = pd.to_datetime(work["date"]).dt.strftime("%Y-%m")
    months = sorted(work["month"].unique())
    pivot = work.pivot_table(index="category", columns="month", values="amount", aggfunc="sum", fill_value=0.0)
    pivot = pivot.reindex(columns=months, fill_value=0.0)

    def section_rows(section: str, sign: float) -> list[tuple[str, str, list[float]]]:
        rows = []
        for acc in CHART_OF_ACCOUNTS:
            if acc.section != section:
                continue
            vals = pivot.loc[acc.name].tolist() if acc.name in pivot.index else [0.0] * len(months)
            rows.append((acc.code, acc.name, [sign * v for v in vals]))
        return rows

    income = section_rows(INCOME, 1.0)
    expense = section_rows(EXPENSE, -1.0)
    non_pl = section_rows(NON_PL, -1.0)
    tot = lambda rows: [sum(r[2][i] for r in rows) for i in range(len(months))]  # noqa: E731
    total_income, total_exp = tot(income), tot(expense)
    net = [a - b for a, b in zip(total_income, total_exp)]

    records = []
    records += [{"code": c, "line": n, "kind": "account", **dict(zip(months, v))} for c, n, v in income]
    records.append({"code": "", "line": "Total Income", "kind": "subtotal", **dict(zip(months, total_income))})
    records += [{"code": c, "line": n, "kind": "account", **dict(zip(months, v))} for c, n, v in expense]
    records.append({"code": "", "line": "Total Expenses", "kind": "subtotal", **dict(zip(months, total_exp))})
    records.append({"code": "", "line": "Net Income", "kind": "total", **dict(zip(months, net))})
    records += [{"code": c, "line": n, "kind": "non_pl", **dict(zip(months, v))} for c, n, v in non_pl]
    out = pd.DataFrame(records)
    out["Total"] = out[months].sum(axis=1)
    out[months + ["Total"]] = out[months + ["Total"]].round(2)
    uncategorized = set(pivot.index) - {a.name for a in CHART_OF_ACCOUNTS}
    if uncategorized:
        out.attrs["uncategorized"] = sorted(uncategorized)
    return out
