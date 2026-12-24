"""Formatted Excel workbook export (openpyxl)."""
from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
HEADER_FONT = Font(bold=True, color="FFFFFF")
SUBTOTAL_FILL = PatternFill("solid", fgColor="DDEBF7")
TOTAL_FILL = PatternFill("solid", fgColor="BDD7EE")
REVIEW_FILL = PatternFill("solid", fgColor="FFF2CC")
DUP_FILL = PatternFill("solid", fgColor="FCE4D6")
THIN = Side(style="thin", color="9BC2E6")
MONEY = '#,##0.00;[Red]-#,##0.00'


def _write_table(ws, df: pd.DataFrame, money_cols=(), pct_cols=(), date_cols=(), start_row: int = 1) -> None:
    for j, col in enumerate(df.columns, start=1):
        c = ws.cell(row=start_row, column=j, value=str(col))
        c.fill, c.font = HEADER_FILL, HEADER_FONT
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for i, row in enumerate(df.itertuples(index=False), start=start_row + 1):
        for j, val in enumerate(row, start=1):
            if isinstance(val, pd.Timestamp):
                val = val.to_pydatetime().date()
            elif hasattr(val, "item") and not isinstance(val, (str, bytes)):
                val = val.item()
            ws.cell(row=i, column=j, value=val)
    for j, col in enumerate(df.columns, start=1):
        letter = get_column_letter(j)
        fmt = MONEY if col in money_cols else "0.0%" if col in pct_cols else "yyyy-mm-dd" if col in date_cols else None
        if fmt:
            for i in range(start_row + 1, start_row + 1 + len(df)):
                ws.cell(row=i, column=j).number_format = fmt
        width = max([len(str(col))] + [len(str(v)) for v in df[col].head(300)]) + 2
        ws.column_dimensions[letter].width = min(max(width, 9), 48)
    ws.freeze_panes = ws.cell(row=start_row + 1, column=1)
    if len(df):
        ws.auto_filter.ref = f"A{start_row}:{get_column_letter(len(df.columns))}{start_row + len(df)}"


def export_workbook(path: str | Path, transactions: pd.DataFrame, pnl: pd.DataFrame,
                    recurring: pd.DataFrame, duplicates_removed: pd.DataFrame,
                    metrics: dict | None = None, title: str = "Ledgerleaf Bookkeeping (fictional)") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook()

    # --- P&L summary -------------------------------------------------------
    ws = wb.active
    ws.title = "P&L Summary"
    ws["A1"] = f"{title} - Monthly P&L by category (synthetic demo data)"
    ws["A1"].font = Font(bold=True, size=13)
    ws["A2"] = f"Generated {datetime.now():%Y-%m-%d}. Lines awaiting review are included with their suggested category."
    ws["A2"].font = Font(italic=True, color="666666")
    view = pnl.drop(columns=["kind"]).rename(columns={"code": "Code", "line": "Account"})
    month_cols = [c for c in view.columns if c not in ("Code", "Account")]
    _write_table(ws, view, money_cols=month_cols, start_row=4)
    for i, kind in enumerate(pnl["kind"], start=5):
        fill = SUBTOTAL_FILL if kind == "subtotal" else TOTAL_FILL if kind == "total" else None
        if fill:
            for j in range(1, len(view.columns) + 1):
                cell = ws.cell(row=i, column=j)
                cell.fill, cell.font = fill, Font(bold=True)
                cell.border = Border(top=THIN, bottom=THIN)
        if kind == "non_pl":
            ws.cell(row=i, column=2).font = Font(italic=True, color="666666")
    ws.column_dimensions["B"].width = 28

    # --- Transactions -------------------------------------------------------
    ws = wb.create_sheet("Transactions")
    cols = [c for c in ["date", "account_id", "description", "merchant", "amount", "category",
                        "source", "confidence", "rule", "needs_review", "possible_duplicate_of",
                        "source_file"] if c in transactions.columns]
    tx = transactions[cols].sort_values(["account_id", "date"]).reset_index(drop=True)
    _write_table(ws, tx, money_cols=("amount",), pct_cols=("confidence",), date_cols=("date",))
    if "needs_review" in tx.columns and len(tx):
        col = get_column_letter(cols.index("needs_review") + 1)
        for i, flag in enumerate(tx["needs_review"], start=2):
            if flag:
                ws[f"{col}{i}"].fill = REVIEW_FILL

    # --- Review queue -------------------------------------------------------
    ws = wb.create_sheet("Review Queue")
    rq = transactions[transactions.get("needs_review", False) == True]  # noqa: E712
    rq = rq[[c for c in cols if c in rq.columns]].rename(columns={"category": "suggested_category"})
    rq = rq.sort_values("confidence").reset_index(drop=True)
    rq["approved_category"] = ""
    _write_table(ws, rq, money_cols=("amount",), pct_cols=("confidence",), date_cols=("date",))
    for i in range(2, len(rq) + 2):
        ws.cell(row=i, column=len(rq.columns)).fill = REVIEW_FILL

    # --- Recurring ----------------------------------------------------------
    ws = wb.create_sheet("Recurring")
    _write_table(ws, recurring, money_cols=("avg_amount", "annualized_cost"), pct_cols=("amount_cv",),
                 date_cols=("first_date", "last_date", "next_expected"))

    # --- Duplicates ---------------------------------------------------------
    ws = wb.create_sheet("Duplicates")
    flagged = transactions[transactions.get("possible_duplicate_of", "") != ""] if len(transactions) else transactions
    dup_view = pd.concat([
        duplicates_removed.assign(status="removed (overlapping export)")[
            ["date", "account_id", "description", "amount", "source_file", "status"]],
        flagged.assign(status="flagged for review")[["date", "account_id", "description", "amount",
                                                     "source_file", "status"]],
    ], ignore_index=True)
    _write_table(ws, dup_view, money_cols=("amount",), date_cols=("date",))
    for i, st in enumerate(dup_view["status"], start=2):
        if st.startswith("flagged"):
            ws.cell(row=i, column=6).fill = DUP_FILL

    # --- Metrics ------------------------------------------------------------
    if metrics:
        ws = wb.create_sheet("Metrics")
        flat = [(k, v) for k, v in _flatten(metrics)]
        _write_table(ws, pd.DataFrame(flat, columns=["metric", "value"]))
        ws.column_dimensions["A"].width = 52
        ws.column_dimensions["B"].width = 22
    wb.save(path)
    return path


def _flatten(d: dict, prefix: str = ""):
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            yield from _flatten(v, key + ".")
        elif isinstance(v, (list, tuple)):
            yield key, ", ".join(map(str, v))
        elif isinstance(v, (date, datetime)):
            yield key, v.isoformat()
        else:
            yield key, v
