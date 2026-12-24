"""Parse and normalise messy bank CSV exports into one canonical table.

Handles, without per-bank code paths:

* preamble lines before the real header (account banner, blank lines)
* comma / semicolon / tab delimiters (sniffed)
* header synonyms (``Date`` / ``Posted`` / ``Transaction Date`` ...)
* debit+credit columns, a signed amount column, or an unsigned amount plus a
  DR/CR type column
* US ``$1,234.56``, European ``1.234,56``, parentheses negatives, trailing
  minus and ``CR``/``DR`` suffixes
* date formats ISO, US ``MM/DD/YYYY``, European ``DD.MM.YYYY`` / ``DD/MM/YYYY``
  (day-first is inferred from the whole column, not row by row)

Output columns: account_id, date, description, amount (signed; negative =
money out), source_file, row_in_file, fingerprint.
"""
from __future__ import annotations

import csv
import io
import re
from datetime import date, datetime
from pathlib import Path
from typing import Iterable

import pandas as pd

HEADER_SYNONYMS: dict[str, tuple[str, ...]] = {
    "date": ("date", "transaction date", "posted", "posting date", "post date", "value date", "booking date"),
    "description": ("description", "details", "narrative", "transaction details", "particulars"),
    "payee": ("payee", "merchant", "counterparty", "name"),
    "memo": ("memo", "reference", "notes", "remarks"),
    "debit": ("debit", "withdrawal", "withdrawals", "money out", "paid out"),
    "credit": ("credit", "deposit", "deposits", "money in", "paid in"),
    "amount": ("amount", "transaction amount", "value"),
    "type": ("type", "dr/cr", "cr/dr", "direction", "debit/credit"),
    "account": ("account", "account number", "account id"),
}

_ACCOUNT_RE = re.compile(r"account\s*[:#]?\s*([A-Z0-9][A-Z0-9\-*]+)", re.IGNORECASE)
_FILENAME_ACCOUNT_RE = re.compile(r"(ACCT-[A-Z0-9]+-DEMO)", re.IGNORECASE)


class ParseError(ValueError):
    """Raised when a file cannot be mapped to the canonical schema."""


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def fingerprint(account_id: str, d: date, amount: float, description: str) -> str:
    """Stable identity of a statement line, used for exact duplicate detection."""
    return f"{account_id}|{d.isoformat()}|{round(float(amount), 2):.2f}|{normalize_ws(description).upper()}"


def parse_amount(value) -> float | None:
    """Parse a money string into a float. Returns None for blank cells."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        if pd.isna(value):
            return None
        return float(value)
    s = str(value).strip()
    if not s or s in {"-", "--"}:
        return None
    negative = False
    upper = s.upper()
    if upper.endswith("CR"):
        s = s[:-2].strip()
    elif upper.endswith("DR"):
        s = s[:-2].strip()
        negative = True
    if s.startswith("(") and s.endswith(")"):
        negative = True
        s = s[1:-1]
    if s.endswith("-"):
        negative = True
        s = s[:-1]
    if s.startswith("-"):
        negative = True
        s = s[1:]
    elif s.startswith("+"):
        s = s[1:]
    s = re.sub(r"[^\d.,]", "", s)
    if not s:
        raise ParseError(f"Not an amount: {value!r}")
    last_comma, last_dot = s.rfind(","), s.rfind(".")
    if last_comma > last_dot:
        # comma is the decimal separator only if followed by 1-2 digits
        decimals = len(s) - last_comma - 1
        if decimals in (1, 2):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    else:
        s = s.replace(",", "")
    result = float(s)
    return -result if negative else result


_DATE_FORMATS_MONTH_FIRST = ("%m/%d/%Y", "%m/%d/%y", "%m-%d-%Y")
_DATE_FORMATS_DAY_FIRST = ("%d/%m/%Y", "%d/%m/%y", "%d.%m.%Y", "%d.%m.%y", "%d-%m-%Y")
_DATE_FORMATS_UNAMBIGUOUS = ("%Y-%m-%d", "%Y/%m/%d", "%d %b %Y", "%b %d %Y", "%d-%b-%Y", "%Y%m%d")


def infer_day_first(values: Iterable[str]) -> bool:
    """Decide day-first vs month-first from a whole column.

    Dotted dates are European by convention. Otherwise if any first component
    exceeds 12 the column is day-first; if any second component exceeds 12 it
    is month-first; fully ambiguous columns default to month-first.
    """
    first_over = second_over = False
    dotted = False
    for v in values:
        v = str(v).strip()
        if "." in v:
            dotted = True
        parts = re.split(r"[/.\-]", v)
        if len(parts) != 3 or len(parts[0]) == 4:
            continue
        try:
            a, b = int(parts[0]), int(parts[1])
        except ValueError:
            continue
        first_over |= a > 12
        second_over |= b > 12
    if dotted or (first_over and not second_over):
        return True
    return False


def parse_date(value: str, day_first: bool = False) -> date:
    s = normalize_ws(value)
    formats = _DATE_FORMATS_UNAMBIGUOUS + (
        _DATE_FORMATS_DAY_FIRST + _DATE_FORMATS_MONTH_FIRST if day_first
        else _DATE_FORMATS_MONTH_FIRST + _DATE_FORMATS_DAY_FIRST)
    for fmt in formats:
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    raise ParseError(f"Unrecognised date: {value!r}")


def _canonical(header: str) -> str | None:
    h = normalize_ws(header).lower().strip("\ufeff")
    for key, names in HEADER_SYNONYMS.items():
        if h in names:
            return key
    return None


def _find_header(lines: list[str]) -> tuple[int, str]:
    """Return (index of header line, delimiter)."""
    for i, line in enumerate(lines[:30]):
        if not line.strip():
            continue
        for delim in (",", ";", "\t", "|"):
            cells = next(csv.reader([line], delimiter=delim))
            keys = {_canonical(c) for c in cells}
            if "date" in keys and ({"amount", "debit", "credit"} & keys):
                return i, delim
    raise ParseError("Could not find a header row with a date and an amount column")


def read_statement(path: str | Path | None = None, text: str | None = None,
                   account_id: str | None = None, source_name: str | None = None) -> pd.DataFrame:
    """Parse one export (from a path or raw text) into the canonical frame."""
    if text is None:
        if path is None:
            raise ValueError("path or text required")
        raw = Path(path).read_bytes()
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
    source = source_name or (Path(path).name if path else "<text>")
    lines = text.splitlines()
    hdr_idx, delim = _find_header(lines)

    if account_id is None:
        for line in lines[:hdr_idx]:
            m = _ACCOUNT_RE.search(line)
            if m:
                account_id = m.group(1)
                break
    if account_id is None:
        m = _FILENAME_ACCOUNT_RE.search(source)
        account_id = m.group(1) if m else "UNKNOWN"

    reader = csv.reader(io.StringIO("\n".join(lines[hdr_idx:])), delimiter=delim)
    header = next(reader)
    colmap: dict[str, int] = {}
    for idx, h in enumerate(header):
        key = _canonical(h)
        if key and key not in colmap:
            colmap[key] = idx
    if "description" not in colmap and "payee" not in colmap and "memo" not in colmap:
        raise ParseError("No description / payee / memo column")

    records = []
    for row_no, row in enumerate(reader, start=1):
        if not any(c.strip() for c in row):
            continue

        def cell(key: str) -> str:
            i = colmap.get(key)
            return row[i].strip() if i is not None and i < len(row) else ""

        records.append({
            "row_in_file": row_no, "_date": cell("date"), "_desc": cell("description"),
            "_payee": cell("payee"), "_memo": cell("memo"), "_debit": cell("debit"),
            "_credit": cell("credit"), "_amount": cell("amount"), "_type": cell("type"),
            "_account": cell("account"),
        })
    if not records:
        return pd.DataFrame(columns=["account_id", "date", "description", "amount",
                                     "source_file", "row_in_file", "fingerprint"])
    day_first = infer_day_first(r["_date"] for r in records)
    out = []
    for r in records:
        d = parse_date(r["_date"], day_first=day_first)
        parts = [r["_desc"]] if r["_desc"] else []
        if not parts:
            parts = [p for p in (r["_payee"], r["_memo"]) if p]
        desc = normalize_ws(" ".join(parts))
        if "debit" in colmap or "credit" in colmap:
            debit = parse_amount(r["_debit"]) or 0.0
            credit = parse_amount(r["_credit"]) or 0.0
            amount = abs(credit) - abs(debit)
        else:
            amount = parse_amount(r["_amount"])
            if amount is None:
                raise ParseError(f"Missing amount in {source} row {r['row_in_file']}")
            t = r["_type"].upper()
            if t in ("DR", "D", "DEBIT", "WITHDRAWAL"):
                amount = -abs(amount)
            elif t in ("CR", "C", "CREDIT", "DEPOSIT"):
                amount = abs(amount)
        acct = r["_account"] or account_id
        amount = round(amount, 2)
        out.append({"account_id": acct, "date": d, "description": desc, "amount": amount,
                    "source_file": source, "row_in_file": r["row_in_file"],
                    "fingerprint": fingerprint(acct, d, amount, desc)})
    return pd.DataFrame(out)


def load_statements(paths: Iterable[str | Path]) -> pd.DataFrame:
    frames = [read_statement(p) for p in sorted(map(Path, paths))]
    if not frames:
        raise ParseError("No statement files given")
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    return df
