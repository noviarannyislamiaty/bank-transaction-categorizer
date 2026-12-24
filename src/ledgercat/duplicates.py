"""Duplicate detection.

Two kinds of duplicates show up when a bookkeeper imports bank exports:

1. **Overlap duplicates** - the same statement line appears in two exports
   whose date ranges overlap. Identical fingerprint, different source file.
   These are removed automatically (the first occurrence is kept).
2. **Possible duplicates** - e.g. a pending and a posted version of the same
   card payment: same account, same merchant key, same amount, dates within
   ``window_days``. These are *flagged* for review, never silently dropped,
   because two genuine identical purchases are possible.
"""
from __future__ import annotations

import pandas as pd

from .merchant import merchant_key


def remove_overlap_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop rows whose fingerprint already appeared in a *different* source file.

    Identical rows inside the same file are kept (they can be genuine).
    Returns (deduplicated frame, removed rows).
    """
    if df.empty:
        return df.copy(), df.iloc[0:0].copy()
    first_file = df.groupby("fingerprint")["source_file"].transform("first")
    is_dup = df["source_file"] != first_file
    # rows in the first file are kept even if repeated there
    return df[~is_dup].reset_index(drop=True), df[is_dup].reset_index(drop=True)


def flag_possible_duplicates(df: pd.DataFrame, window_days: int = 3) -> pd.DataFrame:
    """Add ``possible_duplicate_of`` (fingerprint of the earlier line) where found."""
    out = df.copy()
    out["possible_duplicate_of"] = ""
    if out.empty:
        return out
    if "merchant_key" not in out:
        out["merchant_key"] = [merchant_key(d) for d in out["description"]]
    out["_d"] = pd.to_datetime(out["date"])
    for (_acct, _key, _amt), g in out.groupby(["account_id", "merchant_key", "amount"]):
        if len(g) < 2:
            continue
        g = g.sort_values("_d")
        idx = g.index.tolist()
        dates = g["_d"].tolist()
        for j in range(1, len(idx)):
            gap = (dates[j] - dates[j - 1]).days
            if 0 <= gap <= window_days and out.at[idx[j - 1], "possible_duplicate_of"] == "":
                out.at[idx[j], "possible_duplicate_of"] = out.at[idx[j - 1], "fingerprint"]
    return out.drop(columns="_d")
