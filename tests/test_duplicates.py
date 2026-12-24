from datetime import date

import pandas as pd

from ledgercat.duplicates import flag_possible_duplicates, remove_overlap_duplicates
from ledgercat.parser import fingerprint


def row(src, d, amt, desc, acct="A"):
    return {"account_id": acct, "date": d, "amount": amt, "description": desc, "source_file": src,
            "fingerprint": fingerprint(acct, d, amt, desc)}


def test_overlap_duplicates_removed_across_files_only():
    df = pd.DataFrame([
        row("q1.csv", date(2026, 3, 31), -10.0, "POS PURCHASE AMBERLY CAFE #1"),
        row("q1.csv", date(2026, 3, 31), -10.0, "POS PURCHASE AMBERLY CAFE #1"),  # same file: keep
        row("q2.csv", date(2026, 3, 31), -10.0, "POS PURCHASE AMBERLY CAFE #1"),  # overlap: drop
        row("q2.csv", date(2026, 4, 2), -20.0, "POS PURCHASE BELLHAVEN BISTRO"),
    ])
    kept, removed = remove_overlap_duplicates(df)
    assert len(kept) == 3 and len(removed) == 1
    assert removed.iloc[0]["source_file"] == "q2.csv"


def test_possible_duplicates_flagged_within_window():
    df = pd.DataFrame([
        row("f", date(2026, 5, 1), -33.10, "POS PURCHASE JUNIPER CAFE #1"),
        row("f", date(2026, 5, 2), -33.10, "POS PENDING JUNIPER CAFE #1"),
        row("f", date(2026, 5, 20), -33.10, "POS PURCHASE JUNIPER CAFE #3"),  # outside window
        row("f", date(2026, 5, 2), -33.10, "POS PURCHASE JUNIPER CAFE", acct="B"),  # other account
    ])
    out = flag_possible_duplicates(df, window_days=3)
    flags = out["possible_duplicate_of"].tolist()
    assert flags[0] == "" and flags[1] == df.iloc[0]["fingerprint"]
    assert flags[2] == "" and flags[3] == ""


def test_chain_of_three_flags_only_second():
    df = pd.DataFrame([row("f", date(2026, 5, d), -9.0, f"X SHOP REF{d}") for d in (1, 2, 3)])
    out = flag_possible_duplicates(df)
    # 2nd is flagged as dup of 1st; 3rd is not chained onto an already-flagged line
    assert (out["possible_duplicate_of"] != "").tolist() == [False, True, False]


def test_empty():
    kept, removed = remove_overlap_duplicates(pd.DataFrame(columns=["fingerprint", "source_file"]))
    assert kept.empty and removed.empty
