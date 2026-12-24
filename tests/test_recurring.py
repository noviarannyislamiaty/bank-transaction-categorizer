import numpy as np
import pandas as pd

from ledgercat.recurring import classify_cadence, detect_recurring


def series(key, dates, amounts, acct="A"):
    return pd.DataFrame({"account_id": acct, "merchant_key": key, "date": pd.to_datetime(dates),
                         "amount": amounts, "category": "Software Subscriptions"})


def test_classify_cadence():
    assert classify_cadence(np.array([30, 31, 28])) == "monthly"
    assert classify_cadence(np.array([14, 14])) == "biweekly"
    assert classify_cadence(np.array([7, 7, 7])) == "weekly"
    assert classify_cadence(np.array([45, 50])) is None
    assert classify_cadence(np.array([])) is None


def test_detects_monthly_subscription_and_next_date():
    df = series("ZEPHYRINE APP", ["2026-01-05", "2026-02-05", "2026-03-05", "2026-04-05"], [-11.99] * 4)
    out = detect_recurring(df)
    assert len(out) == 1
    r = out.iloc[0]
    assert r["cadence"] == "monthly" and r["occurrences"] == 4 and bool(r["is_fixed_amount"])
    assert str(r["next_expected"]) == "2026-05-05"
    assert abs(r["annualized_cost"] - 11.99 * 12) < 0.5


def test_irregular_spending_not_recurring():
    df = series("AMBERLY CAFE", ["2026-01-02", "2026-01-20", "2026-01-23", "2026-03-15", "2026-03-16"],
                [-12, -40, -7, -22, -18])
    assert detect_recurring(df).empty


def test_variable_amount_rejected_but_moderate_variation_ok():
    dates = ["2026-01-10", "2026-02-10", "2026-03-10", "2026-04-10"]
    assert len(detect_recurring(series("ELMSWORTH ENERGY", dates, [-170, -190, -160, -185]))) == 1
    assert detect_recurring(series("X Y", dates, [-10, -400, -20, -900])).empty


def test_pending_posted_pair_collapsed():
    df = series("KESTRELBY DESIGN", ["2026-01-05", "2026-01-06", "2026-02-05", "2026-03-05"], [-12.0] * 4)
    out = detect_recurring(df)
    assert len(out) == 1 and out.iloc[0]["occurrences"] == 3


def test_min_occurrences_and_direction_split():
    df = pd.concat([
        series("A B", ["2026-01-01", "2026-02-01"], [-5, -5]),
        series("C D", ["2026-01-01", "2026-01-15", "2026-01-29", "2026-02-12"], [100.0] * 4),
    ])
    out = detect_recurring(df)
    assert list(out["merchant_key"]) == ["C D"] and out.iloc[0]["direction"] == "credit"
    assert out.iloc[0]["cadence"] == "biweekly"


def test_empty_input():
    assert detect_recurring(pd.DataFrame(columns=["account_id", "merchant_key", "date", "amount"])).empty
