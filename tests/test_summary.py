import pandas as pd
import pytest

from ledgercat.summary import monthly_pnl


@pytest.fixture
def pnl():
    df = pd.DataFrame({
        "date": pd.to_datetime(["2026-10-03", "2026-10-10", "2026-11-02", "2026-11-05", "2026-11-20", "2026-11-21"]),
        "amount": [2000.0, -100.0, 1500.0, -2400.0, -500.0, 25.0],
        "category": ["Sales Income", "Meals & Entertainment", "Sales Income", "Rent & Lease",
                     "Owner Transfers", "Refunds & Other Income"],
    })
    return monthly_pnl(df)


def line(pnl, name):
    return pnl.set_index("line").loc[name]


def test_months_and_totals(pnl):
    assert {"2026-10", "2026-11", "Total"} <= set(pnl.columns)
    assert line(pnl, "Total Income")["Total"] == 3525.0
    assert line(pnl, "Total Expenses")["Total"] == 2500.0
    assert line(pnl, "Meals & Entertainment")["2026-10"] == 100.0  # costs shown positive


def test_net_income_excludes_owner_transfers(pnl):
    assert line(pnl, "Net Income")["2026-10"] == 1900.0
    assert line(pnl, "Net Income")["2026-11"] == 1500.0 + 25.0 - 2400.0
    assert line(pnl, "Owner Transfers")["Total"] == 500.0
    assert line(pnl, "Owner Transfers")["kind"] == "non_pl"


def test_every_account_listed_even_if_zero(pnl):
    from ledgercat.accounts import CHART_OF_ACCOUNTS
    assert {a.name for a in CHART_OF_ACCOUNTS} <= set(pnl["line"])
    assert line(pnl, "Insurance")["Total"] == 0.0


def test_unknown_category_reported():
    df = pd.DataFrame({"date": pd.to_datetime(["2026-10-01"]), "amount": [-5.0], "category": ["Uncategorized"]})
    assert monthly_pnl(df).attrs["uncategorized"] == ["Uncategorized"]
