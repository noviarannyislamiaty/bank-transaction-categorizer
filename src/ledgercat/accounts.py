"""Chart of accounts used by the fictional client "Ledgerleaf Bookkeeping (fictional)".

Every category belongs to one P&L section. Codes follow a small-business
style numbering (4xxx income, 6xxx operating expenses, 9xxx balance-sheet /
non-P&L movements).
"""
from __future__ import annotations

from dataclasses import dataclass

INCOME = "Income"
EXPENSE = "Expense"
NON_PL = "Non-P&L"


@dataclass(frozen=True)
class Account:
    code: str
    name: str
    section: str


CHART_OF_ACCOUNTS: tuple[Account, ...] = (
    Account("4000", "Sales Income", INCOME),
    Account("4900", "Refunds & Other Income", INCOME),
    Account("6000", "Rent & Lease", EXPENSE),
    Account("6050", "Utilities", EXPENSE),
    Account("6100", "Software Subscriptions", EXPENSE),
    Account("6150", "Telecom & Internet", EXPENSE),
    Account("6200", "Office Supplies", EXPENSE),
    Account("6250", "Meals & Entertainment", EXPENSE),
    Account("6300", "Travel", EXPENSE),
    Account("6350", "Fuel & Vehicle", EXPENSE),
    Account("6400", "Advertising & Marketing", EXPENSE),
    Account("6450", "Professional Fees", EXPENSE),
    Account("6500", "Insurance", EXPENSE),
    Account("6550", "Shipping & Postage", EXPENSE),
    Account("6600", "Payroll", EXPENSE),
    Account("6700", "Bank Fees", EXPENSE),
    Account("9100", "Owner Transfers", NON_PL),
)

CATEGORY_NAMES: tuple[str, ...] = tuple(a.name for a in CHART_OF_ACCOUNTS)
_BY_NAME = {a.name: a for a in CHART_OF_ACCOUNTS}


def get_account(name: str) -> Account:
    try:
        return _BY_NAME[name]
    except KeyError as exc:  # pragma: no cover - defensive
        raise KeyError(f"Unknown category: {name!r}") from exc


def is_valid_category(name: str) -> bool:
    return name in _BY_NAME


def section_of(name: str) -> str:
    return get_account(name).section
