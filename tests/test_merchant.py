import pytest

from ledgercat.merchant import clean_merchant, merchant_key


@pytest.mark.parametrize("raw", [
    "POS PURCHASE AMBERLY CAFE #0012 MAPLEWOOD",
    "CARD PURCHASE AMBERLY CAFE RIVERTON 10/03",
    "DEBIT CARD AMBERLY CAFE REF123456",
    "AMBERLY CAFE*998877 PINEHAVEN",
    "Amberly Cafe Eastbrook 123456",
    "POS PENDING AMBERLY CAFE #0012 MAPLEWOOD",
    "PENDING CARD PURCHASE AMBERLY CAFE LAKEMONT 01/02",
])
def test_variants_share_merchant_key(raw):
    assert merchant_key(raw) == "AMBERLY CAFE"


def test_clean_merchant_removes_refs_and_masked_accounts():
    assert clean_merchant("ONLINE TRANSFER TO SAVINGS XX9123 REF55555") == "TO SAVINGS"
    assert clean_merchant("ACH DEBIT PAYROLL RUN PPD ID12345") == "PAYROLL RUN"


def test_clean_merchant_keeps_ampersand():
    assert clean_merchant("POS PURCHASE OAKHURST GAS & GO #1") == "OAKHURST GAS & GO"


def test_empty_input():
    assert clean_merchant("") == "" and merchant_key(None) == ""
