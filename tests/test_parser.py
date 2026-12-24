from datetime import date

import pytest

from ledgercat.parser import (ParseError, fingerprint, infer_day_first, parse_amount, parse_date,
                              read_statement)


@pytest.mark.parametrize("raw,expected", [
    ("12.50", 12.5), ("-12.50", -12.5), ("$1,234.56", 1234.56), ("(45.10)", -45.10),
    ("45.10-", -45.10), ("1.234,56", 1234.56), ("12,5", 12.5), ("1,234", 1234.0),
    ("100.00 DR", -100.0), ("100.00 CR", 100.0), ("+7", 7.0), ("USD 9.99", 9.99),
    ("-$3.00", -3.0), (5, 5.0),
])
def test_parse_amount_variants(raw, expected):
    assert parse_amount(raw) == pytest.approx(expected)


@pytest.mark.parametrize("raw", ["", "  ", None, "-"])
def test_parse_amount_blank_is_none(raw):
    assert parse_amount(raw) is None


def test_parse_amount_garbage_raises():
    with pytest.raises(ParseError):
        parse_amount("abc")


def test_infer_day_first():
    assert infer_day_first(["03/04/2026", "25/04/2026"]) is True
    assert infer_day_first(["04/25/2026", "03/04/2026"]) is False
    assert infer_day_first(["02.01.2026"]) is True
    assert infer_day_first(["01/02/2026"]) is False  # ambiguous -> month first


def test_parse_date_formats():
    assert parse_date("2026-03-04") == date(2026, 3, 4)
    assert parse_date("03/04/2026") == date(2026, 3, 4)
    assert parse_date("03/04/2026", day_first=True) == date(2026, 4, 3)
    assert parse_date("04.03.2026", day_first=True) == date(2026, 3, 4)
    with pytest.raises(ParseError):
        parse_date("not a date")


DEBIT_CREDIT = """Some Bank (fictional) - Statement Export
Account: ACCT-XX0001-DEMO

Date,Description,Debit,Credit,Balance
01/05/2026,POS PURCHASE AMBERLY CAFE #0012,$12.40,,"$987.60"
01/06/2026,ACH CREDIT QUAYSIDE ARCHITECTS INV1,,"$1,500.00","$2,487.60"
"""

SIGNED_SEMICOLON = """Transaction Date;Details;Amount;Currency;Account
2026-02-01;AUTOPAY ZEPHYRINE APP SUITE 1;-11.99;USD;ACCT-XX0002-DEMO
2026-02-03;DEPOSIT JUNIPER FLORIST;250.00;USD;ACCT-XX0002-DEMO
"""

TYPE_COLUMN = """Posted,Payee,Memo,Amount,Type
02.01.2026,YARROWBY AUTO SERVICE,*346237 EASTBROOK,"45,55",DR
13.01.2026,OAKHURST DENTAL GROUP,ACH CREDIT INV9,"1.200,00",CR
"""


def test_debit_credit_layout_with_preamble():
    df = read_statement(text=DEBIT_CREDIT, source_name="x.csv")
    assert list(df["amount"]) == [-12.40, 1500.00]
    assert set(df["account_id"]) == {"ACCT-XX0001-DEMO"}
    assert df["date"].iloc[0] == date(2026, 1, 5)


def test_signed_semicolon_layout():
    df = read_statement(text=SIGNED_SEMICOLON)
    assert list(df["amount"]) == [-11.99, 250.0]
    assert df["account_id"].iloc[0] == "ACCT-XX0002-DEMO"
    assert df["date"].iloc[1] == date(2026, 2, 3)


def test_type_column_layout_joins_payee_and_memo_and_uses_filename_account():
    df = read_statement(text=TYPE_COLUMN, source_name="quillmark__ACCT-XX0003-DEMO__2026Q1.csv")
    assert list(df["amount"]) == [-45.55, 1200.0]
    assert df["description"].iloc[0] == "YARROWBY AUTO SERVICE *346237 EASTBROOK"
    assert df["date"].iloc[1] == date(2026, 1, 13)
    assert df["account_id"].iloc[0] == "ACCT-XX0003-DEMO"


def test_header_synonyms_case_insensitive():
    text = "POSTING DATE,Narrative,Withdrawal,Deposit\n2026-01-01,FEE,1.00,\n"
    df = read_statement(text=text, account_id="ACCT-XX9-DEMO")
    assert df["amount"].iloc[0] == -1.0


def test_missing_header_raises():
    with pytest.raises(ParseError):
        read_statement(text="foo,bar\n1,2\n")


def test_header_only_returns_empty_frame():
    df = read_statement(text="Date,Description,Amount\n")
    assert df.empty and "fingerprint" in df.columns


def test_fingerprint_normalises_whitespace_and_case():
    a = fingerprint("A", date(2026, 1, 1), -5, "pos  purchase cafe")
    b = fingerprint("A", date(2026, 1, 1), -5.0, "POS PURCHASE CAFE ")
    assert a == b
    assert a != fingerprint("A", date(2026, 1, 2), -5, "POS PURCHASE CAFE")


def test_parses_generated_exports(dataset):
    from ledgercat.parser import load_statements
    data_dir, meta = dataset
    df = load_statements(sorted((data_dir / "raw").glob("*.csv")))
    assert df["account_id"].nunique() == len(meta["accounts"])
    assert df["date"].min().year == 2026 and df["date"].max().year == 2026
    assert (df["amount"] != 0).all()
