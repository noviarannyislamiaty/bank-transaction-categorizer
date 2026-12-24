import json

import pytest

from ledgercat.rules import Rule, RuleEngine


def test_contains_and_regex():
    r = Rule(category="Bank Fees", contains="service fee")
    assert r.matches("MONTHLY SERVICE FEE 10/01", -10)
    assert not r.matches("AMBERLY CAFE", -10)
    r2 = Rule(category="Payroll", regex=r"payroll\s+run")
    assert r2.matches("ACH DEBIT PAYROLL RUN PPD", -6000)


def test_direction_and_amount_filters():
    r = Rule(category="Refunds & Other Income", contains="REFUND", direction="credit", max_amount=500)
    assert r.matches("AIRWAYS REFUND", 120)
    assert not r.matches("AIRWAYS REFUND", -120)
    assert not r.matches("AIRWAYS REFUND", 900)
    r2 = Rule(category="Travel", contains="AIR", min_amount=100)
    assert not r2.matches("AIR SHUTTLE", -50)


def test_merchant_and_account_filters():
    r = Rule(category="Rent & Lease", merchant="COPPERLEAF PROPERTY", account_id="ACCT-XX1-DEMO")
    assert r.matches("ACH DEBIT COPPERLEAF PROPERTY MGMT ID1", -2400, "ACCT-XX1-DEMO")
    assert not r.matches("ACH DEBIT COPPERLEAF PROPERTY MGMT ID1", -2400, "ACCT-XX2-DEMO")


def test_validation():
    with pytest.raises(ValueError):
        Rule(category="Not A Category", contains="x")
    with pytest.raises(ValueError):
        Rule(category="Travel")
    with pytest.raises(ValueError):
        Rule(category="Travel", contains="x", direction="sideways")


def test_first_matching_rule_wins(tmp_path):
    rules = [{"name": "a", "contains": "FEE", "category": "Bank Fees"},
             {"name": "b", "contains": "WIRE", "category": "Professional Fees"}]
    p = tmp_path / "rules.json"
    p.write_text(json.dumps(rules))
    eng = RuleEngine.from_json(p)
    assert eng.match("WIRE TRANSFER FEE", -15).name == "a"
    assert eng.match("AMBERLY CAFE", -15) is None


def test_default_rules_file_is_valid(dataset):
    data_dir, _ = dataset
    eng = RuleEngine.from_json(data_dir / "rules.json")
    assert eng.match("ACH DEBIT PAYROLL RUN PPD ID1", -6000).category == "Payroll"
    assert eng.match("MOBILE DEPOSIT X AIRWAYS REFUND 1", 50).category == "Refunds & Other Income"
