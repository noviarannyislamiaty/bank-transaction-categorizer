import pandas as pd
import pytest

from ledgercat.categorizer import HybridCategorizer
from ledgercat.rules import RuleEngine

HIST = pd.DataFrame([
    ("POS PURCHASE AMBERLY CAFE #1", -12.0, "Meals & Entertainment"),
    ("CARD PURCHASE AMBERLY CAFE 10/01", -10.0, "Meals & Entertainment"),
    ("POS PURCHASE BELLHAVEN BISTRO", -30.0, "Meals & Entertainment"),
    ("POS PURCHASE EMBERLYN FUEL STOP", -50.0, "Fuel & Vehicle"),
    ("POS PURCHASE FOXGLOVE FUEL STOP", -45.0, "Fuel & Vehicle"),
    ("POS PURCHASE GREYSTONE PETRO STATION", -60.0, "Fuel & Vehicle"),
    ("ACH CREDIT INKWELL DESIGN STUDIO", 2000.0, "Sales Income"),
    ("ACH CREDIT JUNIPER DESIGN STUDIO", 2500.0, "Sales Income"),
] * 2, columns=["description", "amount", "category"])

RULES = RuleEngine.from_dicts([{"name": "fee", "contains": "SERVICE FEE", "category": "Bank Fees"},
                               {"name": "cafe-override", "contains": "AMBERLY CAFE", "direction": "debit",
                                "min_amount": 500, "category": "Travel"}])


def frame(rows):
    return pd.DataFrame(rows, columns=["account_id", "description", "amount"])


@pytest.fixture(scope="module")
def model():
    return HybridCategorizer.train(HIST, RULES, threshold=0.6)


def test_priority_rule_then_memory_then_ml(model):
    out = model.categorize(frame([
        ("A", "MONTHLY SERVICE FEE 10/01", -10.0),
        ("A", "DEBIT CARD AMBERLY CAFE REF9", -11.0),
        ("A", "AMBERLY CAFE*1 MAPLEWOOD", -900.0),
        ("A", "POS PURCHASE KESTRELBY FUEL STOP", -52.0),
    ]))
    assert list(out["source"][:3]) == ["rule", "memory", "rule"]
    assert out["category"].iloc[0] == "Bank Fees" and out["rule"].iloc[0] == "fee"
    assert out["category"].iloc[1] == "Meals & Entertainment"
    assert out["category"].iloc[2] == "Travel"
    assert out["source"].iloc[3] in ("ml", "review")
    assert out["category"].iloc[3] == "Fuel & Vehicle"
    assert set(out.columns) >= {"merchant", "merchant_key", "confidence", "needs_review"}


def test_high_threshold_sends_ml_lines_to_review(model):
    strict = HybridCategorizer(RULES, model.memory, model.classifier, threshold=0.999)
    out = strict.categorize(frame([("A", "QQQ UNKNOWN THING", -3.0)]))
    assert out["source"].iloc[0] == "review" and bool(out["needs_review"].iloc[0])
    assert out["category"].iloc[0]  # still carries a suggestion


class FakeLLM:
    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def categorize(self, d, a):
        self.calls.append(d)
        return self.answer


def test_llm_only_called_for_review_lines(model):
    llm = FakeLLM(("Office Supplies", 0.95))
    hybrid = HybridCategorizer(RULES, model.memory, model.classifier, threshold=0.999, llm=llm)
    out = hybrid.categorize(frame([("A", "MONTHLY SERVICE FEE", -10.0), ("A", "QQQ UNKNOWN", -3.0)]))
    assert llm.calls == ["QQQ UNKNOWN"]
    assert out["source"].tolist() == ["rule", "llm"] and out["category"].iloc[1] == "Office Supplies"


def test_low_confidence_llm_answer_is_ignored(model):
    hybrid = HybridCategorizer(RULES, model.memory, model.classifier, threshold=0.999,
                               llm=FakeLLM(("Office Supplies", 0.3)))
    out = hybrid.categorize(frame([("A", "QQQ UNKNOWN", -3.0)]))
    assert out["source"].iloc[0] == "review"


def test_without_classifier_everything_unmatched_goes_to_review(model):
    h = HybridCategorizer(RULES, model.memory, None)
    out = h.categorize(frame([("A", "ZZZ NEVER SEEN", -1.0)]))
    assert out["source"].iloc[0] == "review" and out["category"].iloc[0] == "Uncategorized"
