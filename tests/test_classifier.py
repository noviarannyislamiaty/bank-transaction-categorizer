import numpy as np
import pytest

from ledgercat.classifier import TransactionClassifier, amount_bucket, build_text

TRAIN = [
    ("POS PURCHASE AMBERLY CAFE #1 MAPLEWOOD", -12.0, "Meals & Entertainment"),
    ("CARD PURCHASE BELLHAVEN BISTRO RIVERTON", -40.0, "Meals & Entertainment"),
    ("DEBIT CARD COPPERLEAF COFFEE HOUSE REF1", -6.0, "Meals & Entertainment"),
    ("POS PURCHASE DRIFTMOOR CAFE #9", -9.0, "Meals & Entertainment"),
    ("POS PURCHASE EMBERLYN FUEL STOP #2", -55.0, "Fuel & Vehicle"),
    ("CARD PURCHASE FOXGLOVE PETRO STATION", -60.0, "Fuel & Vehicle"),
    ("DEBIT CARD GREYSTONE FUEL STOP REF2", -48.0, "Fuel & Vehicle"),
    ("POS PURCHASE HOLLOWELL PETRO STATION", -52.0, "Fuel & Vehicle"),
    ("ACH CREDIT INKWELL DESIGN STUDIO INV1", 2000.0, "Sales Income"),
    ("DEPOSIT JASPERTON DENTAL GROUP REF3", 1500.0, "Sales Income"),
    ("ACH CREDIT KINDLEWOOD ARCHITECTS INV2", 3100.0, "Sales Income"),
    ("MOBILE DEPOSIT LARKSPUR DESIGN STUDIO 4", 900.0, "Sales Income"),
] * 3


@pytest.fixture(scope="module")
def clf():
    d, a, c = zip(*TRAIN)
    return TransactionClassifier().fit(d, a, c)


def test_build_text_has_direction_and_bucket():
    t = build_text("POS PURCHASE AMBERLY CAFE #1", -12.0)
    assert "AMBERLY CAFE" in t and "__DEBIT__" in t and "__AMT" in t
    assert "__CREDIT__" in build_text("DEPOSIT X", 10)


def test_amount_bucket_monotonic():
    buckets = [amount_bucket(x) for x in (0.5, 5, 50, 500, 5000, 5e9)]
    nums = [int(b.strip("_AMT")) for b in buckets]
    assert nums == sorted(nums) and nums[-1] == 9


def test_generalises_to_unseen_merchants(clf):
    preds, conf = clf.predict(["POS PURCHASE ZEPHYRINE CAFE #7", "CARD PURCHASE ROOKWOOD FUEL STOP",
                               "ACH CREDIT MOSSBANK DESIGN STUDIO INV8"], [-11.0, -50.0, 1800.0])
    assert preds == ["Meals & Entertainment", "Fuel & Vehicle", "Sales Income"]
    assert (conf > 0.4).all()


def test_proba_rows_sum_to_one(clf):
    p = clf.predict_proba(["SOMETHING ELSE"], [-3.0])
    assert p.shape == (1, 3) and np.isclose(p.sum(), 1.0)


def test_unfitted_raises():
    with pytest.raises(RuntimeError):
        TransactionClassifier().predict_proba(["x"], [1.0])


def test_save_load_roundtrip(clf, tmp_path):
    p = tmp_path / "m.pkl"
    clf.save(p)
    again = TransactionClassifier.load(p)
    assert again.predict(["DRIFTMOOR CAFE"], [-5.0])[0] == clf.predict(["DRIFTMOOR CAFE"], [-5.0])[0]
