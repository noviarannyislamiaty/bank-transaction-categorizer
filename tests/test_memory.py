from ledgercat.memory import MerchantMemory


def test_lookup_requires_min_count_and_purity():
    m = MerchantMemory(min_count=2, min_purity=0.9)
    m.learn("POS PURCHASE AMBERLY CAFE #1", -10, "Meals & Entertainment")
    assert m.lookup("AMBERLY CAFE*22", -12) is None  # seen once only
    m.learn("CARD PURCHASE AMBERLY CAFE 10/01", -8, "Meals & Entertainment")
    assert m.lookup("AMBERLY CAFE*22", -12) == ("Meals & Entertainment", 1.0)


def test_ambiguous_merchant_not_trusted():
    m = MerchantMemory()
    for cat in ["Office Supplies"] * 6 + ["Meals & Entertainment"] * 4:
        m.learn("POS PURCHASE ASHGROVE GENERAL STORE", -30, cat)
    assert m.lookup("ASHGROVE GENERAL STORE", -30) is None


def test_direction_is_part_of_key():
    m = MerchantMemory(min_count=1)
    m.learn("JUNIPER OFFICE MART", -40, "Office Supplies")
    assert m.lookup("JUNIPER OFFICE MART", 40) is None
    assert m.lookup("JUNIPER OFFICE MART", -5)[0] == "Office Supplies"


def test_json_roundtrip(tmp_path):
    m = MerchantMemory(min_count=1).fit(["A CAFE", "B FUEL"], [-1, -2], ["Meals & Entertainment", "Fuel & Vehicle"])
    p = tmp_path / "mem.json"
    m.to_json(p)
    m2 = MerchantMemory.from_json(p, min_count=1)
    assert len(m2) == 2 and m2.lookup("B FUEL", -3)[0] == "Fuel & Vehicle"
