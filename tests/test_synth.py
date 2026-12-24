import re

import pandas as pd

from ledgercat.parser import load_statements
from ledgercat.synth import CATEGORY_SPECS, generate


def test_seed_is_deterministic(tmp_path):
    generate(tmp_path / "a", seed=3)
    generate(tmp_path / "b", seed=3)
    for f in (tmp_path / "a" / "raw").glob("*.csv"):
        assert f.read_text() == (tmp_path / "b" / "raw" / f.name).read_text()
    assert (tmp_path / "a" / "labels.csv").read_text() == (tmp_path / "b" / "labels.csv").read_text()


def test_every_parsed_row_has_a_label(dataset):
    data_dir, meta = dataset
    raw = load_statements(sorted((data_dir / "raw").glob("*.csv")))
    labels = pd.read_csv(data_dir / "labels.csv")
    assert raw["fingerprint"].isin(labels["fingerprint"]).all()
    assert labels["fingerprint"].is_unique
    assert set(labels["category"]) <= set(CATEGORY_SPECS)


def test_three_layouts_and_overlaps(dataset):
    data_dir, meta = dataset
    names = [p.name for p in (data_dir / "raw").glob("*.csv")]
    assert {n.split("__")[0] for n in names} == {"harborline", "northgate", "quillmark"}
    assert meta["overlap_rows_between_exports"] > 0
    assert meta["injected_near_duplicates"] > 0


def test_only_fake_masked_account_ids(dataset):
    data_dir, _ = dataset
    text = " ".join(p.read_text() for p in (data_dir / "raw").glob("*.csv"))
    ids = set(re.findall(r"ACCT-[A-Z0-9]+-[A-Z]+", text))
    assert ids and all(re.fullmatch(r"ACCT-XX\d{4}-DEMO", i) for i in ids)
    assert not re.search(r"\b\d{9,}\b", text)  # no long account-like numbers


def test_banks_marked_fictional(dataset):
    _, meta = dataset
    assert all("(fictional)" in b for b in meta["banks"].values())
