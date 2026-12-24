import numpy as np
import pandas as pd
import pytest

from ledgercat.evaluate import (TimeAssumptions, classification_metrics, duplicate_metrics, hours_saved,
                                hybrid_metrics, threshold_sweep)


def test_classification_metrics():
    m = classification_metrics(["a", "a", "b", "b"], ["a", "b", "b", "b"])
    assert m["accuracy"] == 0.75 and 0 < m["macro_f1"] < 1
    assert np.isnan(classification_metrics([], [])["accuracy"])


def test_hybrid_metrics_coverage():
    r = pd.DataFrame({"source": ["rule", "memory", "ml", "review"], "category": ["x", "y", "z", "q"],
                      "true_category": ["x", "y", "w", "q"]})
    m = hybrid_metrics(r)
    assert m["coverage_auto"] == 0.75 and m["review_queue"] == 1
    assert m["auto_accuracy"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["by_source"]["ml"]["accuracy"] == 0.0


def test_threshold_sweep_coverage_non_increasing():
    rng = np.random.default_rng(0)
    conf = rng.random(200)
    cats = ["a"] * 200
    truth = ["a" if c > 0.3 else "b" for c in conf]
    fixed = np.zeros(200, dtype=bool)
    sw = threshold_sweep(cats, conf, fixed, truth)
    assert (np.diff(sw["coverage"]) <= 0).all()
    assert sw["auto_accuracy"].iloc[-1] == 1.0


def test_hours_saved_math():
    h = hours_saved(n_lines=3600, n_review=360, n_auto_errors=60, n_dup_flags=0,
                    assumptions=TimeAssumptions(30, 10, 60))
    assert h["manual_hours"] == 30.0
    assert h["assisted_hours"] == 2.0
    assert h["hours_saved"] == 28.0 and h["percent_time_saved"] == pytest.approx(93.3, abs=0.1)


def test_duplicate_metrics():
    m = duplicate_metrics(pd.Series([True, True, False, False]), pd.Series([True, False, True, False]))
    assert m["precision"] == 0.5 and m["recall"] == 0.5
