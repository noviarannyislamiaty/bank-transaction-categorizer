"""ML text classifier: TF-IDF char n-grams + word n-grams + logistic regression.

The input text is the cleaned merchant string plus two synthetic tokens:
direction (``__CREDIT__`` / ``__DEBIT__``) and an amount bucket. Character
n-grams (``char_wb``, 2-5) make the model robust to truncation and typos in
bank descriptors and let it generalise from words like "CAFE" or "FUEL" to
merchants it has never seen.
"""
from __future__ import annotations

import math
import pickle
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from .merchant import clean_merchant


def _make_logreg(C: float, random_state: int) -> LogisticRegression:
    # scikit-learn >= 1.10 renamed the inverse regularisation C to alpha = 1/C
    params = LogisticRegression().get_params()
    reg = {"alpha": 1.0 / C} if "alpha" in params else {"C": C}
    return LogisticRegression(max_iter=3000, random_state=random_state, **reg)


def amount_bucket(amount: float) -> str:
    a = abs(amount)
    if a < 1:
        return "__AMT0__"
    return f"__AMT{min(int(math.log10(a) * 2), 9)}__"


def build_text(description: str, amount: float) -> str:
    direction = "__CREDIT__" if amount > 0 else "__DEBIT__"
    return f"{clean_merchant(description)} {direction} {amount_bucket(amount)}"


class TransactionClassifier:
    def __init__(self, C: float = 8.0, random_state: int = 0) -> None:
        self.pipeline = Pipeline([
            ("features", FeatureUnion([
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1,
                                         sublinear_tf=True, lowercase=True)),
                ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), token_pattern=r"[^ ]+",
                                         sublinear_tf=True, lowercase=True)),
            ])),
            ("clf", _make_logreg(C, random_state)),
        ])
        self._fitted = False

    def fit(self, descriptions, amounts, categories) -> "TransactionClassifier":
        texts = [build_text(d, a) for d, a in zip(descriptions, amounts)]
        self.pipeline.fit(texts, list(categories))
        self._fitted = True
        return self

    @property
    def classes_(self) -> np.ndarray:
        return self.pipeline.named_steps["clf"].classes_

    def predict_proba(self, descriptions, amounts) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Classifier is not fitted")
        texts = [build_text(d, a) for d, a in zip(descriptions, amounts)]
        return self.pipeline.predict_proba(texts)

    def predict(self, descriptions, amounts) -> tuple[list[str], np.ndarray]:
        proba = self.predict_proba(descriptions, amounts)
        idx = proba.argmax(axis=1)
        return [str(self.classes_[i]) for i in idx], proba[np.arange(len(idx)), idx]

    def save(self, path: str | Path) -> None:
        with Path(path).open("wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path: str | Path) -> "TransactionClassifier":
        with Path(path).open("rb") as fh:
            return pickle.load(fh)
