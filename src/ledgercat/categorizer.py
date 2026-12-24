"""Hybrid categoriser: rules -> merchant memory -> ML -> (optional LLM) -> review.

Each line gets a ``category``, the ``source`` that decided it, a
``confidence`` and a ``needs_review`` flag. Lines whose best guess is below
the confidence threshold still carry a *suggested* category so the reviewer
only has to confirm or correct it.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .classifier import TransactionClassifier
from .memory import MerchantMemory
from .merchant import clean_merchant, merchant_key
from .rules import RuleEngine

SOURCE_RULE = "rule"
SOURCE_MEMORY = "memory"
SOURCE_ML = "ml"
SOURCE_LLM = "llm"
SOURCE_REVIEW = "review"


@dataclass
class HybridCategorizer:
    rules: RuleEngine
    memory: MerchantMemory
    classifier: TransactionClassifier | None
    threshold: float = 0.6
    llm: object | None = None  # anything with .categorize(description, amount) -> (cat, conf) | None
    llm_threshold: float = 0.8

    @classmethod
    def train(cls, labelled: pd.DataFrame, rules: RuleEngine, threshold: float = 0.6,
              llm=None, memory_kwargs: dict | None = None) -> "HybridCategorizer":
        """Train memory + classifier from a frame with description, amount, category."""
        mem = MerchantMemory(**(memory_kwargs or {})).fit(
            labelled["description"], labelled["amount"], labelled["category"])
        clf = TransactionClassifier().fit(labelled["description"], labelled["amount"], labelled["category"])
        return cls(rules=rules, memory=mem, classifier=clf, threshold=threshold, llm=llm)

    def categorize(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        n = len(out)
        cats: list[str | None] = [None] * n
        sources = [""] * n
        confs = [0.0] * n
        rule_names = [""] * n
        descs = out["description"].tolist()
        amts = out["amount"].astype(float).tolist()
        accts = out["account_id"].tolist() if "account_id" in out else [None] * n

        pending: list[int] = []
        for i in range(n):
            rule = self.rules.match(descs[i], amts[i], accts[i])
            if rule is not None:
                cats[i], sources[i], confs[i], rule_names[i] = rule.category, SOURCE_RULE, 1.0, rule.name
                continue
            hit = self.memory.lookup(descs[i], amts[i])
            if hit is not None:
                cats[i], sources[i], confs[i] = hit[0], SOURCE_MEMORY, float(hit[1])
                continue
            pending.append(i)

        if pending and self.classifier is not None:
            preds, probs = self.classifier.predict([descs[i] for i in pending], [amts[i] for i in pending])
            for i, p, c in zip(pending, preds, probs):
                cats[i], confs[i] = p, float(c)
                sources[i] = SOURCE_ML if c >= self.threshold else SOURCE_REVIEW

        if self.llm is not None:
            for i in range(n):
                if sources[i] in (SOURCE_REVIEW, ""):
                    res = self.llm.categorize(descs[i], amts[i])
                    if res is not None and res[1] >= self.llm_threshold:
                        cats[i], confs[i], sources[i] = res[0], float(res[1]), SOURCE_LLM
        for i in range(n):
            if sources[i] == "":
                sources[i] = SOURCE_REVIEW
                cats[i] = cats[i] or "Uncategorized"

        out["merchant"] = [clean_merchant(d).title() for d in descs]
        out["merchant_key"] = [merchant_key(d) for d in descs]
        out["category"] = cats
        out["source"] = sources
        out["confidence"] = [round(c, 4) for c in confs]
        out["rule"] = rule_names
        out["needs_review"] = [s == SOURCE_REVIEW for s in sources]
        return out
