"""Merchant memory: "last time this merchant was X".

Keyed by (merchant key, direction) so that a refund from a supplier does not
inherit the supplier's expense category. A merchant is only trusted when it
has been seen ``min_count`` times and the dominant category share (purity)
is at least ``min_purity``; ambiguous merchants (e.g. a general store used
for both supplies and meals) are left to the classifier / review queue.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from .merchant import merchant_key


def _direction(amount: float) -> str:
    return "credit" if amount > 0 else "debit"


class MerchantMemory:
    def __init__(self, min_count: int = 2, min_purity: float = 0.9) -> None:
        self.min_count = min_count
        self.min_purity = min_purity
        self._counts: dict[str, Counter] = defaultdict(Counter)

    @staticmethod
    def key(description: str, amount: float) -> str:
        return f"{merchant_key(description)}|{_direction(amount)}"

    def learn(self, description: str, amount: float, category: str) -> None:
        self._counts[self.key(description, amount)][category] += 1

    def fit(self, descriptions, amounts, categories) -> "MerchantMemory":
        for d, a, c in zip(descriptions, amounts, categories):
            self.learn(d, a, c)
        return self

    def lookup(self, description: str, amount: float) -> tuple[str, float] | None:
        counts = self._counts.get(self.key(description, amount))
        if not counts:
            return None
        total = sum(counts.values())
        cat, n = counts.most_common(1)[0]
        purity = n / total
        if total < self.min_count or purity < self.min_purity:
            return None
        return cat, purity

    def __len__(self) -> int:
        return len(self._counts)

    def to_json(self, path: str | Path) -> None:
        data = {k: dict(v) for k, v in self._counts.items()}
        Path(path).write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path, **kwargs) -> "MerchantMemory":
        mem = cls(**kwargs)
        for k, v in json.loads(Path(path).read_text(encoding="utf-8")).items():
            mem._counts[k] = Counter(v)
        return mem
