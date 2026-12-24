"""User-defined categorisation rules (highest priority, deterministic).

A rule is a JSON object with a ``category`` and at least one matcher:

``contains``   case-insensitive substring of the description
``regex``      case-insensitive regular expression
``merchant``   exact merchant key (see :func:`ledgercat.merchant.merchant_key`)

Optional filters: ``direction`` ("debit" | "credit"), ``min_amount`` /
``max_amount`` (absolute value), ``account_id``. First matching rule wins.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from .accounts import is_valid_category
from .merchant import merchant_key


@dataclass
class Rule:
    category: str
    name: str = ""
    contains: str | None = None
    regex: str | None = None
    merchant: str | None = None
    direction: str | None = None
    min_amount: float | None = None
    max_amount: float | None = None
    account_id: str | None = None

    def __post_init__(self) -> None:
        if not is_valid_category(self.category):
            raise ValueError(f"Rule {self.name!r}: unknown category {self.category!r}")
        if not (self.contains or self.regex or self.merchant):
            raise ValueError(f"Rule {self.name!r}: needs contains, regex or merchant")
        if self.direction not in (None, "debit", "credit"):
            raise ValueError(f"Rule {self.name!r}: direction must be debit or credit")
        self._re = re.compile(self.regex, re.IGNORECASE) if self.regex else None

    def matches(self, description: str, amount: float, account_id: str | None = None) -> bool:
        desc = description.upper()
        if self.contains and self.contains.upper() not in desc:
            return False
        if self._re is not None and not self._re.search(description):
            return False
        if self.merchant and merchant_key(description) != self.merchant.upper():
            return False
        if self.direction == "debit" and amount >= 0:
            return False
        if self.direction == "credit" and amount <= 0:
            return False
        if self.min_amount is not None and abs(amount) < self.min_amount:
            return False
        if self.max_amount is not None and abs(amount) > self.max_amount:
            return False
        if self.account_id and account_id != self.account_id:
            return False
        return True


class RuleEngine:
    def __init__(self, rules: list[Rule] | None = None) -> None:
        self.rules = list(rules or [])

    @classmethod
    def from_dicts(cls, items: list[dict]) -> "RuleEngine":
        return cls([Rule(**item) for item in items])

    @classmethod
    def from_json(cls, path: str | Path) -> "RuleEngine":
        return cls.from_dicts(json.loads(Path(path).read_text(encoding="utf-8")))

    def match(self, description: str, amount: float, account_id: str | None = None) -> Rule | None:
        for rule in self.rules:
            if rule.matches(description, amount, account_id):
                return rule
        return None
