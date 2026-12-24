"""Optional LLM fallback for lines the local model is unsure about.

Only active when ``ANTHROPIC_API_KEY`` is set *and* the ``anthropic`` SDK is
installed; otherwise :func:`from_env` returns ``None`` and the pipeline runs
fully offline. In this repository it is exercised only with a mock client
(see ``tests/test_llm_fallback.py``) - no network calls are made in tests.

Only the bank description, the direction and the amount are sent; no
account IDs. The answer must be one of the chart-of-accounts names,
otherwise it is ignored and the line stays in the review queue.
"""
from __future__ import annotations

import json
import os
import re

from .accounts import CATEGORY_NAMES

DEFAULT_MODEL = "claude-opus-5-5"

SYSTEM_PROMPT = (
    "You categorize small-business bank statement lines into a fixed chart of accounts. "
    "Reply with a single JSON object: {\"category\": <one of the allowed names, exactly>, "
    "\"confidence\": <number 0-1>}. If unsure, give a low confidence. No other text."
)


class ClaudeFallback:
    def __init__(self, client, model: str = DEFAULT_MODEL, categories=CATEGORY_NAMES,
                 use_server_fallbacks: bool = True, max_tokens: int = 1024) -> None:
        self.client = client
        self.model = model
        self.categories = tuple(categories)
        self.use_server_fallbacks = use_server_fallbacks
        self.max_tokens = max_tokens
        self.calls = 0

    def _prompt(self, description: str, amount: float) -> str:
        direction = "money in (credit)" if amount > 0 else "money out (debit)"
        return (f"Allowed categories: {json.dumps(list(self.categories))}\n"
                f"Bank description: {description!r}\nDirection: {direction}\nAmount: {abs(amount):.2f}")

    def categorize(self, description: str, amount: float) -> tuple[str, float] | None:
        self.calls += 1
        kwargs = dict(model=self.model, max_tokens=self.max_tokens, system=SYSTEM_PROMPT,
                      output_config={"effort": "low"},
                      messages=[{"role": "user", "content": self._prompt(description, amount)}])
        try:
            if self.use_server_fallbacks:
                resp = self.client.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
            else:
                resp = self.client.messages.create(**kwargs)
        except Exception:  # network / API errors must never break bookkeeping
            return None
        if getattr(resp, "stop_reason", None) == "refusal":
            return None
        text = "".join(getattr(b, "text", "") for b in getattr(resp, "content", [])
                       if getattr(b, "type", "") == "text")
        return self.parse_response(text)

    def parse_response(self, text: str) -> tuple[str, float] | None:
        m = re.search(r"\{.*\}", text or "", re.DOTALL)
        if not m:
            return None
        try:
            data = json.loads(m.group(0))
            cat = str(data["category"]).strip()
            conf = float(data.get("confidence", 0.0))
        except (ValueError, KeyError, TypeError):
            return None
        if cat not in self.categories:
            return None
        return cat, max(0.0, min(conf, 1.0))


def from_env(env: dict | None = None) -> ClaudeFallback | None:
    env = os.environ if env is None else env
    if not env.get("ANTHROPIC_API_KEY"):
        return None
    try:
        import anthropic  # type: ignore
    except ImportError:
        return None
    return ClaudeFallback(anthropic.Anthropic(), model=env.get("LEDGERCAT_CLAUDE_MODEL", DEFAULT_MODEL))
