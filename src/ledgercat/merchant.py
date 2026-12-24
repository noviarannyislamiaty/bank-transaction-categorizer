"""Merchant-string cleanup.

Bank descriptors are full of channel prefixes, store numbers, reference
numbers, dates and city names. ``clean_merchant`` strips that noise and
``merchant_key`` reduces the result to a short, stable key used by the
merchant memory and by recurring/duplicate detection.
"""
from __future__ import annotations

import re

CHANNEL_PREFIXES = (
    "POS PENDING", "POS PURCHASE", "CARD PURCHASE", "DEBIT CARD PURCHASE", "DEBIT CARD",
    "ACH DEBIT", "ACH CREDIT", "RECURRING PMT", "RECURRING PAYMENT", "AUTOPAY",
    "MOBILE DEPOSIT", "DEPOSIT", "ONLINE TRANSFER", "PENDING", "CHECKCARD", "PURCHASE",
)

# Location tokens commonly appended by card networks (fictional towns used in
# the demo data; extend per client).
LOCATION_TOKENS = {"MAPLEWOOD", "RIVERTON", "EASTBROOK", "PINEHAVEN", "LAKEMONT", "STONEBRIDGE"}

NOISE_PATTERNS = [
    re.compile(r"\b(?:REF|ID|INV|PPD|TRN|CONF)\s*#?\s*\d+\b"),
    re.compile(r"\*\s*\d+"),                 # TRUNCATED NAME*123456
    re.compile(r"#\s*\d+"),                  # store numbers
    re.compile(r"\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b"),  # dates
    re.compile(r"\bXX\d+\b"),                # masked account fragments
    re.compile(r"\b\d{3,}\b"),               # long digit runs
    re.compile(r"\bPPD\b"),
]


def clean_merchant(description: str) -> str:
    """Return an upper-case merchant string without channel/ref/location noise."""
    s = re.sub(r"\s+", " ", str(description or "")).upper().strip()
    changed = True
    while changed:
        changed = False
        for p in CHANNEL_PREFIXES:
            if s.startswith(p + " ") or s == p:
                s = s[len(p):].strip(" -:")
                changed = True
    for pat in NOISE_PATTERNS:
        s = pat.sub(" ", s)
    s = re.sub(r"[^A-Z0-9&' ]", " ", s)
    tokens = [t for t in s.split() if t not in LOCATION_TOKENS]
    return " ".join(tokens)


def merchant_key(description: str, n_tokens: int = 2) -> str:
    """Short key: the first ``n_tokens`` alphanumeric words of the clean merchant."""
    cleaned = clean_merchant(description)
    words = [w for w in re.split(r"[^A-Z0-9]+", cleaned) if w]
    return " ".join(words[:n_tokens])
