"""Seeded synthetic data generator.

Produces messy bank-statement CSV exports in three different (fictional)
bank layouts, plus a ground-truth label file the bookkeeper "already
categorized". Everything here is invented: merchant names are built from
made-up root words, account IDs are obviously fake masked IDs
(``ACCT-XX1001-DEMO``) and no real bank, brand or person is referenced.

Ground truth is keyed by the same fingerprint the parser computes, so the
evaluation can join parser output to labels without any hidden ID column.
"""
from __future__ import annotations

import calendar
import csv
import json
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from .parser import fingerprint

YEAR = 2026

ROOTS = [
    "Amberly", "Bramblecot", "Cindervale", "Dovetail", "Elmsworth", "Fernhollow",
    "Glimmerton", "Harrowgate", "Ivybridge", "Juniper", "Kestrelby", "Larkspur",
    "Mossbank", "Nettlecombe", "Oakhurst", "Pebbleford", "Quayside", "Rookwood",
    "Saffronby", "Thistledown", "Umberfield", "Vellacourt", "Willowmere", "Yarrowby",
    "Zephyrine", "Ashgrove", "Bellhaven", "Copperleaf", "Driftmoor", "Emberlyn",
    "Foxglove", "Greystone", "Hollowell", "Inkwell", "Jasperton", "Kindlewood",
]

CITIES = ["MAPLEWOOD", "RIVERTON", "EASTBROOK", "PINEHAVEN", "LAKEMONT", "STONEBRIDGE"]

# category -> (suffixes, kind, mean, sd, monthly_rate, sign, n_merchants)
# kind: monthly (fixed day, ~fixed amount), monthly_var (fixed day, variable amount),
#       biweekly, random (Poisson count per month)
CATEGORY_SPECS: dict[str, dict] = {
    "Sales Income": dict(suffixes=["Design Studio", "Dental Group", "Bakery Ltd", "Architects",
                                   "Consulting", "Yoga Center", "Florist", "Veterinary"],
                         kind="random", mean=2400, sd=1000, rate=1.0, sign=+1, n=8),
    "Refunds & Other Income": dict(suffixes=["Office Mart Refund", "Airways Refund",
                                             "Supply Depot Credit", "Rebate Program"],
                                   kind="random", mean=60, sd=40, rate=0.35, sign=+1, n=4),
    "Rent & Lease": dict(suffixes=["Property Mgmt", "Realty Trust"],
                         kind="monthly", mean=1800, sd=0, rate=1, sign=-1, n=2),
    "Utilities": dict(suffixes=["Power & Light", "Water District", "Energy Co", "Gas Service"],
                      kind="monthly_var", mean=180, sd=45, rate=1, sign=-1, n=4),
    "Software Subscriptions": dict(suffixes=["Cloudworks", "Analytics", "Software", "Labs",
                                             "App Suite", "Invoicing App", "Design Cloud",
                                             "Backup Cloud", "Chat Software", "Forms App"],
                                   kind="monthly", mean=45, sd=35, rate=1, sign=-1, n=10),
    "Telecom & Internet": dict(suffixes=["Telecom", "Wireless", "Fiber Net", "Mobile"],
                               kind="monthly", mean=95, sd=30, rate=1, sign=-1, n=3),
    "Office Supplies": dict(suffixes=["Office Mart", "Paper Co", "Stationers", "Supply Depot",
                                      "Ink & Toner", "Office Outlet"],
                            kind="random", mean=70, sd=55, rate=1.3, sign=-1, n=6),
    "Meals & Entertainment": dict(suffixes=["Cafe", "Bistro", "Diner", "Kitchen", "Grill",
                                            "Coffee House", "Taqueria", "Noodle Bar", "Bakehouse"],
                                  kind="random", mean=38, sd=25, rate=2.2, sign=-1, n=12),
    "Travel": dict(suffixes=["Airways", "Air Shuttle", "Inn", "Hotel", "Rail", "Car Rental",
                             "Ride Share", "Lodge"],
                   kind="random", mean=260, sd=180, rate=0.6, sign=-1, n=8),
    "Fuel & Vehicle": dict(suffixes=["Fuel Stop", "Gas & Go", "Auto Service", "Tire & Lube",
                                     "Petro Station", "Car Wash"],
                           kind="random", mean=58, sd=25, rate=1.5, sign=-1, n=6),
    "Advertising & Marketing": dict(suffixes=["Media", "Ads Network", "Print Shop",
                                              "Marketing Group", "Signs", "Promo Studio"],
                                    kind="random", mean=220, sd=150, rate=0.6, sign=-1, n=6),
    "Professional Fees": dict(suffixes=["Law Group", "CPA LLP", "Advisors", "Legal Services",
                                        "Payroll Consultants"],
                              kind="random", mean=450, sd=250, rate=0.35, sign=-1, n=4),
    "Insurance": dict(suffixes=["Mutual Insurance", "Assurance", "Underwriters"],
                      kind="monthly", mean=310, sd=120, rate=1, sign=-1, n=2),
    "Shipping & Postage": dict(suffixes=["Parcel", "Courier", "Freight", "Post & Ship"],
                               kind="random", mean=32, sd=20, rate=0.9, sign=-1, n=4),
    "Payroll": dict(suffixes=["PAYROLL RUN"], kind="biweekly", mean=2300, sd=120, rate=1,
                    sign=-1, n=1),
    "Bank Fees": dict(suffixes=["MONTHLY SERVICE FEE", "WIRE TRANSFER FEE", "ATM FEE"],
                      kind="random", mean=12, sd=8, rate=0.5, sign=-1, n=3),
    "Owner Transfers": dict(suffixes=["TRANSFER TO SAVINGS", "OWNER DRAW"],
                            kind="random", mean=900, sd=400, rate=0.4, sign=-1, n=2),
}

# Ambiguous "general" merchants that bookkeepers split between two accounts.
AMBIGUOUS = [
    ("General Store", {"Office Supplies": 0.55, "Meals & Entertainment": 0.45}),
    ("Warehouse Club", {"Office Supplies": 0.6, "Meals & Entertainment": 0.4}),
    ("Market Hall", {"Meals & Entertainment": 0.7, "Office Supplies": 0.3}),
]

BANKS = {
    "harborline": "Harborline Credit Union (fictional)",
    "northgate": "Northgate Trust (fictional)",
    "quillmark": "Quillmark Bank (fictional)",
}

ACCOUNTS = [
    ("ACCT-XX1001-DEMO", "harborline", "Bramble & Finch Design (fictional client)"),
    ("ACCT-XX2002-DEMO", "northgate", "Oakhurst Pet Clinic (fictional client)"),
    ("ACCT-XX3003-DEMO", "quillmark", "Larkspur Bakery (fictional client)"),
    ("ACCT-XX4004-DEMO", "harborline", "Pebbleford Joinery (fictional client)"),
    ("ACCT-XX5005-DEMO", "northgate", "Mossbank Tutoring Co (fictional client)"),
    ("ACCT-XX6006-DEMO", "quillmark", "Rookwood Print Studio (fictional client)"),
]

NO_ROOT_CATEGORIES = {"Payroll", "Bank Fees", "Owner Transfers"}


@dataclass
class Merchant:
    name: str
    categories: dict[str, float]
    kind: str
    mean: float
    sd: float
    rate: float
    sign: int
    start_month: int
    day: int
    fixed_amount: float
    channel: str  # card | ach


@dataclass
class Txn:
    account_id: str
    date: date
    amount: float
    description: str  # canonical description as the parser will produce it
    category: str
    merchant: str
    payee: str = ""
    memo: str = ""
    injected_duplicate: bool = False
    extra: dict = field(default_factory=dict)


def _build_merchants(rng: np.random.Generator, late_fraction: float) -> list[Merchant]:
    merchants: list[Merchant] = []
    used: set[str] = set()
    roots = list(ROOTS)
    for cat, spec in CATEGORY_SPECS.items():
        suffixes = list(spec["suffixes"])
        for i in range(spec["n"]):
            suffix = suffixes[i % len(suffixes)]
            if cat in NO_ROOT_CATEGORIES:
                name = suffix
            else:
                while True:
                    name = f"{rng.choice(roots)} {suffix}"
                    if name not in used:
                        break
            used.add(name)
            # Some non-recurring merchants only show up late in the year, i.e.
            # they are never seen in the training months (tests generalisation).
            start = 1
            if spec["kind"] == "random" and cat not in NO_ROOT_CATEGORIES and rng.random() < late_fraction:
                start = int(rng.integers(10, 13))
            elif spec["kind"] in ("monthly", "monthly_var") and rng.random() < 0.15:
                start = int(rng.integers(2, 8))
            fixed = abs(rng.normal(spec["mean"], spec["sd"])) if spec["sd"] else spec["mean"]
            fixed = round(max(fixed, 5.0), 2)
            if cat == "Software Subscriptions":
                fixed = float(rng.choice([9.0, 12.0, 15.0, 19.0, 29.0, 49.0, 79.0, 99.0])) - 0.01
            channel = "ach" if spec["kind"] != "random" or cat in ("Sales Income", "Owner Transfers") else "card"
            merchants.append(Merchant(name, {cat: 1.0}, spec["kind"], spec["mean"], spec["sd"],
                                      spec["rate"], spec["sign"], start,
                                      int(rng.integers(1, 28)), fixed, channel))
    for suffix, mix in AMBIGUOUS:
        name = f"{rng.choice(roots)} {suffix}"
        merchants.append(Merchant(name, mix, "random", 55, 35, 1.0, -1, 1, 1, 0.0, "card"))
    return merchants


def _raw_description(rng: np.random.Generator, m: Merchant, d: date, sign: int) -> str:
    up = m.name.upper()
    truncated = up[:22].rstrip()
    ref = int(rng.integers(10000, 999999))
    city = rng.choice(CITIES)
    if m.name in ("MONTHLY SERVICE FEE", "WIRE TRANSFER FEE", "ATM FEE"):
        return f"{up} {d:%m/%d}" if rng.random() < 0.5 else f"{up} REF{ref}"
    if m.name == "TRANSFER TO SAVINGS":
        return f"ONLINE TRANSFER TO SAVINGS XX9{ref % 1000:03d} REF{ref}"
    if m.name == "OWNER DRAW":
        return f"OWNER DRAW TRANSFER REF{ref}"
    if m.name == "PAYROLL RUN":
        return f"ACH DEBIT PAYROLL RUN PPD ID{ref}"
    if sign > 0:
        templates = [f"ACH CREDIT {up} INV{ref}", f"DEPOSIT {truncated} REF{ref}",
                     f"MOBILE DEPOSIT {up} {ref}"]
    elif m.channel == "ach":
        templates = [f"ACH DEBIT {up} ID{ref}", f"RECURRING PMT {truncated} REF{ref}",
                     f"AUTOPAY {up} {ref}"]
    else:
        templates = [f"POS PURCHASE {truncated} #{ref % 10000:04d} {city}",
                     f"CARD PURCHASE {up} {city} {d:%m/%d}",
                     f"DEBIT CARD {truncated} REF{ref}",
                     f"{truncated}*{ref} {city}",
                     f"{up.title()} {city.title()} {ref}"]
    return str(rng.choice(templates))


def _month_dates(year: int, month: int) -> int:
    return calendar.monthrange(year, month)[1]


def _gen_transactions(rng: np.random.Generator, account_id: str, merchants: list[Merchant],
                      label_noise: float) -> list[Txn]:
    txns: list[Txn] = []
    cats = list(CATEGORY_SPECS)
    for m in merchants:
        for month in range(m.start_month, 13):
            ndays = _month_dates(YEAR, month)
            if m.kind in ("monthly", "monthly_var"):
                days = [min(m.day, ndays)]
            elif m.kind == "biweekly":
                days = []
            else:
                k = int(rng.poisson(m.rate))
                days = sorted(int(x) for x in rng.integers(1, ndays + 1, size=k))
            for day in days:
                d = date(YEAR, month, day)
                if m.kind == "monthly":
                    amt = m.fixed_amount
                elif m.kind == "monthly_var":
                    amt = round(max(20.0, rng.normal(m.mean, m.sd)), 2)
                else:
                    amt = round(max(1.5, abs(rng.normal(m.mean, m.sd))), 2)
                cat = rng.choice(list(m.categories), p=list(m.categories.values()))
                txns.append(Txn(account_id, d, m.sign * amt, "", str(cat), m.name))
    # biweekly payroll
    for m in merchants:
        if m.kind == "biweekly":
            d = date(YEAR, 1, 9)
            while d.year == YEAR:
                amt = round(rng.normal(m.mean, m.sd), 2)
                txns.append(Txn(account_id, d, -amt, "", "Payroll", m.name))
                d += timedelta(days=14)
    # Label noise: a small share of historical labels are simply inconsistent.
    for t in txns:
        if rng.random() < label_noise and t.category not in ("Payroll", "Bank Fees", "Owner Transfers"):
            t.category = str(rng.choice([c for c in cats if c != t.category]))
    return txns


def _assign_descriptions(rng: np.random.Generator, txns: list[Txn], merchants: dict[str, Merchant],
                         layout: str) -> None:
    seen: set[str] = set()
    for t in txns:
        m = merchants[t.merchant]
        while True:
            raw = _raw_description(rng, m, t.date, 1 if t.amount > 0 else -1)
            if layout == "quillmark":
                # payee column holds the merchant-ish part, memo the channel/ref part
                payee = m.name.upper()[:22].rstrip()
                memo = raw.replace(m.name.upper(), "").replace(payee, "").strip() or "CARD"
                desc = f"{payee} {memo}"
                t.payee, t.memo = payee, memo
            else:
                desc = raw
            fp = fingerprint(t.account_id, t.date, t.amount, desc)
            if fp not in seen:
                seen.add(fp)
                t.description = desc
                break


def _inject_near_duplicates(rng: np.random.Generator, txns: list[Txn], rate: float) -> list[Txn]:
    """Pending-vs-posted style duplicates: same amount and merchant, date +1/+2 days."""
    out: list[Txn] = []
    for t in txns:
        if t.merchant in ("PAYROLL RUN",) or rng.random() >= rate:
            continue
        shift = int(rng.integers(1, 3))
        nd = t.date + timedelta(days=shift)
        if nd.year != YEAR:
            continue
        desc = t.description.replace("POS PURCHASE", "POS PENDING", 1)
        if desc == t.description:
            desc = f"PENDING {t.description}"
        dup = Txn(t.account_id, nd, t.amount, desc, t.category, t.merchant,
                  payee=t.payee, memo=(f"PENDING {t.memo}" if t.payee else ""), injected_duplicate=True,
                  extra={"duplicate_of": fingerprint(t.account_id, t.date, t.amount, t.description)})
        if t.payee:
            dup.description = f"{dup.payee} {dup.memo}"
        out.append(dup)
    return out


def _fmt_money_us(x: float) -> str:
    return f"${x:,.2f}"


def _fmt_money_eu(x: float) -> str:
    s = f"{x:,.2f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


QUARTERS = [(date(YEAR, 1, 1), date(YEAR, 4, 3)), (date(YEAR, 4, 1), date(YEAR, 7, 3)),
            (date(YEAR, 7, 1), date(YEAR, 10, 3)), (date(YEAR, 10, 1), date(YEAR, 12, 31))]


def _write_export(path: Path, layout: str, account_id: str, rows: list[Txn]) -> None:
    rows = sorted(rows, key=lambda t: (t.date, t.description))
    path.parent.mkdir(parents=True, exist_ok=True)
    if layout == "harborline":
        with path.open("w", newline="", encoding="utf-8") as fh:
            fh.write(f"{BANKS['harborline']} - Statement Export\n")
            fh.write(f"Account: {account_id}\n\n")
            w = csv.writer(fh)
            w.writerow(["Date", "Description", "Debit", "Credit", "Balance"])
            bal = 15000.0
            for t in rows:
                bal += t.amount
                debit = _fmt_money_us(-t.amount) if t.amount < 0 else ""
                credit = _fmt_money_us(t.amount) if t.amount > 0 else ""
                w.writerow([f"{t.date:%m/%d/%Y}", t.description, debit, credit, _fmt_money_us(bal)])
    elif layout == "northgate":
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, delimiter=";")
            w.writerow(["Transaction Date", "Details", "Amount", "Currency", "Account"])
            for t in rows:
                w.writerow([f"{t.date:%Y-%m-%d}", t.description, f"{t.amount:.2f}", "USD", account_id])
    elif layout == "quillmark":
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["Posted", "Payee", "Memo", "Amount", "Type"])
            for t in rows:
                w.writerow([f"{t.date:%d.%m.%Y}", t.payee, t.memo, _fmt_money_eu(abs(t.amount)),
                            "CR" if t.amount > 0 else "DR"])
    else:  # pragma: no cover
        raise ValueError(layout)


def generate(out_dir: str | Path, seed: int = 42, late_fraction: float = 0.25,
             label_noise: float = 0.015, near_dup_rate: float = 0.006) -> dict:
    """Generate the full synthetic dataset. Returns a small summary dict."""
    out = Path(out_dir)
    raw_dir = out / "raw"
    if raw_dir.exists():
        for p in raw_dir.glob("*.csv"):
            p.unlink()
    rng = np.random.default_rng(seed)
    label_rows: list[dict] = []
    n_files = 0
    n_overlap = 0
    for account_id, layout, _client in ACCOUNTS:
        merchants = _build_merchants(rng, late_fraction)
        # each client uses a random subset of the merchant pool (rent/payroll always)
        keep = [m for m in merchants
                if m.kind in ("monthly", "biweekly") and list(m.categories)[0] in ("Rent & Lease", "Payroll")
                or rng.random() < 0.8]
        by_name = {m.name: m for m in keep}
        txns = _gen_transactions(rng, account_id, keep, label_noise)
        _assign_descriptions(rng, txns, by_name, layout)
        dups = _inject_near_duplicates(rng, txns, near_dup_rate)
        all_txns = txns + dups
        for t in all_txns:
            label_rows.append({
                "fingerprint": fingerprint(t.account_id, t.date, t.amount, t.description),
                "account_id": t.account_id, "date": t.date.isoformat(), "amount": round(t.amount, 2),
                "category": t.category, "true_merchant": t.merchant,
                "injected_duplicate": int(t.injected_duplicate),
                "duplicate_of": t.extra.get("duplicate_of", ""),
            })
        for qi, (start, end) in enumerate(QUARTERS, start=1):
            rows = [t for t in all_txns if start <= t.date <= end]
            if qi > 1:
                n_overlap += sum(1 for t in rows if t.date <= QUARTERS[qi - 2][1])
            fname = f"{layout}__{account_id}__{YEAR}Q{qi}.csv"
            _write_export(raw_dir / fname, layout, account_id, rows)
            n_files += 1
    with (out / "labels.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(label_rows[0]))
        w.writeheader()
        w.writerows(label_rows)
    (out / "rules.json").write_text(json.dumps(DEFAULT_RULES, indent=2), encoding="utf-8")
    meta = {"seed": seed, "files": n_files, "labelled_transactions": len(label_rows),
            "injected_near_duplicates": sum(r["injected_duplicate"] for r in label_rows),
            "overlap_rows_between_exports": n_overlap,
            "banks": BANKS, "accounts": [{"account_id": a, "bank": BANKS[b], "client": c}
                                         for a, b, c in ACCOUNTS]}
    (out / "dataset_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


# Rules a bookkeeper would write by hand: they are deterministic and win
# over every learned component.
DEFAULT_RULES = [
    {"name": "payroll", "contains": "PAYROLL RUN", "category": "Payroll"},
    {"name": "bank-service-fee", "regex": r"\b(SERVICE FEE|WIRE TRANSFER FEE|ATM FEE)\b", "category": "Bank Fees"},
    {"name": "savings-transfer", "contains": "TRANSFER TO SAVINGS", "category": "Owner Transfers"},
    {"name": "owner-draw", "contains": "OWNER DRAW", "category": "Owner Transfers"},
    {"name": "refund-credit", "regex": r"\b(REFUND|REBATE)\b", "direction": "credit",
     "category": "Refunds & Other Income"},
]
