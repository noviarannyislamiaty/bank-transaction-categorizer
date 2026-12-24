"""Command-line interface.

    python -m ledgercat generate --data data --seed 42
    python -m ledgercat demo --data data --out outputs --threshold 0.6
    python -m ledgercat categorize new1.csv new2.csv --history history.csv --rules rules.json --out out.xlsx
"""
from __future__ import annotations

import argparse
import json
import sys

from .pipeline import categorize_files, run_demo
from .synth import generate


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ledgercat", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="generate seeded synthetic bank exports + labels")
    g.add_argument("--data", default="data")
    g.add_argument("--seed", type=int, default=42)
    d = sub.add_parser("demo", help="train on Jan-Sep history, categorise + evaluate Oct-Dec")
    d.add_argument("--data", default="data")
    d.add_argument("--out", default="outputs")
    d.add_argument("--threshold", type=float, default=0.6)
    d.add_argument("--no-charts", action="store_true")
    c = sub.add_parser("categorize", help="categorise new bank exports with a labelled history")
    c.add_argument("files", nargs="+")
    c.add_argument("--history", required=True)
    c.add_argument("--rules", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--threshold", type=float, default=0.6)
    args = ap.parse_args(argv)

    if args.cmd == "generate":
        print(json.dumps(generate(args.data, seed=args.seed), indent=2))
    elif args.cmd == "demo":
        m = run_demo(args.data, args.out, threshold=args.threshold, make_charts=not args.no_charts)
        print(json.dumps(m, indent=2, default=str))
    else:
        res = categorize_files(args.files, args.history, args.rules, args.out, threshold=args.threshold)
        print(f"{len(res)} lines categorised, {int(res['needs_review'].sum())} in review queue -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
