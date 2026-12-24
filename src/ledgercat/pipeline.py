"""End-to-end demo pipeline (offline).

1. Parse every raw export, drop overlap duplicates.
2. Join the bookkeeper's historical labels (Jan-Sep = training history).
3. Train merchant memory + classifier on history, categorise Oct-Dec.
4. Evaluate against held-out labels, flag possible duplicates, detect
   recurring payments, build the P&L and export Excel + charts + JSON.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import llm_fallback
from .categorizer import SOURCE_MEMORY, SOURCE_REVIEW, SOURCE_RULE, HybridCategorizer
from .classifier import TransactionClassifier
from .duplicates import flag_possible_duplicates, remove_overlap_duplicates
from .evaluate import (TimeAssumptions, classification_metrics, duplicate_metrics, hours_saved,
                       hybrid_metrics, threshold_sweep)
from .excel_export import export_workbook
from .merchant import clean_merchant, merchant_key
from .parser import load_statements
from .recurring import detect_recurring
from .rules import RuleEngine
from .summary import monthly_pnl
from .synth import CATEGORY_SPECS

RECURRING_KINDS = {"monthly", "monthly_var", "biweekly"}


def load_dataset(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    data_dir = Path(data_dir)
    raw = load_statements(sorted((data_dir / "raw").glob("*.csv")))
    deduped, removed = remove_overlap_duplicates(raw)
    labels = pd.read_csv(data_dir / "labels.csv")
    merged = deduped.merge(labels[["fingerprint", "category", "true_merchant", "injected_duplicate"]],
                           on="fingerprint", how="left")
    info = {"raw_rows": int(len(raw)), "overlap_duplicates_removed": int(len(removed)),
            "unique_rows": int(len(deduped)), "label_match_rate": round(float(merged["category"].notna().mean()), 4)}
    merged = merged.rename(columns={"category": "true_category"})
    return merged, removed, info


def _true_recurring_series(history: pd.DataFrame) -> set[tuple[str, str]]:
    kinds = {}
    for cat, spec in CATEGORY_SPECS.items():
        kinds[cat] = spec["kind"]
    series = set()
    for (acct, merch), g in history.groupby(["account_id", "true_merchant"]):
        cat = g["true_category"].mode().iloc[0]
        base = g[g["injected_duplicate"] == 0]
        if kinds.get(cat) in RECURRING_KINDS and len(base) >= 3:
            # check the merchant's dominant spec category, not noisy labels
            series.add((acct, merch))
    return series


def run_demo(data_dir: str | Path, out_dir: str | Path, threshold: float = 0.6,
             train_until_month: int = 9, make_charts: bool = True) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df, removed, info = load_dataset(data_dir)
    df["month"] = df["date"].dt.month
    train = df[df["month"] <= train_until_month].copy()
    test = df[df["month"] > train_until_month].copy()

    rules = RuleEngine.from_json(Path(data_dir) / "rules.json")
    hist = train.rename(columns={"true_category": "category"})
    llm = llm_fallback.from_env()
    model = HybridCategorizer.train(hist, rules, threshold=threshold, llm=llm)

    # ML-only baseline on the held-out months
    ml_pred, ml_conf = model.classifier.predict(test["description"], test["amount"])
    ml_only = classification_metrics(test["true_category"], ml_pred)

    result = model.categorize(test)
    result = flag_possible_duplicates(result)
    hyb = hybrid_metrics(result)

    train_keys = set(merchant_key(d) for d in train["description"])
    unseen = result[~result["merchant_key"].isin(train_keys)]
    unseen_metrics = {
        "n": int(len(unseen)),
        "ml_accuracy": classification_metrics(unseen["true_category"], unseen["category"])["accuracy"],
        "auto_share": round(float((unseen["source"] != SOURCE_REVIEW).mean()), 4) if len(unseen) else 0.0,
    }

    # Threshold sweep (rules/memory lines are fixed; ML confidence varies)
    fixed = result["source"].isin([SOURCE_RULE, SOURCE_MEMORY]).to_numpy()
    sweep = threshold_sweep(result["category"].tolist(), result["confidence"].to_numpy(), fixed,
                            result["true_category"].tolist())
    sweep.to_csv(out_dir / "threshold_sweep.csv", index=False)

    dup = duplicate_metrics(result["possible_duplicate_of"] != "", result["injected_duplicate"] == 1)

    # recurring detection on full year (history labels + new categorisations)
    hist_view = train.assign(category=train["true_category"],
                             merchant=[clean_merchant(d).title() for d in train["description"]],
                             merchant_key=[merchant_key(d) for d in train["description"]])
    hist_view = flag_possible_duplicates(hist_view)
    full = pd.concat([hist_view, result], ignore_index=True)
    full_nodup = full[full["possible_duplicate_of"].fillna("") == ""]
    recurring = detect_recurring(full_nodup)
    true_series = _true_recurring_series(df)
    detected_series = set()
    for _, r in recurring.iterrows():
        rows = full_nodup[(full_nodup["account_id"] == r["account_id"]) & (full_nodup["merchant_key"] == r["merchant_key"])]
        detected_series.add((r["account_id"], rows["true_merchant"].mode().iloc[0]))
    rec_tp = len(detected_series & true_series)
    recurring_metrics = {
        "detected_series": int(len(recurring)),
        "true_recurring_series": len(true_series),
        "precision": round(rec_tp / len(detected_series), 4) if detected_series else float("nan"),
        "recall": round(rec_tp / len(true_series), 4) if true_series else float("nan"),
        "annualized_recurring_outflow": round(float(recurring.loc[recurring["direction"] == "debit",
                                                                  "annualized_cost"].sum()), 2),
    }

    auto_errors = int(((result["source"] != SOURCE_REVIEW) & (result["category"] != result["true_category"])).sum())
    n_months = test["month"].nunique()
    time = hours_saved(len(result), hyb["review_queue"], auto_errors, dup["flagged"], TimeAssumptions())
    time["per_month_hours_saved"] = round(time["hours_saved"] / n_months, 2)
    time["lines_per_month"] = round(len(result) / n_months, 1)
    time["auto_errors_in_test"] = auto_errors

    pnl = monthly_pnl(result)
    pnl.to_csv(out_dir / "pnl_q4.csv", index=False)
    recurring.to_csv(out_dir / "recurring.csv", index=False)
    result.drop(columns=["true_merchant"]).to_csv(out_dir / "categorized_q4.csv", index=False)
    result[result["needs_review"]].drop(columns=["true_merchant", "true_category", "injected_duplicate", "month"]).to_csv(out_dir / "review_queue.csv", index=False)

    metrics = {
        "data": {**info, "train_rows_jan_sep": int(len(train)), "test_rows_oct_dec": int(len(test)),
                 "categories": int(df["true_category"].nunique()), "accounts": int(df["account_id"].nunique()),
                 "memory_merchants": len(model.memory)},
        "threshold": threshold,
        "llm_fallback_enabled": llm is not None,
        "ml_only_heldout": ml_only,
        "hybrid_heldout": hyb,
        "unseen_merchants": unseen_metrics,
        "duplicates": dup,
        "recurring": recurring_metrics,
        "time_saved_estimate": time,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    export_workbook(out_dir / "ledgerleaf_q4_2026_bookkeeping.xlsx", result.drop(columns=["true_merchant", "true_category",
                                                                                        "injected_duplicate", "month"]),
                    pnl, recurring, removed, metrics=metrics)
    if make_charts:
        from .charts import expense_chart, threshold_chart
        expense_chart(pnl, out_dir / "q4_expenses_by_category.png", n_clients=int(df["account_id"].nunique()))
        threshold_chart(sweep, threshold, out_dir / "threshold_tradeoff.png")
    return metrics


def categorize_files(paths, history_csv: str | Path, rules_json: str | Path, out_xlsx: str | Path,
                     threshold: float = 0.6) -> pd.DataFrame:
    """Production-style entry point: categorise new exports using a labelled history CSV.

    ``history_csv`` needs columns description, amount, category.
    """
    raw = load_statements(paths)
    deduped, removed = remove_overlap_duplicates(raw)
    hist = pd.read_csv(history_csv)
    model = HybridCategorizer.train(hist, RuleEngine.from_json(rules_json), threshold=threshold,
                                    llm=llm_fallback.from_env())
    result = flag_possible_duplicates(model.categorize(deduped))
    export_workbook(out_xlsx, result, monthly_pnl(result), detect_recurring(result), removed)
    return result


__all__ = ["run_demo", "categorize_files", "load_dataset", "TransactionClassifier", "np"]
