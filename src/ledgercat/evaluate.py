"""Evaluation helpers: classification metrics, coverage, time saved."""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from .categorizer import SOURCE_REVIEW


@dataclass(frozen=True)
class TimeAssumptions:
    """Seconds per line. These are assumptions, not measurements."""
    manual_seconds_per_line: float = 30.0   # find, read, pick an account, type it
    review_seconds_per_line: float = 10.0   # confirm or correct a pre-filled suggestion
    fix_seconds_per_error: float = 60.0     # later correction of an auto-categorised mistake


def classification_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = list(y_true), list(y_pred)
    if not y_true:
        return {"n": 0, "accuracy": float("nan"), "macro_f1": float("nan")}
    return {
        "n": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
    }


def hybrid_metrics(result: pd.DataFrame, truth_col: str = "true_category") -> dict:
    auto = result[result["source"] != SOURCE_REVIEW]
    review = result[result["source"] == SOURCE_REVIEW]
    out = {
        "n": int(len(result)),
        "coverage_auto": round(len(auto) / len(result), 4) if len(result) else 0.0,
        "review_queue": int(len(review)),
        "auto_accuracy": classification_metrics(auto[truth_col], auto["category"])["accuracy"],
        "overall_accuracy_with_suggestions": classification_metrics(result[truth_col], result["category"])["accuracy"],
        "overall_macro_f1_with_suggestions": classification_metrics(result[truth_col], result["category"])["macro_f1"],
        "review_suggestion_accuracy": classification_metrics(review[truth_col], review["category"])["accuracy"],
        "by_source": {},
    }
    for src, g in result.groupby("source"):
        out["by_source"][src] = {"n": int(len(g)),
                                 "accuracy": classification_metrics(g[truth_col], g["category"])["accuracy"]}
    return out


def threshold_sweep(categories: list[str], confidences: np.ndarray, fixed_mask: np.ndarray,
                    truth: list[str], thresholds=None) -> pd.DataFrame:
    """Coverage / accuracy of auto-categorised lines for several ML thresholds.

    ``fixed_mask`` marks lines decided by rules or memory (always auto).
    """
    thresholds = thresholds if thresholds is not None else np.round(np.arange(0.30, 0.96, 0.05), 2)
    cats = np.asarray(categories)
    truth = np.asarray(truth)
    conf = np.asarray(confidences, dtype=float)
    fixed = np.asarray(fixed_mask, dtype=bool)
    rows = []
    for t in thresholds:
        auto = fixed | (conf >= t)
        acc = float((cats[auto] == truth[auto]).mean()) if auto.any() else float("nan")
        rows.append({"threshold": float(t), "coverage": round(float(auto.mean()), 4),
                     "auto_accuracy": round(acc, 4), "review_lines": int((~auto).sum())})
    return pd.DataFrame(rows)


def hours_saved(n_lines: int, n_review: int, n_auto_errors: int, n_dup_flags: int = 0,
                assumptions: TimeAssumptions = TimeAssumptions()) -> dict:
    manual = n_lines * assumptions.manual_seconds_per_line
    assisted = ((n_review + n_dup_flags) * assumptions.review_seconds_per_line
                + n_auto_errors * assumptions.fix_seconds_per_error)
    return {
        "assumptions": asdict(assumptions),
        "manual_hours": round(manual / 3600, 2),
        "assisted_hours": round(assisted / 3600, 2),
        "hours_saved": round((manual - assisted) / 3600, 2),
        "percent_time_saved": round(100 * (manual - assisted) / manual, 1) if manual else 0.0,
    }


def duplicate_metrics(flagged: pd.Series, truth: pd.Series) -> dict:
    flagged = flagged.astype(bool).to_numpy()
    truth = truth.astype(bool).to_numpy()
    tp = int((flagged & truth).sum())
    fp = int((flagged & ~truth).sum())
    fn = int((~flagged & truth).sum())
    return {"flagged": int(flagged.sum()), "true_injected": int(truth.sum()), "true_positives": tp,
            "precision": round(tp / (tp + fp), 4) if tp + fp else float("nan"),
            "recall": round(tp / (tp + fn), 4) if tp + fn else float("nan")}
