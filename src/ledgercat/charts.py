"""Static PNG charts for the demo (matplotlib, Agg backend)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BLUE = "#257de0"
ORANGE = "#f47230"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e5e5e5"


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_axisbelow(True)


def expense_chart(pnl: pd.DataFrame, path: str | Path, n_clients: int | None = None) -> Path:
    exp = pnl[(pnl["kind"] == "account") & (pnl["code"].str.startswith("6"))]
    exp = exp[exp["Total"] > 0].sort_values("Total")
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=150)
    bars = ax.barh(exp["line"], exp["Total"], color=BLUE, height=0.62)
    _style(ax)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    for b, v in zip(bars, exp["Total"]):
        ax.text(b.get_width(), b.get_y() + b.get_height() / 2, f"  ${v:,.0f}", va="center",
                fontsize=8, color=TEXT)
    ax.set_xlabel("Total spend Oct-Dec 2026 (USD, synthetic)", color=MUTED, fontsize=9)
    who = f"{n_clients} fictional clients" if n_clients else "fictional clients"
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _p: f"${v / 1000:,.0f}k"))
    ax.set_title(f"Q4 operating expenses by category - {who}", loc="left",
                 color=TEXT, fontsize=11, fontweight="bold")
    ax.set_xlim(0, exp["Total"].max() * 1.18)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


def threshold_chart(sweep: pd.DataFrame, chosen: float, path: str | Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150)
    ax.plot(sweep["threshold"], sweep["coverage"] * 100, color=BLUE, linewidth=2, marker="o", markersize=4)
    ax.plot(sweep["threshold"], sweep["auto_accuracy"] * 100, color=ORANGE, linewidth=2, marker="o", markersize=4)
    _style(ax)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    last = sweep.iloc[-1]
    ax.annotate("Auto-categorised share", (last["threshold"], last["coverage"] * 100), xytext=(6, 0),
                textcoords="offset points", va="center", fontsize=9, color=TEXT)
    ax.annotate("Accuracy of auto lines", (last["threshold"], last["auto_accuracy"] * 100), xytext=(6, 0),
                textcoords="offset points", va="center", fontsize=9, color=TEXT)
    ax.axvline(chosen, color=MUTED, linestyle="--", linewidth=1)
    ax.text(chosen, ax.get_ylim()[0] + 1, f" threshold used = {chosen:.2f}", color=MUTED, fontsize=8)
    ax.set_xlabel("ML confidence threshold (below it, a line goes to the review queue)", color=MUTED, fontsize=9)
    ax.set_ylabel("%", color=MUTED, fontsize=9)
    ax.set_title("Coverage vs accuracy on held-out months (Oct-Dec)", loc="left", color=TEXT,
                 fontsize=11, fontweight="bold")
    ax.set_xlim(sweep["threshold"].min() - 0.02, sweep["threshold"].max() + 0.22)
    ax.set_xticks([round(x, 1) for x in sweep["threshold"] if abs(x * 10 - round(x * 10)) < 1e-9])
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)
