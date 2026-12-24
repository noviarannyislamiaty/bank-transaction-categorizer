import json

from openpyxl import load_workbook

from ledgercat.cli import main


def test_demo_outputs_exist(demo_run):
    out, _ = demo_run
    for name in ["metrics.json", "categorized_q4.csv", "review_queue.csv", "pnl_q4.csv", "recurring.csv",
                 "threshold_sweep.csv", "ledgerleaf_q4_2026_bookkeeping.xlsx",
                 "q4_expenses_by_category.png", "threshold_tradeoff.png"]:
        assert (out / name).exists(), name
    assert (out / "q4_expenses_by_category.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_demo_metrics_are_sane(demo_run):
    _, m = demo_run
    assert m["data"]["label_match_rate"] == 1.0
    assert m["data"]["overlap_duplicates_removed"] > 0
    assert m["ml_only_heldout"]["accuracy"] > 0.85
    assert m["hybrid_heldout"]["auto_accuracy"] > 0.9
    assert 0.7 < m["hybrid_heldout"]["coverage_auto"] <= 1.0
    assert m["recurring"]["precision"] > 0.8 and m["recurring"]["recall"] > 0.7
    assert m["duplicates"]["recall"] > 0.5
    assert m["time_saved_estimate"]["hours_saved"] > 0
    assert m["llm_fallback_enabled"] is False


def test_workbook_structure_and_formatting(demo_run):
    out, _ = demo_run
    wb = load_workbook(out / "ledgerleaf_q4_2026_bookkeeping.xlsx")
    assert wb.sheetnames == ["P&L Summary", "Transactions", "Review Queue", "Recurring", "Duplicates", "Metrics"]
    ws = wb["P&L Summary"]
    assert ws["A4"].value == "Code" and ws["B4"].value == "Account"
    accounts = [ws.cell(row=r, column=2).value for r in range(5, ws.max_row + 1)]
    assert "Net Income" in accounts
    tx = wb["Transactions"]
    assert tx.freeze_panes == "A2" and tx.auto_filter.ref
    headers = [c.value for c in tx[1]]
    amount_col = headers.index("amount") + 1
    assert "#,##0.00" in tx.cell(row=2, column=amount_col).number_format
    assert tx.cell(row=1, column=1).font.bold
    rq = wb["Review Queue"]
    assert [c.value for c in rq[1]][-1] == "approved_category"


def test_no_ground_truth_leaks_into_workbook(demo_run):
    out, _ = demo_run
    wb = load_workbook(out / "ledgerleaf_q4_2026_bookkeeping.xlsx")
    headers = [c.value for c in wb["Transactions"][1]]
    assert "true_category" not in headers and "true_merchant" not in headers


def test_cli_generate_and_categorize(tmp_path, dataset, capsys):
    import pandas as pd
    assert main(["generate", "--data", str(tmp_path / "d"), "--seed", "11"]) == 0
    meta = json.loads(capsys.readouterr().out)
    assert meta["files"] == 24
    # build a tiny labelled history from the generated labels, categorise Q4 files
    from ledgercat.parser import load_statements
    raw = load_statements(sorted((tmp_path / "d" / "raw").glob("*Q1.csv")))
    labels = pd.read_csv(tmp_path / "d" / "labels.csv")
    hist = raw.merge(labels[["fingerprint", "category"]], on="fingerprint")[["description", "amount", "category"]]
    hist.to_csv(tmp_path / "history.csv", index=False)
    q4 = [str(p) for p in sorted((tmp_path / "d" / "raw").glob("*Q4.csv"))]
    rc = main(["categorize", *q4, "--history", str(tmp_path / "history.csv"),
               "--rules", str(tmp_path / "d" / "rules.json"), "--out", str(tmp_path / "o.xlsx")])
    assert rc == 0 and (tmp_path / "o.xlsx").exists()
    assert "lines categorised" in capsys.readouterr().out
