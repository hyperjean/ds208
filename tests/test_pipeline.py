"""End-to-end: CSV in, results and files out. Uses only the small sample written to tmp_path."""
import subprocess
import sys
from pathlib import Path

import pytest
from sample_data import make_raw

from src.pipeline import CSV_NAME, format_report, main, run_pipeline, save_outputs

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def sample_csv(tmp_path):
    path = tmp_path / CSV_NAME
    make_raw().to_csv(path, index=False)
    return path


def test_run_pipeline_end_to_end(sample_csv):
    res = run_pipeline(sample_csv)
    assert len(res.raw) == 11 and len(res.clean) == 7
    assert res.report["rows_imputed"] == 3 and res.report["rows_dropped"] == 3
    assert res.report["inconsistent_rows"] == 0


def test_run_pipeline_category_results(sample_csv):
    cats = run_pipeline(sample_csv).category_summary.set_index("category")
    assert cats.loc["Beverages", "mean"] == pytest.approx(96.25) and cats.loc["Beverages", "rank"] == 1
    assert cats.loc["Butchers", "rank"] == 4
    assert cats["n"].sum() == 7


def test_run_pipeline_discount_results(sample_csv):
    d = run_pipeline(sample_csv).discount_totals.set_index("Discount Applied")
    assert d.loc["Yes", ["Quantity", "Total Spent"]].tolist() == [7, 144.5]
    assert d.loc["No", ["Quantity", "Total Spent"]].tolist() == [5, 40.0]
    assert d.loc["Unknown", ["Quantity", "Total Spent"]].tolist() == [4, 87.5]


def test_run_pipeline_keeps_the_raw_frame_untouched(sample_csv):
    raw = run_pipeline(sample_csv).raw
    assert raw.loc[8, "Category"] == "  Patisserie "


def test_run_pipeline_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        run_pipeline(tmp_path / "missing.csv")


def test_format_report_lists_the_key_numbers(sample_csv):
    text = format_report(run_pipeline(sample_csv))
    for expected in ("Raw rows:", "11", "Clean rows:", "Dropped (not derivable):", "CATEGORY SPEND", "DISCOUNT APPLIED"):
        assert expected in text


def test_save_outputs_writes_tables_without_plots(sample_csv, tmp_path):
    files = save_outputs(run_pipeline(sample_csv), tmp_path / "out", plots=False)
    assert sorted(f.name for f in files) == ["category_summary.csv", "category_totals.csv",
                                             "clean_transactions.csv", "discount_totals.csv"]
    assert all(f.exists() for f in files)


def test_save_outputs_writes_the_two_figures(sample_csv, tmp_path):
    pytest.importorskip("matplotlib")
    pytest.importorskip("seaborn")
    files = save_outputs(run_pipeline(sample_csv), tmp_path / "out", plots=True)
    pngs = [f for f in files if f.suffix == ".png"]
    assert sorted(f.name for f in pngs) == ["category_total.png", "discount_totals.png"]
    assert all(f.stat().st_size > 1000 for f in pngs)


def test_main_prints_the_report_and_writes_outputs(sample_csv, tmp_path, capsys):
    code = main([str(sample_csv), "--out-dir", str(tmp_path / "out"), "--no-plots"])
    out = capsys.readouterr().out
    assert code == 0 and "Clean rows:" in out and "Wrote 4 files" in out
    assert (tmp_path / "out" / "clean_transactions.csv").exists()


def test_main_returns_2_when_the_csv_is_missing(tmp_path, capsys):
    assert main([str(tmp_path / "missing.csv")]) == 2
    assert "CSV not found" in capsys.readouterr().err


def _run(*args):
    return subprocess.run([sys.executable, *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120)


def test_importing_the_module_runs_nothing():
    res = _run("-c", "import sys, src.pipeline; print('pyplot' if 'matplotlib.pyplot' in sys.modules else 'lazy')")
    assert res.returncode == 0 and res.stdout.strip() == "lazy" and res.stderr == ""


def test_command_line_entry_point(sample_csv):
    res = _run("-m", "src.pipeline", str(sample_csv))
    assert res.returncode == 0
    assert "Clean rows:" in res.stdout and "Butchers" in res.stdout
