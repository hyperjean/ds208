"""ds208 retail pipeline: load -> clean -> analyse -> (optionally) visualise.

Business question: does category actually change how much customers spend?

Nothing runs when this module is imported. Use the functions directly (the notebook does),
or run it from the repo root:

    python -m src.pipeline data/retail_store_sales.csv --out-dir outputs
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- constants
P, Q, T = "Price Per Unit", "Quantity", "Total Spent"
Z95 = 1.959963984540054                      # two-sided 95% z-score used by the notebook
CSV_NAME = "retail_store_sales.csv"
REPO_ROOT = Path(__file__).resolve().parents[1]
DISCOUNT_ORDER = ("Yes", "No", "Unknown")
HELPER_COLUMNS = ["not_derivable", "item_recovered", "imputed_field"]
ID_PATTERNS = {
    "Transaction ID": r"^TXN_\d{7}$",
    "Customer ID": r"^CUST_\d{2}$",
    "Item": r"^Item_\d+_[A-Z]+$",
}
PALETTE = ["#8A1518", "#0B5D34", "#E5A024", "#1D4E89", "#C85A32", "#4F8A8B", "#7A6A58", "#343A40"]


# =========================================================================== 1. LOAD
def find_data(path=None) -> Path:
    """Resolve the CSV: an explicit path, else data/ or the repo root (no machine-specific paths)."""
    if path is not None:
        return Path(path)
    for cand in (REPO_ROOT / "data" / CSV_NAME, REPO_ROOT / CSV_NAME):
        if cand.exists():
            return cand
    return REPO_ROOT / "data" / CSV_NAME


def load(path=None) -> pd.DataFrame:
    """Read the raw CSV with pandas, exactly as delivered. Callers keep this as the untouched `raw`."""
    return pd.read_csv(find_data(path))


# =========================================================================== 2. CLEAN
def clean_strings(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace from every text column (Discount Applied is standardised in fix_types)."""
    df = df.copy()
    for col in df.select_dtypes(include=["object", "string"]).columns:
        if col == "Discount Applied":
            continue
        df[col] = df[col].astype("string").str.strip()
    return df


def validate_ids(df: pd.DataFrame) -> dict:
    """Regex-check Transaction ID, Customer ID and Item. Returns the number of malformed values per column."""
    report = {}
    for col, pat in ID_PATTERNS.items():
        s = df[col].dropna().astype("string")
        report[col] = int((~s.str.match(pat)).sum())
    return report


def fix_types(df: pd.DataFrame) -> pd.DataFrame:
    """Parse dates, force numerics (bad values become NaN/NaT) and standardise Discount Applied."""
    df = df.copy()
    df["Transaction Date"] = pd.to_datetime(df["Transaction Date"], errors="coerce")
    for c in (P, Q, T):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    s = df["Discount Applied"].astype("string").str.strip().str.lower()
    df["Discount Applied"] = s.map({"true": "Yes", "false": "No"}).fillna("Unknown")
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the first row for each Transaction ID."""
    return df.drop_duplicates(subset="Transaction ID")


def impute_price_qty_total(df: pd.DataFrame) -> pd.DataFrame:
    """Rebuild Price, Quantity or Total from the other two, only when exactly one of the three is missing.

    Rows with two or more missing are never guessed: they are flagged `not_derivable`.
    Divisions by zero are skipped (a zero quantity cannot give a price, a zero price cannot give a quantity).
    Adds helper columns `imputed_field` and `not_derivable`.
    """
    df = df.copy()
    df["imputed_field"] = "none"
    m = df[P].isna() & df[Q].notna() & df[T].notna() & (df[Q] != 0)
    df.loc[m, P] = (df.loc[m, T] / df.loc[m, Q]).round(2)
    df.loc[m, "imputed_field"] = P
    m = df[Q].isna() & df[P].notna() & df[T].notna() & (df[P] != 0)
    df.loc[m, Q] = (df.loc[m, T] / df.loc[m, P]).round(0)
    df.loc[m, "imputed_field"] = Q
    m = df[T].isna() & df[P].notna() & df[Q].notna()
    df.loc[m, T] = (df.loc[m, P] * df.loc[m, Q]).round(2)
    df.loc[m, "imputed_field"] = T
    df["not_derivable"] = df[[P, Q, T]].isna().any(axis=1)
    return df


def validate_category_price_unique(df: pd.DataFrame) -> None:
    """Raise ValueError unless every (Category, Price Per Unit) pair maps to exactly one Item."""
    known = df.dropna(subset=["Item", P])
    per_pair = known.groupby(["Category", P])["Item"].nunique()
    bad = per_pair[per_pair > 1]
    if not bad.empty:
        raise ValueError(
            f"Price -> Item is not unique within a category for {len(bad)} pair(s), e.g. {list(bad.index[:3])}"
        )


def recover_items(df: pd.DataFrame) -> pd.DataFrame:
    """Rebuild missing Items from a (Category, Price) lookup merged back in. Adds `item_recovered`."""
    validate_category_price_unique(df)
    known = df.dropna(subset=["Item", P])
    lookup = known.groupby(["Category", P])["Item"].agg(lambda s: s.mode()[0]).reset_index()
    df = df.merge(lookup.rename(columns={"Item": "Item_lookup"}), on=["Category", P], how="left")
    df["item_recovered"] = df["Item"].isna() & df["Item_lookup"].notna()
    df["Item"] = df["Item"].fillna(df["Item_lookup"])
    return df.drop(columns="Item_lookup")


def check_consistency(df: pd.DataFrame, tol: float = 0.01) -> int:
    """Number of rows where Price x Quantity differs from Total Spent by more than `tol`."""
    c = df.dropna(subset=[P, Q, T])
    return int((np.abs(c[P] * c[Q] - c[T]) > tol).sum())


def add_date_parts(df: pd.DataFrame) -> pd.DataFrame:
    """Add Year, Month (first day of the month) and Weekday (name)."""
    df = df.copy()
    df["Year"] = df["Transaction Date"].dt.year
    df["Month"] = df["Transaction Date"].dt.to_period("M").dt.to_timestamp()
    df["Weekday"] = df["Transaction Date"].dt.day_name()
    return df


def clean_with_report(raw: pd.DataFrame):
    """Run every cleaning rule in the notebook's order. Returns (clean_df, report).

    The input is never modified. The report tracks duplicates, imputed and dropped transaction IDs,
    recovered items, malformed IDs and the Price x Quantity = Total check.
    """
    report = {"rows_raw": len(raw)}
    df = clean_strings(raw)
    report["bad_ids"] = validate_ids(df)
    df = remove_duplicates(df)
    report["duplicates_removed"] = report["rows_raw"] - len(df)
    df = fix_types(df)
    df = impute_price_qty_total(df)
    df = recover_items(df)

    imputed = df["imputed_field"] != "none"
    report["imputed_ids"] = df.loc[imputed, "Transaction ID"].tolist()
    report["rows_imputed"] = len(report["imputed_ids"])
    report["imputed_by_field"] = df.loc[imputed, "imputed_field"].value_counts().to_dict()
    report["items_recovered"] = int(df["item_recovered"].sum())
    report["dropped_ids"] = df.loc[df["not_derivable"], "Transaction ID"].tolist()
    report["rows_dropped"] = len(report["dropped_ids"])

    df = df[~df["not_derivable"]].reset_index(drop=True)
    df = add_date_parts(df)
    df = df.drop(columns=HELPER_COLUMNS, errors="ignore")      # no helper columns in the final data
    report["rows_clean"] = len(df)
    report["discount_unknown"] = int((df["Discount Applied"] == "Unknown").sum())
    report["items_still_missing"] = int(df["Item"].isna().sum())
    report["inconsistent_rows"] = check_consistency(df)
    return df, report


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Notebook-style wrapper: the clean frame, with the report entries stored in `df.attrs`."""
    df, report = clean_with_report(raw)
    df.attrs.update(report)
    return df


# =========================================================================== 3. ANALYSE
def build_cat_df(df: pd.DataFrame) -> pd.DataFrame:
    """Mean and median Total Spent per category, ranked by mean (1 = highest, ties share a rank)."""
    cat_df = (
        df.groupby("Category")[T]
        .agg(mean="mean", median="median")
        .reset_index()
        .rename(columns={"Category": "category"})
    )
    cat_df["rank"] = cat_df["mean"].rank(ascending=False, method="min").astype(int)
    return cat_df


def clt_categories(df: pd.DataFrame, cat_df: pd.DataFrame, z: float = Z95) -> pd.DataFrame:
    """Add sample size, standard deviation, standard error and a z-based 95% CI to `cat_df`."""
    stats = (
        df.dropna(subset=[T])
        .groupby("Category")[T]
        .agg(n="count", std="std")
        .reset_index()
        .rename(columns={"Category": "category"})
    )
    c = cat_df.merge(stats, on="category", how="left")
    c["se"] = c["std"] / np.sqrt(c["n"])
    c["ci_low"] = c["mean"] - z * c["se"]
    c["ci_high"] = c["mean"] + z * c["se"]
    return c.sort_values("rank", ascending=True).reset_index(drop=True)


def category_summary(df: pd.DataFrame) -> pd.DataFrame:
    """build_cat_df + clt_categories in one call."""
    return clt_categories(df, build_cat_df(df))


def category_totals(df: pd.DataFrame) -> pd.DataFrame:
    """Total revenue (list-price) per category, largest first."""
    return df.groupby("Category")[T].sum().sort_values(ascending=False).reset_index(name="total_spent")


def discount_totals(df: pd.DataFrame) -> pd.DataFrame:
    """Transactions, units sold and revenue by discount status, ordered Yes, No, Unknown."""
    g = df.groupby("Discount Applied").agg(
        n=("Transaction ID", "count"), Quantity=(Q, "sum"), **{T: (T, "sum")}
    )
    g["units_per_txn"] = g["Quantity"] / g["n"]
    g["spend_per_unit"] = g[T] / g["Quantity"]
    g["spend_per_txn"] = g[T] / g["n"]
    order = [x for x in DISCOUNT_ORDER if x in g.index]
    return g.reindex(order).reset_index()


def discount_spend_test(df: pd.DataFrame) -> dict:
    """One-way ANOVA on spend per transaction, Yes vs No (Unknown excluded). Needs SciPy."""
    from scipy import stats as sps

    yes = df.loc[df["Discount Applied"] == "Yes", T]
    no = df.loc[df["Discount Applied"] == "No", T]
    return {"mean_yes": float(yes.mean()), "mean_no": float(no.mean()),
            "p_value": float(sps.f_oneway(yes, no).pvalue)}


# =========================================================================== 4. VISUALISE (matplotlib is imported lazily)
def category_total_plot(cat_total: pd.DataFrame):
    """Horizontal bars of total spend by category."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid")
    color_map = {cat: PALETTE[i % len(PALETTE)] for i, cat in enumerate(cat_total["Category"])}
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    sns.barplot(data=cat_total, x="total_spent", y="Category", hue="Category",
                palette=color_map, legend=False, ax=ax)
    for i, r in cat_total.iterrows():
        ax.text(r["total_spent"] + cat_total["total_spent"].max() * 0.012, i,
                f"{r['total_spent']:,.2f}", va="center", fontsize=9)
    ax.set_xlim(0, cat_total["total_spent"].max() * 1.18)
    ax.set_title("Total Spent by category", loc="left")
    ax.set_xlabel("Total Spent")
    ax.set_ylabel("")
    fig.tight_layout()
    return fig


def discount_totals_plot(disc: pd.DataFrame):
    """Side-by-side bars: units sold and revenue by Discount Applied."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid")
    colors = {"Yes": PALETTE[0], "No": PALETTE[4], "Unknown": PALETTE[7]}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    sns.barplot(data=disc, x="Discount Applied", y="Quantity", hue="Discount Applied",
                palette=colors, legend=False, ax=axes[0])
    axes[0].set(title="Units sold by Discount Applied", xlabel="", ylabel="Quantity")
    sns.barplot(data=disc, x="Discount Applied", y=T, hue="Discount Applied",
                palette=colors, legend=False, ax=axes[1])
    axes[1].set(title="Revenue by Discount Applied", xlabel="", ylabel=T)
    for ax in axes:
        for container in ax.containers:
            ax.bar_label(container, labels=[f"{v:,.0f}" for v in container.datavalues],
                         padding=3, fontsize=10)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.08)    # room for the labels
    fig.tight_layout()
    return fig


# =========================================================================== 5. RUN
@dataclass
class PipelineResult:
    raw: pd.DataFrame
    clean: pd.DataFrame
    report: dict
    category_summary: pd.DataFrame
    category_totals: pd.DataFrame
    discount_totals: pd.DataFrame


def run_pipeline(path=None) -> PipelineResult:
    """Load -> clean -> analyse. The raw frame is returned untouched alongside the results."""
    raw = load(path)
    df, report = clean_with_report(raw)
    return PipelineResult(
        raw=raw, clean=df, report=report,
        category_summary=category_summary(df),
        category_totals=category_totals(df),
        discount_totals=discount_totals(df),
    )


def format_report(result: PipelineResult) -> str:
    """Plain-text summary printed by the command line interface."""
    r = result.report
    pct = 100 * r["rows_dropped"] / r["rows_raw"] if r["rows_raw"] else 0.0
    lines = [
        "CLEANING",
        f"  Raw rows:                 {r['rows_raw']:,}",
        f"  Duplicates removed:       {r['duplicates_removed']:,}",
        f"  Rescued by imputation:    {r['rows_imputed']:,}  {r['imputed_by_field']}",
        f"  Items recovered:          {r['items_recovered']:,}",
        f"  Dropped (not derivable):  {r['rows_dropped']:,} ({pct:.1f}% of raw)",
        f"  Clean rows:               {r['rows_clean']:,}",
        f"  Price x Qty != Total:     {r['inconsistent_rows']:,}",
        f"  Discount flag Unknown:    {r['discount_unknown']:,}",
        f"  Malformed IDs:            {r['bad_ids']}",
        "",
        "CATEGORY SPEND PER TRANSACTION (95% CI)",
        result.category_summary.round(2).to_string(index=False),
        "",
        "DISCOUNT APPLIED",
        result.discount_totals.round(2).to_string(index=False),
    ]
    return "\n".join(lines)


def save_outputs(result: PipelineResult, out_dir, plots: bool = True) -> list:
    """Write the clean data, summary tables and (optionally) the two figures into `out_dir`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, frame in (("clean_transactions.csv", result.clean),
                        ("category_summary.csv", result.category_summary),
                        ("category_totals.csv", result.category_totals),
                        ("discount_totals.csv", result.discount_totals)):
        frame.to_csv(out / name, index=False)
        written.append(out / name)
    if plots:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt

        for name, fig in (("category_total.png", category_total_plot(result.category_totals)),
                          ("discount_totals.png", discount_totals_plot(result.discount_totals))):
            fig.savefig(out / name, dpi=130)
            plt.close(fig)
            written.append(out / name)
    return written


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.pipeline",
                                     description="Load, clean and analyse the retail transactions CSV.")
    parser.add_argument("csv", nargs="?", default=None,
                        help=f"path to {CSV_NAME} (default: data/ or the repo root)")
    parser.add_argument("--out-dir", help="also write the clean data, summary tables and figures here")
    parser.add_argument("--no-plots", action="store_true", help="with --out-dir: skip the PNG figures")
    args = parser.parse_args(argv)
    try:
        result = run_pipeline(args.csv)
    except FileNotFoundError as exc:
        print(f"error: CSV not found: {exc.filename or find_data(args.csv)}", file=sys.stderr)
        return 2
    print(format_report(result))
    if args.out_dir:
        files = save_outputs(result, args.out_dir, plots=not args.no_plots)
        print(f"\nWrote {len(files)} files to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
