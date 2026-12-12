# ds208: does category change how much customers spend?

## 1. Overview and business question

Retailers lean on a few levers: push a category, run a promotion. This project asks one question of a retail
transaction file: **does category actually change how much customers spend?** It also checks the most common
lever, the discount, by comparing units sold and revenue with and without one.

The whole workflow (load, clean, impute, analyse) lives in `src/pipeline.py`. The notebook tells the story on top of
it, and the tests pin down every rule.

> **This is observational analysis. It does not establish causation.** It shows how spending differs between
> groups in historical data, not what would happen if we changed a category mix or ran a promotion.
> See [Data limitations](#12-data-limitations-and-caveats).

## 2. Dataset

`retail_store_sales.csv`: **12,575 transactions from January 2022 to January 2025**, one row per transaction.

| Column | Meaning |
|---|---|
| Transaction ID, Customer ID | `TXN_#######`, `CUST_##` |
| Category, Item | 8 categories; items such as `Item_11_PAT` |
| Price Per Unit, Quantity, Total Spent | Total Spent = Price Per Unit x Quantity |
| Payment Method, Location | e.g. Credit Card, Digital Wallet; Online / In-store |
| Transaction Date | 2022-01-01 to 2025-01-18 |
| Discount Applied | True / False / blank |

Place the file at `data/retail_store_sales.csv` (or in the repo root).

## 3. Project structure

```
ds208/
├── README.md
├── requirements.txt          pinned dependencies
├── pytest.ini                tests/ discovery, imports from the repo root
├── data/
│   └── retail_store_sales.csv
├── src/
│   ├── __init__.py
│   └── pipeline.py           load, clean, impute, analyse, plot, command-line entry point
├── tests/
│   ├── conftest.py
│   ├── sample_data.py        eleven hand-made rows used by every test
│   ├── test_load.py
│   ├── test_clean.py
│   ├── test_analysis.py
│   └── test_pipeline.py      end to end + command line
└── notebooks/                the notebook that tells the story (imports src.pipeline)
```

## 4. Installation

Python 3.13 is what the pins were tested on.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

## 5. Running the pipeline

From the repo root:

```bash
python -m src.pipeline data/retail_store_sales.csv --out-dir outputs
```

This prints the cleaning report, the category table and the discount table, and writes to `outputs/`:
`clean_transactions.csv`, `category_summary.csv`, `category_totals.csv`, `discount_totals.csv`,
`category_total.png`, `discount_totals.png`.

| Option | Effect |
|---|---|
| *(no path)* | uses `data/retail_store_sales.csv`, else `retail_store_sales.csv` in the repo root |
| `--out-dir DIR` | also write the files above |
| `--no-plots` | with `--out-dir`: skip the PNGs |

The exit code is `2` with a message if the CSV is not found. Importing `src.pipeline` runs nothing and does not
load matplotlib. From Python:

```python
from src import pipeline as pl

raw = pl.load()                       # untouched copy
df, report = pl.clean_with_report(raw)
pl.category_summary(df); pl.discount_totals(df)
```

Try it on a tiny sample first:

```bash
python -c "import sys; sys.path.insert(0, 'tests'); from sample_data import make_raw; make_raw().to_csv('sample.csv', index=False)"
python -m src.pipeline sample.csv
```

## 6. Data cleaning methodology

Rules run in this order (`clean_with_report`). The raw frame is never modified.

1. **Strings:** strip whitespace from every text column.
2. **ID validation (regex):** `Transaction ID` `^TXN_\d{7}$`, `Customer ID` `^CUST_\d{2}$`, `Item` `^Item_\d+_[A-Z]+$`.
   Malformed values are counted and reported, not dropped.
3. **Duplicates:** keep the first row per Transaction ID (after stripping, so padded IDs match).
4. **Types:** parse `Transaction Date`; force Price Per Unit, Quantity and Total Spent to numeric (bad values become
   missing); standardise `Discount Applied` to **Yes / No / Unknown**. Blank or unrecognised flags become Unknown.
5. **Imputation, item recovery, drops:** see below.
6. **Date parts:** add `Year`, `Month` (first day of the month) and `Weekday`.
7. **Helper columns** used during cleaning are removed from the final data.

## 7. Imputation and item recovery

**Imputation** rebuilds a missing value from the other two, **only when exactly one of the three is missing**:

| Missing | Rebuilt as | Rounded to |
|---|---|---|
| Price Per Unit | Total / Quantity | 2 decimals |
| Quantity | Total / Price | whole units |
| Total Spent | Price x Quantity | 2 decimals |

Nothing is guessed when two or more are missing: those rows are **dropped** and their IDs are kept in the report.
Divisions by zero are skipped, so a zero quantity cannot produce a price and a zero price cannot produce a
quantity; such rows are treated as non-derivable.

**Item recovery:** every (Category, Price Per Unit) pair should map to exactly one Item. That is validated first
(`validate_category_price_unique` raises `ValueError` if it is not true), then a lookup table is merged back in to
fill missing Items.

## 8. Data quality checks

- **Price x Quantity = Total Spent** on every kept row (`check_consistency`, tolerance 0.01).
- **Tracked IDs:** `imputed_ids` (rebuilt rows) and `dropped_ids` (non-derivable rows) in the report.
- **Row accounting:** raw rows - duplicates - dropped = clean rows.
- **Malformed IDs** per column, **Unknown discount flags** and **items still missing** are counted.

Result on the full file: 12,575 raw rows; 609 rescued (Price rebuilt from Total / Quantity); 604 dropped (4.8%),
all missing both Quantity and Total; **11,971 clean rows**; 0 rows where Price x Quantity differs from Total.

## 9. Category spending analysis and confidence intervals

For each category: mean and median Total Spent per transaction, rank by mean (1 = highest, ties share a rank),
sample size `n`, standard deviation, standard error `std / sqrt(n)`, and a **95% confidence interval**
`mean +/- 1.959963984540054 x se` (the central limit theorem; the notebook's z-score).

| Category | Mean | 95% CI |
|---|---|---|
| Butchers | 139.12 | 134.03 to 144.20 |
| Milk Products | 119.04 | 114.36 to 123.72 |

Butchers ranks first and Milk Products eighth of eight. Their intervals do not overlap. Total revenue by category is
also reported (Butchers 208,118; Milk Products 180,112).

## 10. Discount analysis

Units sold and revenue by `Discount Applied` (`discount_totals`), plus a one-way ANOVA on spend per transaction,
Yes vs No (`discount_spend_test`, Unknown excluded).

| Discount Applied | Units sold | Revenue |
|---|---|---|
| Yes | 22,239 | 524,444 |
| No | 22,123 | 515,135 |
| Unknown | 21,914 | 512,492 |

Spend per transaction is $130.49 with a discount and $129.95 without (p = 0.80); units per transaction 5.53 against
5.58; revenue per unit $23.58 against $23.29.

## 11. Key findings and business interpretation

- **Butchers** has the highest average transaction spending and **Milk Products** the lowest ($139.12 vs $119.04, a
  gap of about $20 that is not noise).
- Category differences exist but are **not sufficient on their own to justify a growth strategy**: no single
  department is pulling the business forward.
- **Discounted transactions do not show a meaningful increase in spending per transaction.** The small edge for
  "Yes" (0.5% more units, 1.8% more revenue) comes almost entirely from having 55 more transactions, not from fuller
  or pricier baskets.
- On this evidence, broad promotions mostly subsidise trips that would have happened anyway.
- **Recommendation:** run a **randomised promotion holdout experiment** (promotion for a random half of stores or
  customers, compared on traffic and net margin against the rest) before committing to discounting. First ask the
  data owner for net-of-discount amounts and the missing discount flags.

## 12. Data limitations and caveats

- **No causation.** These are observed differences in historical data; no randomisation was involved.
- **Unknown discount flags** (3,988 of 11,971 clean rows, about a third) limit interpretation. That group looks like
  the other two, but this cannot be proven.
- **Revenue is list-price revenue, not verified net revenue.** Price x Quantity equals Total Spent even on discounted
  rows, so the data cannot show what each discount gave away; the true cost of a promotion is likely larger than any
  lift.
- Totals mix how many transactions there are with how much each one spends, so the fair comparison is spend per
  transaction.
- The data shows whether discounted shoppers spent more once they were there, **not whether a discount brought a
  customer through the door**.
- 604 rows (4.8%) were dropped because two of the three money fields were missing; dropping is only harmless if
  those rows are a random slice, which this pipeline does not test.

## 13. Tests (pytest)

```bash
python -m pip install -r requirements.txt     # includes pytest
python -m pytest                              # all tests
python -m pytest -v                           # one line per test
python -m pytest tests/test_clean.py -k zero  # a subset
```

`pytest.ini` points pytest at `tests/` and puts the repo root on the import path, so `from src.pipeline import ...`
works. The suite uses **no production data**: `tests/sample_data.py` builds eleven small rows (complete, one field
missing, two missing, zero quantity, padded strings, malformed IDs, a duplicate), and file tests write their own CSV
to pytest's `tmp_path`.

| File | Covers |
|---|---|
| `test_load.py` | CSV loading, raw data kept unchanged, missing file, not mutating the raw frame |
| `test_clean.py` | strings, ID regex, dates and numerics, discount standardisation, duplicates, price/quantity/total imputation, zero quantities and non-derivable rows, item recovery, category-price uniqueness, Price x Quantity check, date parts, tracked IDs |
| `test_analysis.py` | category mean/median/rank (including ties), standard deviation and n, confidence intervals, totals, discount aggregation and ANOVA |
| `test_pipeline.py` | end-to-end run, report, output files and plots, command line, no work done on import |
