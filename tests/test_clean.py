import numpy as np
import pandas as pd
import pytest
from sample_data import make_raw

from src.pipeline import (HELPER_COLUMNS, P, Q, T, add_date_parts, check_consistency, clean, clean_strings,
                          clean_with_report, fix_types, impute_price_qty_total, recover_items,
                          remove_duplicates, validate_category_price_unique, validate_ids)

NAN = np.nan


def money(p, q, t):
    """One-row frame with the three money fields."""
    return pd.DataFrame({P: [p], Q: [q], T: [t]})


# --------------------------------------------------------------------------- strings, ids, types
def test_clean_strings_strips_text_columns_but_leaves_discount_and_numbers():
    df = pd.DataFrame({"Category": ["  Food "], "Item": ["Item_1_FOOD  "], "Discount Applied": [" TRUE "], P: [1.5]})
    out = clean_strings(df)
    assert out.loc[0, "Category"] == "Food" and out.loc[0, "Item"] == "Item_1_FOOD"
    assert out.loc[0, "Discount Applied"] == " TRUE "      # standardised later, in fix_types
    assert out.loc[0, P] == 1.5
    assert df.loc[0, "Category"] == "  Food "              # input untouched


@pytest.mark.parametrize("column, value, bad", [
    ("Transaction ID", "TXN_1234567", 0),
    ("Transaction ID", "TXN_123456", 1),       # six digits
    ("Transaction ID", "txn_1234567", 1),      # lower case
    ("Customer ID", "CUST_09", 0),
    ("Customer ID", "CUST_1", 1),
    ("Customer ID", "CUST_123", 1),
    ("Item", "Item_10_PAT", 0),
    ("Item", "Item_x_PAT", 1),
    ("Item", "bad_item", 1),
])
def test_validate_ids_counts_malformed_values(column, value, bad):
    df = pd.DataFrame({"Transaction ID": ["TXN_0000001"], "Customer ID": ["CUST_01"], "Item": ["Item_1_FOOD"]})
    df[column] = [value]
    assert validate_ids(df)[column] == bad


def test_validate_ids_ignores_missing_values():
    df = pd.DataFrame({"Transaction ID": ["TXN_0000001"], "Customer ID": [None], "Item": [None]})
    assert validate_ids(df) == {"Transaction ID": 0, "Customer ID": 0, "Item": 0}


def test_fix_types_parses_dates_and_coerces_bad_ones_to_nat():
    df = make_raw().iloc[:2].copy()
    df["Transaction Date"] = ["2023-01-05", "not a date"]
    out = fix_types(df)
    assert out.loc[0, "Transaction Date"] == pd.Timestamp("2023-01-05")
    assert pd.isna(out.loc[1, "Transaction Date"])


def test_fix_types_forces_numeric_columns():
    df = make_raw().iloc[:2].copy()
    df[P], df[Q], df[T] = ["8.5", "abc"], ["2", "3"], ["17", "x"]
    out = fix_types(df)
    assert out[P].tolist()[0] == 8.5 and pd.isna(out[P].tolist()[1])
    assert out[Q].tolist() == [2.0, 3.0]
    assert out[T].tolist()[0] == 17.0 and pd.isna(out[T].tolist()[1])


@pytest.mark.parametrize("flag, expected", [
    (True, "Yes"), (False, "No"), ("True", "Yes"), ("false", "No"), (" TRUE ", "Yes"),
    ("maybe", "Unknown"), (None, "Unknown"), (np.nan, "Unknown"), ("", "Unknown"),
])
def test_fix_types_standardises_discount_to_yes_no_unknown(flag, expected):
    df = make_raw().iloc[:1].copy()
    df["Discount Applied"] = pd.Series([flag], dtype="object")
    assert fix_types(df).loc[0, "Discount Applied"] == expected


# --------------------------------------------------------------------------- duplicates
def test_remove_duplicates_keeps_first_transaction_id():
    df = pd.DataFrame({"Transaction ID": ["A", "B", "A"], "Total Spent": [1, 2, 3]})
    out = remove_duplicates(df)
    assert out["Transaction ID"].tolist() == ["A", "B"] and out["Total Spent"].tolist() == [1, 2]


def test_duplicates_are_found_after_whitespace_is_stripped():
    df, report = clean_with_report(make_raw())
    assert report["duplicates_removed"] == 1
    assert df["Transaction ID"].is_unique


# --------------------------------------------------------------------------- imputation
@pytest.mark.parametrize("p, q, t, field, expected", [
    (NAN, 2.0, 16.0, P, (8.0, 2.0, 16.0)),
    (8.0, NAN, 16.0, Q, (8.0, 2.0, 16.0)),
    (8.0, 2.0, NAN, T, (8.0, 2.0, 16.0)),
    (NAN, 3.0, 10.0, P, (3.33, 3.0, 10.0)),         # rounded to cents
    (8.0, 2.0, 16.0, "none", (8.0, 2.0, 16.0)),     # nothing missing -> nothing imputed
    (8.0, 0.0, NAN, T, (8.0, 0.0, 0.0)),            # zero quantity still gives a total of zero
])
def test_imputes_exactly_one_missing_value(p, q, t, field, expected):
    out = impute_price_qty_total(money(p, q, t))
    assert out.loc[0, "imputed_field"] == field
    assert (out.loc[0, P], out.loc[0, Q], out.loc[0, T]) == pytest.approx(expected)
    assert not out.loc[0, "not_derivable"]


@pytest.mark.parametrize("p, q, t", [
    (NAN, NAN, 16.0), (NAN, 2.0, NAN), (8.0, NAN, NAN), (NAN, NAN, NAN),
])
def test_two_or_more_missing_values_are_never_guessed(p, q, t):
    out = impute_price_qty_total(money(p, q, t))
    assert out.loc[0, "imputed_field"] == "none"
    assert out.loc[0, "not_derivable"]
    assert out[[P, Q, T]].isna().sum(axis=1).iloc[0] == sum(pd.isna(v) for v in (p, q, t))


@pytest.mark.parametrize("p, q, t", [
    (NAN, 0.0, 0.0),      # price = 0 / 0 is undefined
    (NAN, 0.0, 25.0),     # price = 25 / 0 is undefined
    (0.0, NAN, 16.0),     # quantity = 16 / 0 is undefined
])
def test_zero_denominators_are_skipped_and_flagged_not_derivable(p, q, t):
    out = impute_price_qty_total(money(p, q, t))
    assert out.loc[0, "imputed_field"] == "none"
    assert out.loc[0, "not_derivable"]


def test_imputation_does_not_modify_its_input():
    df = money(NAN, 2.0, 16.0)
    impute_price_qty_total(df)
    assert pd.isna(df.loc[0, P])


# --------------------------------------------------------------------------- items
def test_missing_item_is_recovered_through_the_category_price_lookup():
    df = pd.DataFrame({
        "Category": ["Food", "Food", "Beverages"],
        "Item": ["Item_3_FOOD", None, None],
        P: [8.0, 8.0, 8.0],                           # same price, different category: must not leak
    })
    out = recover_items(df)
    assert out["Item"].tolist()[:2] == ["Item_3_FOOD", "Item_3_FOOD"]
    assert pd.isna(out.loc[2, "Item"])
    assert out["item_recovered"].tolist() == [False, True, False]


def test_item_stays_missing_when_the_price_is_unknown():
    df = pd.DataFrame({"Category": ["Food", "Food"], "Item": ["Item_3_FOOD", None], P: [8.0, np.nan]})
    out = recover_items(df)
    assert pd.isna(out.loc[1, "Item"]) and not out.loc[1, "item_recovered"]


def test_recover_items_keeps_one_row_per_input_row():
    df = pd.DataFrame({"Category": ["Food"] * 3, "Item": ["Item_3_FOOD", None, None], P: [8.0, 8.0, 8.0]})
    assert len(recover_items(df)) == 3


def test_category_price_uniqueness_is_validated():
    ok = pd.DataFrame({"Category": ["Food", "Food"], "Item": ["Item_3_FOOD", "Item_3_FOOD"], P: [8.0, 8.0]})
    validate_category_price_unique(ok)                                   # no error
    bad = pd.DataFrame({"Category": ["Food", "Food"], "Item": ["Item_3_FOOD", "Item_4_FOOD"], P: [8.0, 8.0]})
    with pytest.raises(ValueError, match="not unique"):
        validate_category_price_unique(bad)
    with pytest.raises(ValueError, match="not unique"):
        recover_items(bad)


# --------------------------------------------------------------------------- consistency and date parts
@pytest.mark.parametrize("p, q, t, bad", [
    (8.0, 2.0, 16.0, 0), (8.0, 2.0, 17.0, 1), (8.0, 2.0, 16.005, 0), (8.0, 2.0, 16.02, 1),
    (8.0, NAN, 16.0, 0),                       # incomplete rows are not checked
])
def test_price_times_quantity_consistency(p, q, t, bad):
    assert check_consistency(money(p, q, t)) == bad


def test_add_date_parts():
    df = pd.DataFrame({"Transaction Date": pd.to_datetime(["2023-01-05", "2023-04-01"])})
    out = add_date_parts(df)
    assert out["Year"].tolist() == [2023, 2023]
    assert out["Month"].tolist() == [pd.Timestamp("2023-01-01"), pd.Timestamp("2023-04-01")]
    assert out["Weekday"].tolist() == ["Thursday", "Saturday"]


# --------------------------------------------------------------------------- the whole cleaning step on the sample
@pytest.fixture
def cleaned():
    return clean_with_report(make_raw())


def test_clean_with_report_counts(cleaned):
    df, r = cleaned
    assert (r["rows_raw"], r["duplicates_removed"], r["rows_dropped"], r["rows_clean"]) == (11, 1, 3, 7)
    assert r["rows_imputed"] == 3 and r["imputed_by_field"] == {P: 1, Q: 1, T: 1}
    assert r["items_recovered"] == 1 and r["items_still_missing"] == 0
    assert r["inconsistent_rows"] == 0 and r["discount_unknown"] == 2
    assert len(df) == r["rows_clean"] == r["rows_raw"] - r["duplicates_removed"] - r["rows_dropped"]


def test_imputed_and_dropped_transaction_ids_are_tracked(cleaned):
    _, r = cleaned
    assert r["imputed_ids"] == ["TXN_1000002", "TXN_1000003", "TXN_1000004"]
    assert r["dropped_ids"] == ["TXN_1000005", "TXN_1000006", "TXN_1000007"]
    assert r["bad_ids"] == {"Transaction ID": 1, "Customer ID": 1, "Item": 1}


def test_clean_output_has_no_helper_columns_and_has_date_parts(cleaned):
    df, _ = cleaned
    assert not set(HELPER_COLUMNS) & set(df.columns)
    assert {"Year", "Month", "Weekday"} <= set(df.columns)
    assert df[[P, Q, T]].notna().all().all() and df["Item"].notna().all()


def test_clean_rebuilds_the_values_the_notebook_describes(cleaned):
    df, _ = cleaned
    row = df.set_index("Transaction ID")
    assert row.loc["TXN_1000002", P] == 8.0 and row.loc["TXN_1000002", "Item"] == "Item_3_FOOD"
    assert row.loc["TXN_1000003", Q] == 3.0
    assert row.loc["TXN_1000004", T] == 110.0
    assert row.loc["TXN_1000009", "Category"] == "Patisserie"
    assert row.loc["TXN_1000009", "Discount Applied"] == "Yes"


def test_clean_wrapper_returns_the_frame_with_the_report_in_attrs():
    df = clean(make_raw())
    assert df.attrs["rows_imputed"] == 3
    assert df.attrs["imputed_ids"][0] == "TXN_1000002"
    assert df.attrs["rows_dropped"] == 3
