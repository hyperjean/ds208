import numpy as np
import pandas as pd
import pytest

from src.pipeline import (Z95, build_cat_df, category_summary, category_totals, clt_categories,
                          discount_spend_test, discount_totals)


@pytest.fixture
def spend():
    """A: 10, 20, 30 (mean 20, sd 10)   B: 40, 50, 60 (mean 50, sd 10)"""
    return pd.DataFrame({"Category": ["A"] * 3 + ["B"] * 3, "Total Spent": [10, 20, 30, 40, 50, 60]})


@pytest.fixture
def discounts():
    return pd.DataFrame({
        "Transaction ID": list("abcdefg"),
        "Discount Applied": ["No", "Yes", "Unknown", "Yes", "No", "Unknown", "Yes"],
        "Quantity": [2, 3, 1, 4, 5, 2, 1],
        "Total Spent": [20.0, 30.0, 10.0, 40.0, 50.0, 20.0, 10.0],
    })


# --------------------------------------------------------------------------- categories
def test_category_mean_median_and_rank(spend):
    c = build_cat_df(spend).set_index("category")
    assert c.loc["A", "mean"] == 20 and c.loc["A", "median"] == 20
    assert c.loc["B", "mean"] == 50
    assert c.loc["B", "rank"] == 1 and c.loc["A", "rank"] == 2


def test_tied_categories_share_a_rank():
    df = pd.DataFrame({"Category": ["A", "B", "C"], "Total Spent": [10, 10, 5]})
    c = build_cat_df(df).set_index("category")
    assert c.loc["A", "rank"] == c.loc["B", "rank"] == 1
    assert c.loc["C", "rank"] == 3


def test_sample_size_and_standard_deviation(spend):
    c = clt_categories(spend, build_cat_df(spend)).set_index("category")
    assert c.loc["A", "n"] == 3 and c.loc["A", "std"] == pytest.approx(10.0)


def test_confidence_interval_uses_the_notebooks_z_score(spend):
    assert Z95 == pytest.approx(1.959963984540054)
    c = clt_categories(spend, build_cat_df(spend)).set_index("category")
    se = 10 / np.sqrt(3)
    assert c.loc["A", "se"] == pytest.approx(se)
    assert c.loc["A", "ci_low"] == pytest.approx(20 - Z95 * se)
    assert c.loc["A", "ci_high"] == pytest.approx(20 + Z95 * se)
    assert c.loc["A", "ci_low"] == pytest.approx(8.684, abs=1e-3)       # independent of the formula
    assert c.loc["A", "ci_high"] == pytest.approx(31.316, abs=1e-3)


def test_a_custom_z_score_widens_or_narrows_the_interval(spend):
    narrow = clt_categories(spend, build_cat_df(spend), z=1.0).set_index("category")
    assert narrow.loc["A", "ci_high"] - narrow.loc["A", "ci_low"] == pytest.approx(2 * 10 / np.sqrt(3))


def test_results_are_sorted_by_rank(spend):
    assert clt_categories(spend, build_cat_df(spend))["category"].tolist() == ["B", "A"]


def test_category_summary_equals_the_two_steps(spend):
    pd.testing.assert_frame_equal(category_summary(spend), clt_categories(spend, build_cat_df(spend)))


def test_category_totals_are_sorted_largest_first(spend):
    t = category_totals(spend)
    assert t["Category"].tolist() == ["B", "A"] and t["total_spent"].tolist() == [150, 60]


# --------------------------------------------------------------------------- discounts
def test_discount_totals_units_and_revenue(discounts):
    d = discount_totals(discounts).set_index("Discount Applied")
    assert d.loc["Yes", ["n", "Quantity", "Total Spent"]].tolist() == [3, 8, 80.0]
    assert d.loc["No", ["n", "Quantity", "Total Spent"]].tolist() == [2, 7, 70.0]
    assert d.loc["Unknown", ["n", "Quantity", "Total Spent"]].tolist() == [2, 3, 30.0]


def test_discount_ratios(discounts):
    d = discount_totals(discounts).set_index("Discount Applied")
    assert d.loc["Yes", "units_per_txn"] == pytest.approx(8 / 3)
    assert d.loc["Yes", "spend_per_unit"] == pytest.approx(10.0)
    assert d.loc["Yes", "spend_per_txn"] == pytest.approx(80 / 3)


def test_discount_rows_are_ordered_yes_no_unknown(discounts):
    assert discount_totals(discounts)["Discount Applied"].tolist() == ["Yes", "No", "Unknown"]


def test_discount_totals_only_lists_groups_that_exist(discounts):
    only = discounts[discounts["Discount Applied"] != "Unknown"]
    assert discount_totals(only)["Discount Applied"].tolist() == ["Yes", "No"]


def test_discount_totals_add_up_to_the_whole(discounts):
    d = discount_totals(discounts)
    assert d["n"].sum() == len(discounts)
    assert d["Quantity"].sum() == discounts["Quantity"].sum()
    assert d["Total Spent"].sum() == discounts["Total Spent"].sum()


def test_discount_test_reports_no_effect_for_identical_groups():
    pytest.importorskip("scipy")
    df = pd.DataFrame({"Discount Applied": ["Yes"] * 3 + ["No"] * 3, "Total Spent": [10, 20, 30] * 2})
    r = discount_spend_test(df)
    assert r["mean_yes"] == r["mean_no"] == 20 and r["p_value"] == pytest.approx(1.0)


def test_discount_test_detects_a_real_gap_and_ignores_unknown():
    pytest.importorskip("scipy")
    df = pd.DataFrame({
        "Discount Applied": ["Yes"] * 5 + ["No"] * 5 + ["Unknown"] * 5,
        "Total Spent": [100, 101, 102, 103, 104, 10, 11, 12, 13, 14, 5000, 5001, 5002, 5003, 5004],
    })
    r = discount_spend_test(df)
    assert r["mean_yes"] == 102 and r["mean_no"] == 12 and r["p_value"] < 0.001
