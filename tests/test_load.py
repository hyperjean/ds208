import pandas as pd
import pytest
from sample_data import COLUMNS, make_raw

from src.pipeline import CSV_NAME, clean_with_report, find_data, load


@pytest.fixture
def raw_sample():
    return make_raw()


@pytest.fixture
def sample_csv(tmp_path, raw_sample):
    path = tmp_path / CSV_NAME
    raw_sample.to_csv(path, index=False)
    return path


def test_load_reads_the_csv_with_pandas(sample_csv):
    raw = load(sample_csv)
    assert isinstance(raw, pd.DataFrame)
    assert raw.shape == (11, 11)
    assert list(raw.columns) == COLUMNS


def test_load_keeps_the_file_exactly_as_delivered(sample_csv):
    raw = load(sample_csv)
    assert raw.loc[8, "Category"] == "  Patisserie "          # whitespace untouched
    assert raw["Price Per Unit"].isna().sum() == 4            # gaps untouched
    assert raw["Transaction ID"].duplicated().sum() == 0      # the padded duplicate is still there


def test_load_accepts_str_and_path(sample_csv):
    assert load(str(sample_csv)).equals(load(sample_csv))


def test_load_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load(tmp_path / "nope.csv")


def test_find_data_returns_the_explicit_path_unchanged(tmp_path):
    assert find_data(tmp_path / "x.csv") == tmp_path / "x.csv"


def test_find_data_default_is_the_dataset_file_name():
    assert find_data().name == CSV_NAME


def test_cleaning_never_mutates_the_raw_frame(raw_sample):
    before = raw_sample.copy(deep=True)
    clean_with_report(raw_sample)
    pd.testing.assert_frame_equal(raw_sample, before)
