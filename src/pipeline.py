import numpy as np
import pandas as pd

ID_PATTERNS = {
    "Transaction ID": r"^TXN_\d{7}$",
    "Customer ID": r"^CUST_\d{2}$",
    "Item": r"^Item_\d+_[A-Z]+$",
}
P, Q, T = "Price Per Unit", "Quantity", "Total Spent"

def clean_strings(df):
    df = df.copy()
    for col in df.select_dtypes(include=["object", "string"]).columns:
        if col == "Discount Applied":
            continue
        df[col] = df[col].astype("string").str.strip()
    return df

def fix_types(df):
    df = df.copy()
    df["Transaction Date"] = pd.to_datetime(df["Transaction Date"], errors="coerce")
    for c in (P, Q, T):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    s = df["Discount Applied"].astype("string").str.strip().str.lower()
    df["Discount Applied"] = s.map({"true": "Yes", "false": "No"}).fillna("Unknown")
    return df

def impute_price_qty_total(df):
    df = df.copy()
    m = df[P].isna() & df[Q].notna() & df[T].notna() & (df[Q] != 0)
    df.loc[m, P] = (df.loc[m, T] / df.loc[m, Q]).round(2)
    m = df[Q].isna() & df[P].notna() & df[T].notna() & (df[P] != 0)
    df.loc[m, Q] = (df.loc[m, T] / df.loc[m, P]).round(0)
    m = df[T].isna() & df[P].notna() & df[Q].notna()
    df.loc[m, T] = (df.loc[m, P] * df.loc[m, Q]).round(2)
    return df

def recover_items(df):
    known = df.dropna(subset=["Item", P])
    lookup = known.groupby(["Category", P])["Item"].agg(lambda s: s.mode()[0]).reset_index()
    df = df.merge(lookup.rename(columns={"Item": "Item_lookup"}), on=["Category", P], how="left")
    df["Item"] = df["Item"].fillna(df["Item_lookup"])
    return df.drop(columns="Item_lookup")

def clean_pipeline(df):
    df = clean_strings(df)
    df = df.drop_duplicates(subset="Transaction ID")
    df = fix_types(df)
    df = impute_price_qty_total(df)
    df = recover_items(df)
    not_derivable = df[[P, Q, T]].isna().any(axis=1)
    df = df[~not_derivable].reset_index(drop=True)
    df["Year"] = df["Transaction Date"].dt.year
    df["Month"] = df["Transaction Date"].dt.to_period("M").dt.to_timestamp()
    df["Weekday"] = df["Transaction Date"].dt.day_name()
    return df
