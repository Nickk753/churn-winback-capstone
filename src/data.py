"""Load and clean the UCI Online Retail II transactions."""
import json

import pandas as pd

from . import config

# Stock codes that are fees/adjustments, not products.
NON_PRODUCT_CODES = {"POST", "DOT", "M", "D", "C2", "CRUK", "BANK CHARGES", "AMAZONFEE",
                     "ADJUST", "ADJUST2", "B", "S", "PADS", "TEST001", "TEST002", "gift_0001_10",
                     "gift_0001_20", "gift_0001_30", "gift_0001_40", "gift_0001_50"}


def _read_raw() -> pd.DataFrame:
    if not config.RAW_XLSX.exists():
        raise FileNotFoundError(
            f"Missing {config.RAW_XLSX}. Download the dataset first: see data/README.md")
    sheets = pd.read_excel(config.RAW_XLSX, sheet_name=None,
                           dtype={"Invoice": str, "StockCode": str})
    return pd.concat(sheets.values(), ignore_index=True)


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return clean line-level transactions plus a log of what was removed."""
    log = {"raw_rows": len(raw)}
    df = raw.drop_duplicates().copy()
    log["after_dropping_exact_duplicates"] = len(df)
    df = df.dropna(subset=["Customer ID"])
    log["after_dropping_missing_customer_id"] = len(df)
    df["StockCode"] = df["StockCode"].astype(str).str.strip()
    df = df[~df["StockCode"].isin(NON_PRODUCT_CODES)]
    log["after_dropping_fee_codes"] = len(df)
    df["Invoice"] = df["Invoice"].astype(str)
    df["is_return"] = df["Invoice"].str.startswith("C")
    df = df[(df["Price"] > 0) & (df["Quantity"] != 0)]
    log["after_dropping_zero_price_or_qty"] = len(df)
    df["CustomerID"] = df["Customer ID"].astype(int)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["Revenue"] = df["Quantity"] * df["Price"]   # negative for returns
    df = df[["Invoice", "StockCode", "InvoiceDate", "CustomerID", "Country",
             "Quantity", "Price", "Revenue", "is_return"]]
    log["final_rows"] = len(df)
    log["customers"] = int(df["CustomerID"].nunique())
    log["date_min"] = str(df["InvoiceDate"].min())
    log["date_max"] = str(df["InvoiceDate"].max())
    return df, log


def load_transactions() -> tuple[pd.DataFrame, dict]:
    """Read the cached clean file if present, otherwise build it from the raw Excel."""
    if config.CACHE_CSV.exists():
        df = pd.read_csv(config.CACHE_CSV, parse_dates=["InvoiceDate"],
                         dtype={"Invoice": str, "StockCode": str})
        return df, {}
    df, log = clean(_read_raw())
    config.CACHE_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.CACHE_CSV, index=False)
    config.TABLES.mkdir(parents=True, exist_ok=True)
    with open(config.TABLES / "cleaning_log.json", "w") as f:
        json.dump(log, f, indent=2)
    return df, log
