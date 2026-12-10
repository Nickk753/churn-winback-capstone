# Step 1: load the raw Excel file and clean it.

import json

import pandas as pd

from . import config

# Codes that are fees (postage, bank charges, manual corrections), not real products
NOT_PRODUCTS = ["POST", "DOT", "M", "D", "C2", "CRUK", "BANK CHARGES", "AMAZONFEE",
                "ADJUST", "ADJUST2", "B", "S", "PADS", "TEST001", "TEST002",
                "gift_0001_10", "gift_0001_20", "gift_0001_30", "gift_0001_40", "gift_0001_50"]


def clean(raw):
    """Remove rows we cannot use and keep a count of what was removed."""
    log = {"raw_rows": len(raw)}

    df = raw.drop_duplicates()
    log["after_dropping_exact_duplicates"] = len(df)

    df = df.dropna(subset=["Customer ID"])          # we can't follow a customer without an ID
    log["after_dropping_missing_customer_id"] = len(df)

    df = df[~df["StockCode"].astype(str).str.strip().isin(NOT_PRODUCTS)]
    log["after_dropping_fee_codes"] = len(df)

    df = df[(df["Price"] > 0) & (df["Quantity"] != 0)]
    log["after_dropping_zero_price_or_qty"] = len(df)

    df = pd.DataFrame({
        "Invoice": df["Invoice"].astype(str),
        "StockCode": df["StockCode"].astype(str).str.strip(),
        "InvoiceDate": pd.to_datetime(df["InvoiceDate"]),
        "CustomerID": df["Customer ID"].astype(int),
        "Country": df["Country"],
        "Quantity": df["Quantity"],
        "Price": df["Price"],
        "Revenue": df["Quantity"] * df["Price"],                      # negative for returns
        "is_return": df["Invoice"].astype(str).str.startswith("C"),   # invoices starting with C are returns
    })
    log["final_rows"] = len(df)
    log["customers"] = int(df["CustomerID"].nunique())
    log["date_min"] = str(df["InvoiceDate"].min())
    log["date_max"] = str(df["InvoiceDate"].max())
    return df, log


def load_transactions():
    """Return the clean data. The first run reads the Excel file (slow) and saves a clean copy."""
    if not config.CLEAN_FILE.exists():
        if not config.RAW_FILE.exists():
            raise FileNotFoundError("Data missing. Run: python get_data.py")
        sheets = pd.read_excel(config.RAW_FILE, sheet_name=None, dtype={"Invoice": str, "StockCode": str})
        raw = pd.concat(sheets.values(), ignore_index=True)   # the file has one sheet per year
        df, log = clean(raw)
        config.CLEAN_FILE.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(config.CLEAN_FILE, index=False)
        config.TABLES.mkdir(parents=True, exist_ok=True)
        with open(config.TABLES / "cleaning_log.json", "w") as f:
            json.dump(log, f, indent=2)

    # always read the saved copy, so the first run and later runs give exactly the same numbers
    return pd.read_csv(config.CLEAN_FILE, parse_dates=["InvoiceDate"], dtype={"Invoice": str, "StockCode": str})
