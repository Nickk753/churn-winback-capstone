"""Turn transactions into one row per (customer, cutoff date).

One row = one customer who bought at least once in the 365 days before the cutoff.
Features use ONLY data before the cutoff. The label uses ONLY the 90 days after it.
"""
import numpy as np
import pandas as pd

from . import config

FEATURES = [
    "recency_days",        # days since last purchase
    "frequency",           # number of purchase invoices in the last 12 months
    "monetary",            # net spend (purchases minus returns) in the last 12 months, GBP
    "avg_order_value",     # purchase spend / number of invoices
    "n_products",          # distinct products bought
    "tenure_days",         # days since first purchase seen in the data
    "orders_last_90",      # invoices in the last 90 days
    "spend_last_90",       # purchase spend in the last 90 days
    "spend_prev_90",       # purchase spend 90-180 days before the cutoff
    "mean_gap_days",       # average days between invoices (NaN if only one invoice)
    "overdue_ratio",       # recency / mean_gap: >1 means "later than usual"
    "return_rate",         # returned value / purchased value
    "is_uk",               # 1 if the customer is in the United Kingdom
]


def build_snapshot(tx: pd.DataFrame, cutoff: str) -> pd.DataFrame:
    c = pd.Timestamp(cutoff)
    start = c - pd.Timedelta(days=config.LOOKBACK_DAYS)
    end_label = c + pd.Timedelta(days=config.HORIZON_DAYS)

    before = tx[tx["InvoiceDate"] < c]
    window = before[before["InvoiceDate"] >= start]
    buys = window[~window["is_return"]]
    rets = window[window["is_return"]]

    inv = (buys.groupby(["CustomerID", "Invoice"])
               .agg(date=("InvoiceDate", "min"), value=("Revenue", "sum"))
               .reset_index().sort_values(["CustomerID", "date"]))
    g = inv.groupby("CustomerID")
    snap = pd.DataFrame({
        "last_buy": g["date"].max(),
        "frequency": g.size(),
        "buy_value": g["value"].sum(),
    })
    snap["recency_days"] = (c - snap["last_buy"]).dt.days
    snap["avg_order_value"] = snap["buy_value"] / snap["frequency"]

    returned = (-rets.groupby("CustomerID")["Revenue"].sum()).reindex(snap.index).fillna(0)
    snap["monetary"] = snap["buy_value"] - returned
    snap["return_rate"] = (returned / snap["buy_value"]).clip(0, 1)
    snap["n_products"] = buys.groupby("CustomerID")["StockCode"].nunique().reindex(snap.index)

    first_ever = before[~before["is_return"]].groupby("CustomerID")["InvoiceDate"].min()
    snap["tenure_days"] = (c - first_ever.reindex(snap.index)).dt.days

    d90 = c - pd.Timedelta(days=90)
    d180 = c - pd.Timedelta(days=180)
    last90 = inv[inv["date"] >= d90].groupby("CustomerID")
    prev90 = inv[(inv["date"] >= d180) & (inv["date"] < d90)].groupby("CustomerID")
    snap["orders_last_90"] = last90.size().reindex(snap.index).fillna(0)
    snap["spend_last_90"] = last90["value"].sum().reindex(snap.index).fillna(0)
    snap["spend_prev_90"] = prev90["value"].sum().reindex(snap.index).fillna(0)

    gaps = inv.groupby("CustomerID")["date"].apply(
        lambda s: s.diff().dt.days.mean() if len(s) > 1 else np.nan)
    snap["mean_gap_days"] = gaps.reindex(snap.index)
    snap["overdue_ratio"] = snap["recency_days"] / snap["mean_gap_days"].clip(lower=1)

    country = window.groupby("CustomerID")["Country"].agg(lambda s: s.mode().iat[0])
    snap["is_uk"] = (country.reindex(snap.index) == "United Kingdom").astype(int)
    snap["country"] = country.reindex(snap.index)

    # ---- label: did the customer buy again in the next 90 days? ----------------
    future = tx[(tx["InvoiceDate"] >= c) & (tx["InvoiceDate"] < end_label) & (~tx["is_return"])]
    returners = set(future["CustomerID"].unique())
    snap["churn"] = (~snap.index.isin(returners)).astype(int)

    # value used for the business decision: expected next-quarter revenue if retained
    snap["quarter_value"] = snap["monetary"].clip(lower=0) / 4.0
    snap["cutoff"] = cutoff
    snap = snap.reset_index().rename(columns={"index": "CustomerID"})
    return snap[["CustomerID", "cutoff", "country"] + FEATURES + ["quarter_value", "churn"]]


def build_panel(tx: pd.DataFrame, cutoffs: list[str]) -> pd.DataFrame:
    return pd.concat([build_snapshot(tx, c) for c in cutoffs], ignore_index=True)
