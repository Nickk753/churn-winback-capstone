# Step 2: turn purchases into one row per customer at a given date (a "snapshot").
#
# For a date like 2011-06-01 we take every customer who bought in the year before it.
# Features (what we know about them) only use data BEFORE the date.
# The label (did they churn?) only uses the 90 days AFTER the date.

import numpy as np
import pandas as pd

from . import config

FEATURES = [
    "recency_days",       # days since last purchase
    "frequency",          # number of orders in the last 12 months
    "monetary",           # money spent in the last 12 months, minus returns (GBP)
    "avg_order_value",    # average money per order
    "n_products",         # number of different products bought
    "tenure_days",        # days since their very first purchase
    "orders_last_90",     # orders in the last 90 days
    "spend_last_90",      # money spent in the last 90 days
    "spend_prev_90",      # money spent 90 to 180 days ago
    "mean_gap_days",      # average days between orders (empty if only 1 order)
    "overdue_ratio",      # recency / usual gap. Above 1 = "later than usual"
    "return_rate",        # share of the money that was returned
    "is_uk",              # 1 if the customer is in the UK
]


def build_snapshot(tx, date):
    date = pd.Timestamp(date)
    start = date - pd.Timedelta(days=config.LOOKBACK_DAYS)
    end = date + pd.Timedelta(days=config.HORIZON_DAYS)

    history = tx[tx["InvoiceDate"] < date]                 # everything before the date
    last_year = history[history["InvoiceDate"] >= start]   # the 12 months before the date
    purchases = last_year[~last_year["is_return"]]
    returns = last_year[last_year["is_return"]]

    # one row per order: when it happened and how much it was worth
    orders = (purchases.groupby(["CustomerID", "Invoice"])
              .agg(date=("InvoiceDate", "min"), value=("Revenue", "sum"))
              .reset_index()
              .sort_values(["CustomerID", "date"]))
    by_customer = orders.groupby("CustomerID")

    s = pd.DataFrame()
    s["last_order"] = by_customer["date"].max()
    s["frequency"] = by_customer.size()
    s["spent"] = by_customer["value"].sum()
    s["recency_days"] = (date - s["last_order"]).dt.days
    s["avg_order_value"] = s["spent"] / s["frequency"]

    returned = -returns.groupby("CustomerID")["Revenue"].sum()
    returned = returned.reindex(s.index).fillna(0)
    s["monetary"] = s["spent"] - returned
    s["return_rate"] = (returned / s["spent"]).clip(0, 1)
    s["n_products"] = purchases.groupby("CustomerID")["StockCode"].nunique()

    first_purchase = history[~history["is_return"]].groupby("CustomerID")["InvoiceDate"].min()
    s["tenure_days"] = (date - first_purchase.reindex(s.index)).dt.days

    days_90 = date - pd.Timedelta(days=90)
    days_180 = date - pd.Timedelta(days=180)
    recent = orders[orders["date"] >= days_90].groupby("CustomerID")
    before = orders[(orders["date"] >= days_180) & (orders["date"] < days_90)].groupby("CustomerID")
    s["orders_last_90"] = recent.size().reindex(s.index).fillna(0)
    s["spend_last_90"] = recent["value"].sum().reindex(s.index).fillna(0)
    s["spend_prev_90"] = before["value"].sum().reindex(s.index).fillna(0)

    def average_gap(dates):
        if len(dates) < 2:
            return np.nan
        return dates.diff().dt.days.mean()

    s["mean_gap_days"] = by_customer["date"].apply(average_gap)
    s["overdue_ratio"] = s["recency_days"] / s["mean_gap_days"].clip(lower=1)

    country = last_year.groupby("CustomerID")["Country"].agg(lambda c: c.mode().iat[0])
    s["country"] = country.reindex(s.index)
    s["is_uk"] = (s["country"] == "United Kingdom").astype(int)

    # LABEL: churn = 1 if the customer made no purchase in the 90 days after the date
    future = tx[(tx["InvoiceDate"] >= date) & (tx["InvoiceDate"] < end) & (~tx["is_return"])]
    s["churn"] = (~s.index.isin(future["CustomerID"].unique())).astype(int)

    # What the customer is worth to the shop: expected spend next quarter if they stay
    s["quarter_value"] = s["monetary"].clip(lower=0) / 4

    s["cutoff"] = str(date.date())
    s = s.reset_index()
    return s[["CustomerID", "cutoff", "country"] + FEATURES + ["quarter_value", "churn"]]


def build_many_snapshots(tx, dates):
    return pd.concat([build_snapshot(tx, d) for d in dates], ignore_index=True)
