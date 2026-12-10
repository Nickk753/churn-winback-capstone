# Demo: make the voucher list for a given date.
#
# Run:  python -m src.demo --date 2011-09-01 --capacity 0.20
#       python -m src.demo --date 2011-12-01 --capacity 0.10
#
# Saves the list to reports/demo_contact_list_<date>.csv

import argparse

import joblib
import pandas as pd

from . import config
from .data import load_transactions
from .evaluate import campaign_profit, top_share
from .features import build_snapshot

parser = argparse.ArgumentParser()
parser.add_argument("--date", default=config.TEST_DATE, help="date of the campaign, YYYY-MM-DD")
parser.add_argument("--capacity", type=float, default=config.CAPACITY, help="share of customers to contact")
args = parser.parse_args()

saved = joblib.load(config.MODEL_FILE)          # created by: python -m src.run_experiments
customers = build_snapshot(load_transactions(), args.date)

prob = saved["model"].predict_proba(customers[saved["features"]])[:, 1]
value = customers["quarter_value"].to_numpy()
priority = prob * value                          # likely to leave x worth a lot
contacted = top_share(priority, args.capacity)

voucher_list = customers.loc[contacted, ["CustomerID", "country", "recency_days", "frequency", "monetary"]].copy()
voucher_list["churn_probability"] = prob[contacted].round(3)
voucher_list["expected_quarter_value_gbp"] = value[contacted].round(2)
voucher_list["priority_score"] = priority[contacted].round(2)
voucher_list = voucher_list.sort_values("priority_score", ascending=False)
path = config.ROOT / "reports" / f"demo_contact_list_{args.date}.csv"
voucher_list.to_csv(path, index=False)

print(f"Campaign date: {args.date}")
print(f"Active customers (bought in the last 12 months): {len(customers):,}")
print(f"Voucher list: {contacted.sum():,} customers ({args.capacity:.0%}), saved to reports/{path.name}")
print(f"Average churn risk on the list: {prob[contacted].mean():.1%} (all active customers: {prob.mean():.1%})")
print("\nTop 5 customers to contact:")
print(voucher_list.head(5).to_string(index=False))

# For dates in the past we can check what really happened in the next 90 days
last_day = load_transactions()["InvoiceDate"].max()
if pd.Timestamp(args.date) + pd.Timedelta(days=config.HORIZON_DAYS) <= last_day:
    churn = customers["churn"].to_numpy()
    longest_away = top_share(customers["recency_days"].to_numpy(dtype=float), args.capacity)
    print("\nWhat really happened in the next 90 days:")
    print(f"  customers on our list who left: {churn[contacted].mean():.1%} (all active customers: {churn.mean():.1%})")
    print(f"  expected profit, our list:            £{campaign_profit(churn, value, contacted):,.0f}")
    print(f"  expected profit, 'longest away' rule: £{campaign_profit(churn, value, longest_away):,.0f}")
else:
    print("\n(The 90 days after this date are not in the data, so we can't know the outcome yet.)")
