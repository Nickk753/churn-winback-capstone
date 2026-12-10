"""Demo: produce the win-back contact list for a given date.

Usage:
    python -m src.score --cutoff 2011-09-01 --capacity 0.20
    python -m src.score --cutoff 2011-12-01 --capacity 0.10   # a date with no labels yet

Writes reports/demo_contact_list_<cutoff>.csv and prints a short summary.
If the 90 days after the cutoff are in the data, it also reports what actually happened.
"""
import argparse

import joblib
import numpy as np
import pandas as pd

from . import config
from .data import load_transactions
from .evaluate import campaign_value, top_k_mask
from .features import build_snapshot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default=config.TEST_CUTOFF, help="date of the campaign, YYYY-MM-DD")
    ap.add_argument("--capacity", type=float, default=config.CAPACITY_SHARE, help="share of active customers to contact")
    args = ap.parse_args()

    bundle = joblib.load(config.ROOT / "models" / "final_model.joblib")
    tx, _ = load_transactions()
    snap = build_snapshot(tx, args.cutoff)
    p = bundle["model"].predict_proba(snap[bundle["features"]])[:, 1]
    q = snap["quarter_value"].to_numpy()
    score = p * q if bundle["targeting"] == "risk_x_value" else p
    mask = top_k_mask(score, args.capacity)

    out = snap.loc[mask, ["CustomerID", "country", "recency_days", "frequency", "monetary"]].copy()
    out["churn_probability"] = p[mask].round(3)
    out["expected_quarter_value_gbp"] = q[mask].round(2)
    out["priority_score"] = score[mask].round(2)
    out = out.sort_values("priority_score", ascending=False)
    path = config.REPORTS / f"demo_contact_list_{args.cutoff}.csv"
    out.to_csv(path, index=False)

    print(f"Campaign date: {args.cutoff}")
    print(f"Active customers (bought in last 12 months): {len(snap):,}")
    print(f"Contact list: {mask.sum():,} customers ({args.capacity:.0%}) -> {path.relative_to(config.ROOT)}")
    print(f"Average predicted churn risk on the list: {p[mask].mean():.1%} (all active: {p.mean():.1%})")
    print("\nTop 5 customers to contact:")
    print(out.head(5).to_string(index=False))

    label_end = pd.Timestamp(args.cutoff) + pd.Timedelta(days=config.HORIZON_DAYS)
    if label_end <= tx["InvoiceDate"].max():
        y = snap["churn"].to_numpy()
        rec = top_k_mask(snap["recency_days"].to_numpy(dtype=float), args.capacity)
        print("\nWhat actually happened in the next 90 days (only possible for past dates):")
        print(f"  churners on our list: {y[mask].mean():.1%}  (all active customers: {y.mean():.1%})")
        print(f"  expected profit, model list:        £{campaign_value(y, q, mask):,.0f}")
        print(f"  expected profit, 'longest away' rule: £{campaign_value(y, q, rec):,.0f}")
    else:
        print("\n(The 90 days after this date are not in the data, so the outcome is unknown: "
              "this is how the shop would use it live.)")


if __name__ == "__main__":
    main()
