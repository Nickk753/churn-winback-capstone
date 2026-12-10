"""Generate notebooks/walkthrough.ipynb (then execute it with nbconvert)."""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Walkthrough: who should get the win-back voucher?

This notebook runs the project **step by step** so you can see what the model does.
Every cell uses the same code as the scripts in `src/`, so the numbers match the PDF.

**Run in Google Colab:** File → Open notebook → GitHub tab → `Nickk753/churn-winback-capstone` → `notebooks/walkthrough.ipynb`, then Runtime → Run all.
The first cell downloads the code and the data by itself (about 2 minutes).
""")
code("""
# Setup: works locally (inside the repo) and in Colab (clones the repo first)
import os, subprocess, sys
if os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")
if not os.path.exists("src"):
    subprocess.run(["git", "clone", "-q", "https://github.com/Nickk753/churn-winback-capstone"], check=True)
    os.chdir("churn-winback-capstone")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)
if not os.path.exists("data/raw/online_retail_II.xlsx"):
    subprocess.run([sys.executable, "scripts/get_data.py"], check=True)
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, pandas as pd
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 20)
from src import config
from src.data import load_transactions
from src.features import FEATURES, build_snapshot, build_panel
from src.models import make_model, baseline_scores
from src.evaluate import top_k_mask, campaign_value
print("ready, working in", os.getcwd())
""")

md("""
## Step 1. The raw material: every purchase line
One row = one product on one invoice. Invoices starting with **C** are returns.
We removed duplicates, rows with no customer ID, and fee lines such as postage (see `src/data.py`).
""")
code("""
tx, _ = load_transactions()
print(f"{len(tx):,} clean rows | {tx.CustomerID.nunique():,} customers | {tx.InvoiceDate.min():%d %b %Y} to {tx.InvoiceDate.max():%d %b %Y}")
tx.head()
""")

md("""
## Step 2. Turn purchases into one row per customer (a "snapshot")
Pick a date (the **cutoff**). For every customer who bought in the 365 days before it, compute 13 **features** from the past only.
Then look 90 days **forward**: no purchase → `churn = 1`. The model never sees the future when it predicts.
""")
code("""
snap = build_snapshot(tx, "2011-06-01")
print(f"{len(snap):,} active customers on 1 Jun 2011, churn rate {snap.churn.mean():.1%}")
snap[["CustomerID"] + FEATURES + ["quarter_value", "churn"]].head()
""")
md("One customer, read as a story:")
code("""
c = snap.sort_values("monetary", ascending=False).iloc[50]
print(f"Customer {int(c.CustomerID)} ({c.country}) on 1 Jun 2011:")
print(f"  last order {c.recency_days:.0f} days ago, {c.frequency:.0f} orders in 12 months, net spend £{c.monetary:,.0f}")
print(f"  usually orders every {c.mean_gap_days:.0f} days -> overdue ratio {c.overdue_ratio:.2f}")
print(f"  expected spend next quarter if they stay: £{c.quarter_value:,.0f}")
print(f"  what really happened in the next 90 days: {'did NOT buy (churn=1)' if c.churn else 'bought again (churn=0)'}")
""")

md("""
## Step 3. Training data = several past snapshots stacked together
For model selection we train on Dec 2010 to Mar 2011 and **validate** on Jun 2011.
The last training label window ends on 30 May 2011, before the validation date, so there is no leakage.
""")
code("""
train = build_panel(tx, config.TRAIN_CUTOFFS_FOR_VALIDATION)
val = snap
print(f"training rows: {len(train):,} (cutoffs {config.TRAIN_CUTOFFS_FOR_VALIDATION})")
print(f"validation rows: {len(val):,} (cutoff {config.VALIDATION_CUTOFF})")
""")

md("""
## Step 4. Train the random forest
300 decision trees. Each tree learns yes/no questions from a random sample of rows; the forest **averages their votes** into a churn probability.
""")
code("""
from sklearn.metrics import roc_auc_score
model = make_model("random_forest")
model.fit(train[FEATURES], train["churn"])
p = model.predict_proba(val[FEATURES])[:, 1]
print(f"ROC-AUC on validation: {roc_auc_score(val.churn, p):.3f}  (0.5 = coin flip, 1.0 = perfect)")
""")

md("### Look inside one of the 300 trees (first 3 levels)")
code("""
from sklearn.tree import export_text
one_tree = model[-1].estimators_[0]
print(export_text(one_tree, feature_names=FEATURES, max_depth=3, decimals=0))
""")
md("""
Read it top-down: each line is a yes/no question on one feature; `class: 1` at the bottom means "this branch mostly churns".
The forest's probability is the average over all 300 trees.
""")

md("## Step 5. From probability to priority (the decision)")
code("""
val = val.assign(p_churn=p, priority=p * val.quarter_value)
example = pd.concat([val.sort_values("priority", ascending=False).head(3), val.sort_values("p_churn", ascending=False).head(3)])
example[["CustomerID", "recency_days", "frequency", "monetary", "p_churn", "quarter_value", "priority"]].round(2)
""")
md("""
The **bottom three** rows are the customers the model is *most sure* will leave, but they are worth very little.
The **top three** are less certain to leave but worth a lot, so they get the voucher first. This is the key idea of the project.
""")

md("## Step 6. Compare with the simple rules: profit of contacting the top 20%")
code("""
y, q = val.churn.to_numpy(), val.quarter_value.to_numpy()
rules = baseline_scores(val)
options = {
    "B1 rule: longest time away": rules["B1_recency_rule"],
    "B2 rule: time away x value": rules["B2_recency_x_value_rule"],
    "Model, risk only": p,
    "Model, risk x value": p * q,
}
rows = []
for name, score in options.items():
    m = top_k_mask(score, 0.20)
    rows.append({"targeting": name, "contacted": int(m.sum()),
                 "really churned": f"{y[m].mean():.0%}",
                 "avg value of contacted": f"£{q[m].mean():,.0f}",
                 "expected profit": f"£{campaign_value(y, q, m):,.0f}"})
pd.DataFrame(rows)
""")
md("""
"Model, risk only" has the **highest share of real churners** but almost **no profit**: it contacts tiny customers.
"Model, risk × value" makes the most money. On validation it beats the B2 rule by about 9%, just under the 10% bar we set in advance (see `src/config.py`).
""")

md("## Step 7. Which features does the model rely on?")
code("""
imp = pd.read_csv("reports/tables/permutation_importance_validation.csv")
imp
""")
md("Shuffle one feature and see how much worse the model gets. Spend, tenure, frequency and recency matter most, but no single feature dominates. This is prediction, not cause.")

md("""
## Step 8. The final exam: the test month (Sep 2011), used once
The full pipeline (`python -m src.run_experiments`) retrains on Dec 2010 to Jun 2011 and evaluates once on 1 Sep 2011.
""")
code("""
import json
sel = json.load(open("reports/tables/selection_and_contract.json"))
{k: sel[k] for k in ["selected_system", "selected_targeting", "relative_gain_on_validation",
                     "test_value_selected_gbp", "test_value_best_baseline_gbp", "relative_gain_on_test",
                     "bootstrap_test_difference", "contract_verdict"]}
""")

md("""
## Questions to be ready for (Dec 14)
1. **Why a random forest?** All three models were within about £90 of each other on validation; the forest was highest. The targeting rule matters more than the model.
2. **Why profit, not accuracy?** The most "accurate" targeting (risk only) loses money. The owner's decision is about money.
3. **How do you know there is no leakage?** Features use only data before the cutoff; labels only the 90 days after; training labels end before validation/test dates.
4. **Why not accept your own model?** It missed the 10% bar on validation (9.4%). Moving the bar after seeing results would defeat the point of a contract.
5. **What is the biggest risk?** The voucher design: a % discount to loyal customers who would have stayed wipes out the profit (`R5_offer_design_subsidy_test.csv`).
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parents[1] / "notebooks" / "walkthrough.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("wrote", out)
