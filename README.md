# Who should get the win-back voucher?

Capstone project, AI & Machine Learning for Business, IE NYC, Fall 2026
Team MINOSE: Miguel Eugene del Olmo, Nicolae Jumbei, Jose Vila Rouco

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nickk753/churn-winback-capstone/blob/main/notebooks/walkthrough.ipynb) ← the whole project step by step, with tables and charts

## The problem
A small online shop loses customers who quietly stop buying. The owner can send a "come back" voucher to only **20% of customers**.
**Which customers should get it?**

## Our answer
We predict how likely each customer is to stop buying in the next 90 days, and multiply that by how much they usually spend:

```
priority = chance of leaving x expected spend next quarter
```

The top 20% by priority get the voucher.

## Results (test month: September 2011, 4,324 customers, 865 vouchers)

| Who gets the voucher | Expected profit |
|---|---:|
| Random 20% | £3,236 |
| Simple rule: longest time since last order | £1,889 |
| Simple rule: time away x spend | £9,131 |
| **Our model (random forest, chance of leaving x spend)** | **£10,700** |

![Profit by targeting method](reports/figures/headline_test.png)

What we learned:
1. **Who you target matters more than the algorithm.** Picking only the customers most likely to leave makes almost no money, because they are small one-time buyers.
2. **The model beats the best simple rule by 17% on the test month**, but before seeing results we said it had to win by 10% on the validation month too, and it won by only 9.4%. So we recommend **testing it in a small pilot before replacing the rule.**
3. **Use a fixed voucher (for example £5 to £10), not a % discount.** A % discount given to good customers who would have stayed anyway loses money.

![Profit by budget size](reports/figures/capacity_curve_test.png)

**See the full story with tables and charts in [`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb).**

## The data
[Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) from the UCI Machine Learning Repository: every purchase of a real UK online gift shop from Dec 2009 to Dec 2011 (about 1 million rows, 5,875 customers after cleaning). License: CC BY 4.0, free to use with credit. Customers only appear as ID numbers.

## How to run it

### Option A: Google Colab (easiest, nothing to install)
Open a new notebook at colab.research.google.com, paste this into one cell and press Run:

```
%cd /content
!rm -rf churn-winback-capstone
!git clone https://github.com/Nickk753/churn-winback-capstone
%cd churn-winback-capstone
!pip install -q -r requirements.txt
!python get_data.py
!python -m src.run_experiments
!python -m src.demo --date 2011-09-01 --capacity 0.20
```
Colab may print a red pip warning about `google-colab` or `numba` versions: it does not affect this project.

### Option B: your own computer (Terminal)
You need Python 3.11 or newer.

```bash
git clone https://github.com/Nickk753/churn-winback-capstone
cd churn-winback-capstone
pip install -r requirements.txt
python get_data.py                 # downloads the data (45 MB)
python -m src.run_experiments      # trains and tests everything, 1-2 minutes
python -m src.demo --date 2011-09-01 --capacity 0.20
```

The last command prints the voucher list and how much profit it would have made. You should see **£10,700**.

If `get_data.py` can't download, get the zip from the UCI link above and put `online_retail_II.xlsx` in `data/raw/`.

## Step-by-step notebook
**`notebooks/walkthrough.ipynb`** explains the whole project one step at a time, with the outputs already shown.
Open it in Colab with the button at the top, or this link: https://colab.research.google.com/github/Nickk753/churn-winback-capstone/blob/main/notebooks/walkthrough.ipynb, then Runtime → Run all.

## Files
| File | What it does |
|---|---|
| `get_data.py` | downloads the dataset |
| `src/config.py` | all settings and assumptions (dates, 20% budget, costs) |
| `src/data.py` | step 1: cleans the raw data |
| `src/features.py` | step 2: turns purchases into one row per customer + the churn label |
| `src/models.py` | step 3: the simple rules and the 3 models (logistic regression, random forest, gradient boosting) |
| `src/evaluate.py` | step 4: measures profit of the voucher campaign |
| `src/run_experiments.py` | runs everything and saves the results |
| `src/demo.py` | makes the voucher list for any date |
| `reports/tables/` | all result tables |
| `reports/figures/` | all charts |
| `AI_USE.md` | how we used AI and how we checked it |
| `CONTRIBUTIONS.md` | what each team member did |

## Limitations
- One shop, 2009 to 2011, with many wholesale buyers.
- The voucher save rate (20%), margin (35%) and cost (£3) are assumptions; only a real pilot can measure them.
- Before Christmas the model predicts too much churn: use it to rank customers, not as an exact probability.
- Customers without an ID (23% of rows) can't be tracked.
