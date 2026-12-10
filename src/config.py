"""Single place for every assumption used in the project.

Change a number here and re-run `python -m src.run_experiments` to see its effect.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_XLSX = ROOT / "data" / "raw" / "online_retail_II.xlsx"
CACHE_CSV = ROOT / "data" / "interim" / "transactions_clean.csv.gz"
REPORTS = ROOT / "reports"
TABLES = REPORTS / "tables"
FIGURES = REPORTS / "figures"

SEED = 42

# ---- Problem framing -------------------------------------------------------
LOOKBACK_DAYS = 365   # features use the 12 months before the cutoff date
HORIZON_DAYS = 90     # churn = no purchase in the 90 days after the cutoff

# Monthly snapshot dates (cutoffs). Each one needs a full 365-day lookback
# (data starts 2009-12-01) and a full 90-day label window.
TRAIN_CUTOFFS_FOR_VALIDATION = ["2010-12-01", "2011-01-01", "2011-02-01", "2011-03-01"]
VALIDATION_CUTOFF = "2011-06-01"
TRAIN_CUTOFFS_FOR_TEST = TRAIN_CUTOFFS_FOR_VALIDATION + ["2011-04-01", "2011-05-01", "2011-06-01"]
TEST_CUTOFF = "2011-09-01"    # touched once, after the model was chosen

# ---- Decision / campaign economics (assumptions, see sensitivity analysis) --
CAPACITY_SHARE = 0.20       # the shop can send win-back offers to 20% of active customers
SAVE_RATE = 0.20            # share of contacted true churners who come back because of the offer
GROSS_MARGIN = 0.35         # margin kept on recovered revenue, after the discount
COST_PER_CONTACT = 3.00     # GBP per offer sent (voucher handling, email/print)
# Recovered revenue for a saved customer = one quarter of their trailing-12-month net spend.

# ---- Evaluation contract ---------------------------------------------------
MIN_RELATIVE_GAIN = 0.10    # model must beat the best baseline by >= 10% on validation value
N_BOOTSTRAP = 1000
