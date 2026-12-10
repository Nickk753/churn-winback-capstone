# All the settings and assumptions of the project, in one place.

from pathlib import Path

ROOT = Path(__file__).parent.parent
RAW_FILE = ROOT / "data" / "raw" / "online_retail_II.xlsx"
CLEAN_FILE = ROOT / "data" / "interim" / "transactions_clean.csv.gz"
TABLES = ROOT / "reports" / "tables"
FIGURES = ROOT / "reports" / "figures"
MODEL_FILE = ROOT / "models" / "final_model.joblib"

SEED = 42

# How we define churn
LOOKBACK_DAYS = 365   # we describe each customer using their last 12 months
HORIZON_DAYS = 90     # churn = no purchase in the next 90 days

# Dates where we take a "snapshot" of all customers.
# The data starts on 2009-12-01, so the first snapshot with a full year of history is 2010-12-01.
TRAIN_DATES_FOR_VALIDATION = ["2010-12-01", "2011-01-01", "2011-02-01", "2011-03-01"]
VALIDATION_DATE = "2011-06-01"     # used to choose the model
TRAIN_DATES_FOR_TEST = TRAIN_DATES_FOR_VALIDATION + ["2011-04-01", "2011-05-01", "2011-06-01"]
TEST_DATE = "2011-09-01"           # used only once, at the end

# Business assumptions for the voucher campaign
CAPACITY = 0.20          # the shop can send vouchers to 20% of active customers
SAVE_RATE = 0.20         # 20% of contacted customers who would leave come back thanks to the voucher
MARGIN = 0.35            # profit margin on the money they spend after coming back
COST_PER_CONTACT = 3.0   # GBP per voucher sent

# Our "contract": the model must beat the best simple rule by at least 10% on the validation month
MIN_GAIN = 0.10
N_BOOTSTRAP = 1000
