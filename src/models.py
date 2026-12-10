# Step 3: the simple rules (baselines) and the three machine-learning models we compare.

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from . import config

MODEL_NAMES = ["logistic_regression", "random_forest", "gradient_boosting"]


def log_transform(X):
    # spending is very skewed (a few customers spend 100x more), log makes it easier for a linear model
    return np.log1p(np.clip(X, 0, None))


def make_model(name):
    if name == "logistic_regression":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),  # fill empty values
                             FunctionTransformer(log_transform),
                             StandardScaler(),
                             LogisticRegression(C=1.0, max_iter=2000))
    if name == "random_forest":
        return make_pipeline(SimpleImputer(strategy="constant", fill_value=-1),
                             RandomForestClassifier(n_estimators=300, min_samples_leaf=20,
                                                    n_jobs=2, random_state=config.SEED))
    if name == "gradient_boosting":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                              l2_regularization=1.0, early_stopping=False,
                                              random_state=config.SEED)
    raise ValueError(name)


def baseline_scores(df):
    """Simple rules a shop owner could use without any model. Higher score = contact first."""
    days_away = df["recency_days"].to_numpy(dtype=float)
    value = df["quarter_value"].to_numpy(dtype=float)
    return {
        "B1_recency_rule": days_away,                                         # longest time away first
        "B2_recency_x_value_rule": days_away / config.LOOKBACK_DAYS * value,  # away long AND valuable
    }
