"""Candidate models. All are standard scikit-learn estimators."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from . import config


def safe_log1p(X):
    """log(1+x) after clipping negatives to 0: tames very large spenders."""
    return np.log1p(np.clip(X, 0, None))


def make_model(name: str):
    if name == "logistic_regression":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                             FunctionTransformer(safe_log1p),
                             StandardScaler(),
                             LogisticRegression(C=1.0, max_iter=2000))
    if name == "random_forest":
        return make_pipeline(SimpleImputer(strategy="constant", fill_value=-1),
                             RandomForestClassifier(n_estimators=300, min_samples_leaf=20,
                                                    n_jobs=2, random_state=config.SEED))
    if name == "gradient_boosting":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                              max_leaf_nodes=15, l2_regularization=1.0,
                                              early_stopping=False, random_state=config.SEED)
    raise ValueError(name)


MODEL_NAMES = ["logistic_regression", "random_forest", "gradient_boosting"]


def baseline_scores(df) -> dict:
    """Simple rules a shop owner could use without any model."""
    rec = df["recency_days"].to_numpy(dtype=float)
    q = df["quarter_value"].to_numpy(dtype=float)
    return {
        # B1: contact whoever has been away the longest
        "B1_recency_rule": rec,
        # B2: contact valuable customers who have been away long (recency share x value)
        "B2_recency_x_value_rule": (rec / config.LOOKBACK_DAYS) * q,
    }
