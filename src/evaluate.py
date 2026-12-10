"""Decision metrics: who gets the win-back offer, and what it is worth."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from . import config


def top_k_mask(score: np.ndarray, share: float) -> np.ndarray:
    """True for the top `share` of rows by score (ties broken by position, deterministic)."""
    k = int(round(share * len(score)))
    order = np.argsort(-score, kind="stable")
    mask = np.zeros(len(score), dtype=bool)
    mask[order[:k]] = True
    return mask


def campaign_value(y, q, mask, save_rate=None, margin=None, cost=None) -> float:
    """Expected profit (GBP) of sending offers to the rows in `mask`.

    profit = save_rate * margin * sum(next-quarter value of contacted true churners)
             - cost_per_contact * number contacted
    """
    s = config.SAVE_RATE if save_rate is None else save_rate
    m = config.GROSS_MARGIN if margin is None else margin
    c = config.COST_PER_CONTACT if cost is None else cost
    y, q = np.asarray(y), np.asarray(q)
    return float(s * m * (y[mask] * q[mask]).sum() - c * mask.sum())


def decision_metrics(df: pd.DataFrame, score, share=None, prob=None) -> dict:
    share = config.CAPACITY_SHARE if share is None else share
    y, q = df["churn"].to_numpy(), df["quarter_value"].to_numpy()
    mask = top_k_mask(np.asarray(score), share)
    out = {
        "contacted": int(mask.sum()),
        "campaign_value_gbp": round(campaign_value(y, q, mask), 2),
        "churn_value_captured_share": round(float((y[mask] * q[mask]).sum() / max((y * q).sum(), 1e-9)), 4),
        "precision_at_k": round(float(y[mask].mean()), 4),
        "recall_at_k": round(float(y[mask].sum() / max(y.sum(), 1)), 4),
    }
    if prob is not None:
        p = np.asarray(prob)
        out.update({
            "roc_auc": round(roc_auc_score(y, p), 4),
            "pr_auc": round(average_precision_score(y, p), 4),
            "brier": round(brier_score_loss(y, p), 4),
        })
    return out


def bootstrap_value_difference(df, score_a, score_b, n=None, seed=None, share=None) -> dict:
    """Bootstrap the campaign-value difference A - B by resampling customers."""
    n = config.N_BOOTSTRAP if n is None else n
    share = config.CAPACITY_SHARE if share is None else share
    rng = np.random.default_rng(config.SEED if seed is None else seed)
    y, q = df["churn"].to_numpy(), df["quarter_value"].to_numpy()
    a, b = np.asarray(score_a), np.asarray(score_b)
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        va = campaign_value(y[idx], q[idx], top_k_mask(a[idx], share))
        vb = campaign_value(y[idx], q[idx], top_k_mask(b[idx], share))
        diffs.append(va - vb)
    diffs = np.array(diffs)
    return {"mean_diff_gbp": round(float(diffs.mean()), 2),
            "ci95_low": round(float(np.percentile(diffs, 2.5)), 2),
            "ci95_high": round(float(np.percentile(diffs, 97.5)), 2),
            "share_of_resamples_A_better": round(float((diffs > 0).mean()), 4)}
