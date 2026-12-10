# Step 4: how we measure success. Not accuracy, but the PROFIT of the voucher campaign.

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from . import config


def top_share(score, share):
    """True for the customers with the highest score (the top 20% by default)."""
    k = round(share * len(score))
    best_first = np.argsort(-np.asarray(score), kind="stable")
    chosen = np.zeros(len(score), dtype=bool)
    chosen[best_first[:k]] = True
    return chosen


def campaign_profit(churn, value, contacted, save_rate=None, cost=None):
    """
    Profit = money won back from customers who would have left, minus the cost of the vouchers.
           = save rate x margin x (next-quarter value of contacted churners) - cost x contacts
    """
    save_rate = config.SAVE_RATE if save_rate is None else save_rate
    cost = config.COST_PER_CONTACT if cost is None else cost
    churn, value = np.asarray(churn), np.asarray(value)
    won_back = save_rate * config.MARGIN * (churn[contacted] * value[contacted]).sum()
    return float(won_back - cost * contacted.sum())


def evaluate(df, score, prob=None, share=None):
    """All the numbers we report for one way of choosing customers."""
    share = config.CAPACITY if share is None else share
    churn, value = df["churn"].to_numpy(), df["quarter_value"].to_numpy()
    contacted = top_share(score, share)
    result = {
        "contacted": int(contacted.sum()),
        "campaign_value_gbp": round(campaign_profit(churn, value, contacted), 2),
        # share of all the money at risk (from customers who leave) that our list reaches
        "churn_value_captured_share": round(float((churn * value)[contacted].sum() / (churn * value).sum()), 4),
        "precision_at_k": round(float(churn[contacted].mean()), 4),       # of the contacted, how many really leave
        "recall_at_k": round(float(churn[contacted].sum() / churn.sum()), 4),  # of those who leave, how many we reach
    }
    if prob is not None:   # only for models that give a probability
        result["roc_auc"] = round(roc_auc_score(churn, prob), 4)
        result["pr_auc"] = round(average_precision_score(churn, prob), 4)
        result["brier"] = round(brier_score_loss(churn, prob), 4)
    return result


def bootstrap_difference(df, score_a, score_b):
    """Resample customers 1,000 times to see how sure we are that A makes more profit than B."""
    rng = np.random.default_rng(config.SEED)
    churn, value = df["churn"].to_numpy(), df["quarter_value"].to_numpy()
    a, b = np.asarray(score_a), np.asarray(score_b)
    diffs = []
    for _ in range(config.N_BOOTSTRAP):
        i = rng.integers(0, len(churn), len(churn))
        profit_a = campaign_profit(churn[i], value[i], top_share(a[i], config.CAPACITY))
        profit_b = campaign_profit(churn[i], value[i], top_share(b[i], config.CAPACITY))
        diffs.append(profit_a - profit_b)
    diffs = np.array(diffs)
    return {"mean_diff_gbp": round(float(diffs.mean()), 2),
            "ci95_low": round(float(np.percentile(diffs, 2.5)), 2),
            "ci95_high": round(float(np.percentile(diffs, 97.5)), 2),
            "share_of_resamples_A_better": round(float((diffs > 0).mean()), 4)}
