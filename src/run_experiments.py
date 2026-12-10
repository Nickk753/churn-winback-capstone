# Runs the whole project and saves every table and chart used in our report.
# Run: python -m src.run_experiments     (takes 1-2 minutes)

import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")   # use 1 CPU thread so everyone gets exactly the same numbers

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config
from .data import load_transactions
from .evaluate import bootstrap_difference, campaign_profit, evaluate, top_share
from .features import FEATURES, build_many_snapshots, build_snapshot
from .models import MODEL_NAMES, baseline_scores, make_model

config.TABLES.mkdir(parents=True, exist_ok=True)
config.FIGURES.mkdir(parents=True, exist_ok=True)
config.MODEL_FILE.parent.mkdir(exist_ok=True)


def save_json(data, name):
    with open(config.TABLES / name, "w") as f:
        json.dump(data, f, indent=2)


def train_and_predict(name, train, test, features=FEATURES):
    model = make_model(name)
    model.fit(train[features], train["churn"])
    return model, model.predict_proba(test[features])[:, 1]


def compare_everything(train, test, phase):
    """Score the 3 simple rules and the 3 models (each used in 2 ways) on one month."""
    rows, scores = [], {}
    value = test["quarter_value"].to_numpy()

    rules = baseline_scores(test)
    rules["B0_random"] = np.random.default_rng(config.SEED).random(len(test))
    for name, score in rules.items():
        rows.append({"phase": phase, "system": name, "targeting": "rule", **evaluate(test, score)})
        scores[name] = score

    for name in MODEL_NAMES:
        _, prob = train_and_predict(name, train, test)
        # way 1: contact the customers most likely to leave
        rows.append({"phase": phase, "system": name, "targeting": "risk_only", **evaluate(test, prob, prob)})
        # way 2: contact the customers most likely to leave, weighted by how much they are worth
        rows.append({"phase": phase, "system": name, "targeting": "risk_x_value", **evaluate(test, prob * value, prob)})
        scores[name + "|prob"] = prob
        scores[name + "|risk_only"] = prob
        scores[name + "|risk_x_value"] = prob * value
    return pd.DataFrame(rows), scores


def pick(table, system, targeting=None):
    rows = table[table["system"] == system]
    if targeting:
        rows = rows[rows["targeting"] == targeting]
    return rows.iloc[0]


def main():
    # ------------------------------------------------------------------ 1. data
    tx = load_transactions()
    all_dates = sorted(set(config.TRAIN_DATES_FOR_TEST + [config.VALIDATION_DATE, config.TEST_DATE]))
    snapshots = {d: build_snapshot(tx, d) for d in all_dates}

    profile = pd.DataFrame([{"cutoff": d, "active_customers": len(s), "churn_rate": round(s["churn"].mean(), 4),
                             "median_quarter_value_gbp": round(s["quarter_value"].median(), 2)}
                            for d, s in snapshots.items()])
    profile.to_csv(config.TABLES / "data_profile_by_cutoff.csv", index=False)
    print(profile.to_string(index=False))

    train_val = pd.concat([snapshots[d] for d in config.TRAIN_DATES_FOR_VALIDATION], ignore_index=True)
    val = snapshots[config.VALIDATION_DATE]
    train_test = pd.concat([snapshots[d] for d in config.TRAIN_DATES_FOR_TEST], ignore_index=True)
    test = snapshots[config.TEST_DATE]

    # ------------------------------------------------------------------ 2. experiments on the VALIDATION month
    # E1 + E2: which model, and rank by risk only or by risk x value?
    val_table, val_scores = compare_everything(train_val, val, "validation")

    # E3: train on 4 months pooled vs only the most recent month
    latest = snapshots[config.TRAIN_DATES_FOR_VALIDATION[-1]]
    e3 = []
    for name in MODEL_NAMES:
        _, prob = train_and_predict(name, latest, val)
        e3.append({"system": name, "training_data": "single snapshot 2011-03-01",
                   **evaluate(val, prob * val["quarter_value"].to_numpy(), prob)})
        e3.append({"system": name, "training_data": "pooled 4 monthly snapshots",
                   **evaluate(val, val_scores[name + "|risk_x_value"], val_scores[name + "|prob"])})
    pd.DataFrame(e3).to_csv(config.TABLES / "E3_training_window.csv", index=False)

    # E4: what if we remove the recency features?
    without_recency = [f for f in FEATURES if f not in ["recency_days", "overdue_ratio", "orders_last_90"]]
    e4 = []
    for name in MODEL_NAMES:
        _, prob = train_and_predict(name, train_val, val, without_recency)
        e4.append({"system": name, "features": "without recency features",
                   **evaluate(val, prob * val["quarter_value"].to_numpy(), prob)})
        e4.append({"system": name, "features": "all features",
                   **evaluate(val, val_scores[name + "|risk_x_value"], val_scores[name + "|prob"])})
    pd.DataFrame(e4).to_csv(config.TABLES / "E4_recency_ablation.csv", index=False)

    # ------------------------------------------------------------------ 3. choose the model (validation only)
    models_only = val_table[val_table["targeting"] != "rule"]
    best = models_only.sort_values("campaign_value_gbp", ascending=False).iloc[0]
    rules_only = val_table[val_table["targeting"] == "rule"]
    best_rule = rules_only.sort_values("campaign_value_gbp", ascending=False).iloc[0]
    gain_val = (best["campaign_value_gbp"] - best_rule["campaign_value_gbp"]) / best_rule["campaign_value_gbp"]

    # ------------------------------------------------------------------ 4. final exam on the TEST month (used once)
    test_table, test_scores = compare_everything(train_test, test, "test")
    pd.concat([val_table, test_table]).to_csv(config.TABLES / "E1_E2_results_validation_and_test.csv", index=False)

    chosen = best["system"] + "|" + best["targeting"]
    model_test = pick(test_table, best["system"], best["targeting"])
    rule_test = pick(test_table, best_rule["system"])
    gain_test = (model_test["campaign_value_gbp"] - rule_test["campaign_value_gbp"]) / rule_test["campaign_value_gbp"]
    boot = bootstrap_difference(test, test_scores[chosen], test_scores[best_rule["system"]])

    passes_validation = bool(gain_val >= config.MIN_GAIN)
    passes_test = bool(gain_test > 0 and boot["ci95_low"] > 0)
    result = {
        "selected_system": best["system"],
        "selected_targeting": best["targeting"],
        "selected_validation_value_gbp": float(best["campaign_value_gbp"]),
        "best_baseline": best_rule["system"],
        "best_baseline_validation_value_gbp": float(best_rule["campaign_value_gbp"]),
        "relative_gain_on_validation": round(float(gain_val), 4),
        "contract_threshold": config.MIN_GAIN,
        "passes_validation_gate": passes_validation,
        "test_value_selected_gbp": float(model_test["campaign_value_gbp"]),
        "test_value_best_baseline_gbp": float(rule_test["campaign_value_gbp"]),
        "relative_gain_on_test": round(float(gain_test), 4),
        "bootstrap_test_difference": boot,
        "passes_test_check": passes_test,
        "contract_verdict": "ACCEPT model" if passes_validation and passes_test else "REJECT model, keep baseline rule",
    }
    save_json(result, "selection_and_contract.json")
    print("CONTRACT:", result["contract_verdict"])
    print(json.dumps(result, indent=2))

    # save the final model for the demo (trained on all 7 training months)
    final_model = make_model(best["system"])
    final_model.fit(train_test[FEATURES], train_test["churn"])
    joblib.dump({"model": final_model, "features": FEATURES, "targeting": best["targeting"]}, config.MODEL_FILE)

    # ------------------------------------------------------------------ 5. robustness checks (test month)
    churn, value = test["churn"].to_numpy(), test["quarter_value"].to_numpy()
    model_score = test_scores[chosen]
    model_prob = test_scores[best["system"] + "|prob"]
    model_list = top_share(model_score, config.CAPACITY)
    rule_list = top_share(test_scores[best_rule["system"]], config.CAPACITY)
    to_compare = {"selected model": model_score,
                  "B1 recency rule": test_scores["B1_recency_rule"],
                  "B2 recency x value rule": test_scores["B2_recency_x_value_rule"]}

    # R1: what if the shop can contact more or fewer customers?
    r1 = [{"capacity_share": share, "system": name,
           "campaign_value_gbp": round(campaign_profit(churn, value, top_share(score, share)), 2)}
          for share in [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50] for name, score in to_compare.items()]
    r1 = pd.DataFrame(r1)
    r1.to_csv(config.TABLES / "R1_capacity_sensitivity_test.csv", index=False)

    # R2: what if our business assumptions (save rate, cost) are wrong?
    r2 = []
    for save_rate in [0.05, 0.10, 0.20, 0.30]:
        for cost in [1.0, 3.0, 6.0, 10.0]:
            m = campaign_profit(churn, value, model_list, save_rate, cost)
            b = campaign_profit(churn, value, rule_list, save_rate, cost)
            r2.append({"save_rate": save_rate, "cost_per_contact": cost, "selected_value_gbp": round(m, 2),
                       "baseline_value_gbp": round(b, 2), "selected_minus_baseline": round(m - b, 2)})
    pd.DataFrame(r2).to_csv(config.TABLES / "R2_assumption_sensitivity_test.csv", index=False)
    money_reached = (churn * value)[model_list].sum()
    break_even = config.COST_PER_CONTACT * model_list.sum() / (config.MARGIN * money_reached)
    save_json({"break_even_save_rate_selected": round(float(break_even), 4),
               "note": "The campaign only makes money if the voucher wins back at least this share of contacted churners."},
              "R2_break_even.json")

    # R5: vouchers also go to customers who would have stayed anyway. What do they cost us?
    # (added after the main results, see AI_USE.md; not used to choose the model)
    to_compare_r5 = dict(to_compare)
    to_compare_r5[best["system"] + " risk only"] = test_scores[best["system"] + "|risk_only"]
    offers = [("none (main analysis)", 0, 0), ("fixed voucher GBP 5", 5, 0), ("fixed voucher GBP 10", 10, 0),
              ("fixed voucher GBP 20", 20, 0), ("5% off all next-quarter spend", 0, 0.05),
              ("10% off all next-quarter spend", 0, 0.10)]
    r5 = []
    for name, score in to_compare_r5.items():
        contacted = top_share(score, config.CAPACITY)
        stayers = contacted & (churn == 0)
        for offer, fixed_amount, percent in offers:
            extra_cost = fixed_amount * stayers.sum() + percent * value[stayers].sum()
            r5.append({"system": name, "offer_design": offer, "contacted_customers_who_stayed": int(stayers.sum()),
                       "campaign_value_gbp": round(campaign_profit(churn, value, contacted) - extra_cost, 2)})
    pd.DataFrame(r5).to_csv(config.TABLES / "R5_offer_design_subsidy_test.csv", index=False)

    # R3: what if the spending numbers are a bit wrong (+/- 10% noise)?
    noisy = test.copy()
    rng = np.random.default_rng(config.SEED)
    for col in ["monetary", "avg_order_value", "spend_last_90", "spend_prev_90"]:
        noisy[col] = noisy[col] * rng.lognormal(0, 0.10, len(noisy))
    clean_list = top_share(final_model.predict_proba(test[FEATURES])[:, 1] * value, config.CAPACITY)
    noisy_list = top_share(final_model.predict_proba(noisy[FEATURES])[:, 1] * value, config.CAPACITY)
    save_json({"value_clean_gbp": round(campaign_profit(churn, value, clean_list), 2),
               "value_with_10pct_spend_noise_gbp": round(campaign_profit(churn, value, noisy_list), 2),
               "contact_list_overlap": round(float((clean_list & noisy_list).sum() / clean_list.sum()), 4)},
              "R3_noise_robustness.json")

    # R4: does it still work in a different season?
    model_val = pick(val_table, best["system"], best["targeting"])
    save_json({"validation_cutoff": config.VALIDATION_DATE, "validation_churn_rate": round(float(val["churn"].mean()), 4),
               "validation_pr_auc": float(model_val["pr_auc"]), "validation_roc_auc": float(model_val["roc_auc"]),
               "test_cutoff": config.TEST_DATE, "test_churn_rate": round(float(test["churn"].mean()), 4),
               "test_pr_auc": float(model_test["pr_auc"]), "test_roc_auc": float(model_test["roc_auc"])},
              "R4_season_shift.json")

    # ------------------------------------------------------------------ 6. error analysis (test month)
    t = test.copy()
    t["contacted"] = model_list
    t["orders"] = np.where(t["frequency"] == 1, "one-time buyer", "repeat buyer")
    t["country"] = np.where(t["is_uk"] == 1, "UK", "non-UK")
    t["value"] = pd.qcut(t["quarter_value"], 4, labels=["Q1 lowest value", "Q2", "Q3", "Q4 highest value"])
    t["tenure"] = np.where(t["tenure_days"] < 180, "new (<180 days)", "established")
    rows = []
    for group in ["orders", "country", "value", "tenure"]:
        for level, g in t.groupby(group, observed=True):
            leavers = g[g["churn"] == 1]
            rows.append({"segment_type": group, "segment": str(level), "customers": len(g),
                         "churn_rate": round(g["churn"].mean(), 3),
                         "share_contacted": round(g["contacted"].mean(), 3),
                         "precision_among_contacted": round(g.loc[g["contacted"], "churn"].mean(), 3) if g["contacted"].any() else None,
                         "churners_reached": round(leavers["contacted"].mean(), 3),
                         "churn_value_reached": round(leavers.loc[leavers["contacted"], "quarter_value"].sum()
                                                      / leavers["quarter_value"].sum(), 3)})
    pd.DataFrame(rows).to_csv(config.TABLES / "error_analysis_segments_test.csv", index=False)

    missed = t[(t["churn"] == 1) & (~t["contacted"])].sort_values("quarter_value", ascending=False)
    wasted = t[(t["churn"] == 0) & (t["contacted"])]
    save_json({"missed_churners": int(len(missed)),
               "missed_churn_value_gbp": round(float(missed["quarter_value"].sum()), 2),
               "top10_missed_value_gbp": round(float(missed.head(10)["quarter_value"].sum()), 2),
               "top10_missed_median_recency_days": float(missed.head(10)["recency_days"].median()),
               "top10_missed_median_frequency": float(missed.head(10)["frequency"].median()),
               "contacted_non_churners": int(len(wasted)),
               "contacted_non_churners_median_recency_days": float(wasted["recency_days"].median()),
               "contacted_churners_median_recency_days": float(t[(t["churn"] == 1) & t["contacted"]]["recency_days"].median())},
              "error_analysis_misses_test.json")

    # calibration: when the model says 70%, do 70% really leave?
    observed, predicted = calibration_curve(churn, model_prob, n_bins=10, strategy="quantile")
    pd.DataFrame({"mean_predicted": predicted.round(4), "observed_churn_rate": observed.round(4)}).to_csv(
        config.TABLES / "calibration_test.csv", index=False)

    # which features matter? (shuffle one feature at a time and see how much worse the model gets)
    model_v, _ = train_and_predict(best["system"], train_val, val)
    pi = permutation_importance(model_v, val[FEATURES], val["churn"], scoring="average_precision",
                                n_repeats=10, random_state=config.SEED, n_jobs=1)
    importance = pd.DataFrame({"feature": FEATURES, "importance_mean": pi.importances_mean.round(4),
                               "importance_std": pi.importances_std.round(4)})
    importance = importance.sort_values("importance_mean", ascending=False)
    importance.to_csv(config.TABLES / "permutation_importance_validation.csv", index=False)

    # ------------------------------------------------------------------ 7. charts
    labels = ["B0\nrandom", "B1\nlongest away", "B2\naway x value", "Selected\nmodel"]
    values = [pick(test_table, "B0_random")["campaign_value_gbp"], pick(test_table, "B1_recency_rule")["campaign_value_gbp"],
              pick(test_table, "B2_recency_x_value_rule")["campaign_value_gbp"], model_test["campaign_value_gbp"]]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    bars = ax.bar(labels, values, color=["#BBBBBB", "#BBBBBB", "#BBBBBB", "#4C72B0"])
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v, f"£{v:,.0f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Expected campaign profit (GBP)")
    ax.set_title("Test period, 20% contact capacity")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(config.FIGURES / "headline_test.png", dpi=160)

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for name, g in r1.groupby("system"):
        ax.plot(g["capacity_share"] * 100, g["campaign_value_gbp"], marker="o", label=name)
    ax.axvline(config.CAPACITY * 100, color="grey", ls="--", lw=1)
    ax.set_xlabel("Share of active customers contacted (%)")
    ax.set_ylabel("Expected campaign profit (GBP)")
    ax.set_title("Test period (cutoff 2011-09-01): profit by contact capacity")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(config.FIGURES / "capacity_curve_test.png", dpi=160)

    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    ax.plot([0, 1], [0, 1], color="grey", ls="--", lw=1, label="perfect calibration")
    ax.plot(predicted, observed, marker="o", label="selected model")
    ax.set_xlabel("Predicted churn probability")
    ax.set_ylabel("Observed churn rate")
    ax.set_title("Calibration, test period")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(config.FIGURES / "calibration_test.png", dpi=160)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(importance["feature"][::-1], importance["importance_mean"][::-1],
            xerr=importance["importance_std"][::-1], color="#4C72B0")
    ax.set_xlabel("Drop in PR-AUC when the feature is shuffled")
    ax.set_title("What the model relies on (validation)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(config.FIGURES / "permutation_importance.png", dpi=160)
    print("done")


if __name__ == "__main__":
    main()
