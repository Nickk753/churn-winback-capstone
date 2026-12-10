"""Reproduce every number, table and figure in the final package.

Usage:  python -m src.run_experiments
Outputs: reports/tables/*.csv|json, reports/figures/*.png, models/final_model.joblib
"""
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # single-threaded maths -> identical numbers on every run

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance

from . import config
from .data import load_transactions
from .evaluate import bootstrap_value_difference, campaign_value, decision_metrics, top_k_mask
from .features import FEATURES, build_panel, build_snapshot
from .models import MODEL_NAMES, baseline_scores, make_model

np.random.seed(config.SEED)
config.TABLES.mkdir(parents=True, exist_ok=True)
config.FIGURES.mkdir(parents=True, exist_ok=True)
(config.ROOT / "models").mkdir(exist_ok=True)

RECENCY_FEATURES = ["recency_days", "overdue_ratio", "orders_last_90"]


def save_json(obj, name):
    with open(config.TABLES / name, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def fit_predict(name, train, test, features=FEATURES):
    m = make_model(name)
    m.fit(train[features], train["churn"])
    return m, m.predict_proba(test[features])[:, 1]


def evaluate_all(train, test, label):
    """Baselines + every model, each scored two ways (risk only, risk x value)."""
    rows, scores = [], {}
    for b, s in baseline_scores(test).items():
        rows.append({"phase": label, "system": b, "targeting": "rule", **decision_metrics(test, s)})
        scores[b] = s
    rng = np.random.default_rng(config.SEED)
    rand = rng.random(len(test))
    rows.append({"phase": label, "system": "B0_random", "targeting": "random",
                 **decision_metrics(test, rand)})
    q = test["quarter_value"].to_numpy()
    for name in MODEL_NAMES:
        _, p = fit_predict(name, train, test)
        rows.append({"phase": label, "system": name, "targeting": "risk_only",
                     **decision_metrics(test, p, prob=p)})
        rows.append({"phase": label, "system": name, "targeting": "risk_x_value",
                     **decision_metrics(test, p * q, prob=p)})
        scores[f"{name}|risk_only"] = p
        scores[f"{name}|risk_x_value"] = p * q
        scores[f"{name}|prob"] = p
    return pd.DataFrame(rows), scores


def main():
    tx, _ = load_transactions()   # first run also writes reports/tables/cleaning_log.json

    # ---------- data profile ----------
    all_cutoffs = sorted(set(config.TRAIN_CUTOFFS_FOR_TEST + [config.VALIDATION_CUTOFF, config.TEST_CUTOFF]))
    snaps = {c: build_snapshot(tx, c) for c in all_cutoffs}
    profile = pd.DataFrame([{"cutoff": c, "active_customers": len(s), "churn_rate": round(s["churn"].mean(), 4),
                             "median_quarter_value_gbp": round(s["quarter_value"].median(), 2)}
                            for c, s in snaps.items()])
    profile.to_csv(config.TABLES / "data_profile_by_cutoff.csv", index=False)
    print(profile.to_string(index=False))

    train_val = pd.concat([snaps[c] for c in config.TRAIN_CUTOFFS_FOR_VALIDATION], ignore_index=True)
    val = snaps[config.VALIDATION_CUTOFF]
    train_test = pd.concat([snaps[c] for c in config.TRAIN_CUTOFFS_FOR_TEST], ignore_index=True)
    test = snaps[config.TEST_CUTOFF]

    # ---------- E1 + E2: model family and targeting rule, on VALIDATION ----------
    val_table, val_scores = evaluate_all(train_val, val, "validation")

    # ---------- E3: pooled monthly snapshots vs only the latest snapshot ----------
    latest = snaps[config.TRAIN_CUTOFFS_FOR_VALIDATION[-1]]
    e3 = []
    for name in MODEL_NAMES:
        _, p = fit_predict(name, latest, val)
        e3.append({"phase": "validation", "system": name, "targeting": "risk_x_value",
                   "training_data": f"single snapshot {config.TRAIN_CUTOFFS_FOR_VALIDATION[-1]}",
                   **decision_metrics(val, p * val["quarter_value"].to_numpy(), prob=p)})
        e3.append({"phase": "validation", "system": name, "targeting": "risk_x_value",
                   "training_data": "pooled 4 monthly snapshots",
                   **decision_metrics(val, val_scores[f"{name}|risk_x_value"], prob=val_scores[f"{name}|prob"])})
    pd.DataFrame(e3).to_csv(config.TABLES / "E3_training_window.csv", index=False)

    # ---------- E4: ablation without recency features ----------
    no_rec = [f for f in FEATURES if f not in RECENCY_FEATURES]
    e4 = []
    for name in MODEL_NAMES:
        _, p = fit_predict(name, train_val, val, features=no_rec)
        e4.append({"system": name, "features": "without recency features",
                   **decision_metrics(val, p * val["quarter_value"].to_numpy(), prob=p)})
        e4.append({"system": name, "features": "all features",
                   **decision_metrics(val, val_scores[f"{name}|risk_x_value"], prob=val_scores[f"{name}|prob"])})
    pd.DataFrame(e4).to_csv(config.TABLES / "E4_recency_ablation.csv", index=False)

    # ---------- selection (validation only) ----------
    models_val = val_table[val_table["targeting"].isin(["risk_only", "risk_x_value"])]
    best = models_val.sort_values("campaign_value_gbp", ascending=False).iloc[0]
    base_val = val_table[val_table["system"].str.startswith("B")]
    best_base = base_val.sort_values("campaign_value_gbp", ascending=False).iloc[0]
    gain = (best["campaign_value_gbp"] - best_base["campaign_value_gbp"]) / abs(best_base["campaign_value_gbp"])
    selection = {
        "selected_system": best["system"], "selected_targeting": best["targeting"],
        "selected_validation_value_gbp": best["campaign_value_gbp"],
        "best_baseline": best_base["system"], "best_baseline_validation_value_gbp": best_base["campaign_value_gbp"],
        "relative_gain_on_validation": round(float(gain), 4),
        "contract_threshold": config.MIN_RELATIVE_GAIN,
        "passes_validation_gate": bool(gain >= config.MIN_RELATIVE_GAIN),
    }
    print("SELECTION", selection)

    # ---------- TEST: evaluated once, after selection ----------
    test_table, test_scores = evaluate_all(train_test, test, "test")
    results = pd.concat([val_table, test_table], ignore_index=True)
    results.to_csv(config.TABLES / "E1_E2_results_validation_and_test.csv", index=False)

    sel_key = f"{selection['selected_system']}|{selection['selected_targeting']}"
    base_key = selection["best_baseline"]
    boot = bootstrap_value_difference(test, test_scores[sel_key], test_scores[base_key])
    t_sel = test_table[(test_table.system == selection["selected_system"]) &
                       (test_table.targeting == selection["selected_targeting"])].iloc[0]
    t_base = test_table[test_table.system == base_key].iloc[0]
    test_gain = (t_sel["campaign_value_gbp"] - t_base["campaign_value_gbp"]) / abs(t_base["campaign_value_gbp"])
    selection.update({
        "test_value_selected_gbp": t_sel["campaign_value_gbp"],
        "test_value_best_baseline_gbp": t_base["campaign_value_gbp"],
        "relative_gain_on_test": round(float(test_gain), 4),
        "bootstrap_test_difference": boot,
        "passes_test_check": bool(test_gain > 0 and boot["ci95_low"] > 0),
    })
    selection["contract_verdict"] = ("ACCEPT model" if selection["passes_validation_gate"] and selection["passes_test_check"]
                                     else "REJECT model, keep baseline rule")
    save_json(selection, "selection_and_contract.json")
    print("CONTRACT", selection["contract_verdict"], selection)

    # final model for the demo
    final_model = make_model(selection["selected_system"])
    final_model.fit(train_test[FEATURES], train_test["churn"])
    joblib.dump({"model": final_model, "features": FEATURES, "targeting": selection["selected_targeting"],
                 "trained_on_cutoffs": config.TRAIN_CUTOFFS_FOR_TEST}, config.ROOT / "models" / "final_model.joblib")

    p_test = test_scores[f"{selection['selected_system']}|prob"]
    s_test = test_scores[sel_key]
    y, q = test["churn"].to_numpy(), test["quarter_value"].to_numpy()

    # ---------- robustness 1: capacity curve ----------
    caps = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]
    cap_rows = []
    for share in caps:
        for label, sc in [("selected model", s_test), ("B1 recency rule", test_scores["B1_recency_rule"]),
                          ("B2 recency x value rule", test_scores["B2_recency_x_value_rule"])]:
            cap_rows.append({"capacity_share": share, "system": label,
                             "campaign_value_gbp": round(campaign_value(y, q, top_k_mask(sc, share)), 2)})
    cap = pd.DataFrame(cap_rows)
    cap.to_csv(config.TABLES / "R1_capacity_sensitivity_test.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for label, g in cap.groupby("system"):
        ax.plot(g["capacity_share"] * 100, g["campaign_value_gbp"], marker="o", label=label)
    ax.axvline(config.CAPACITY_SHARE * 100, color="grey", ls="--", lw=1)
    ax.set_xlabel("Share of active customers contacted (%)")
    ax.set_ylabel("Expected campaign profit (GBP)")
    ax.set_title("Test period (cutoff 2011-09-01): profit by contact capacity")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(config.FIGURES / "capacity_curve_test.png", dpi=160); plt.close(fig)

    # ---------- robustness 2: economic assumptions ----------
    mask_sel = top_k_mask(s_test, config.CAPACITY_SHARE)
    mask_base = top_k_mask(test_scores[base_key], config.CAPACITY_SHARE)
    econ = []
    for sr in [0.05, 0.10, 0.20, 0.30]:
        for cost in [1.0, 3.0, 6.0, 10.0]:
            econ.append({"save_rate": sr, "cost_per_contact": cost,
                         "selected_value_gbp": round(campaign_value(y, q, mask_sel, save_rate=sr, cost=cost), 2),
                         "baseline_value_gbp": round(campaign_value(y, q, mask_base, save_rate=sr, cost=cost), 2)})
    econ = pd.DataFrame(econ)
    econ["selected_minus_baseline"] = econ["selected_value_gbp"] - econ["baseline_value_gbp"]
    econ.to_csv(config.TABLES / "R2_assumption_sensitivity_test.csv", index=False)
    captured = (y[mask_sel] * q[mask_sel]).sum()
    breakeven = config.COST_PER_CONTACT * mask_sel.sum() / (config.GROSS_MARGIN * captured)
    save_json({"break_even_save_rate_selected": round(float(breakeven), 4),
               "note": "Campaign profit is positive only if the offer wins back at least this share of contacted churners."},
              "R2_break_even.json")

    # ---------- robustness 2b: cost of discounts given to customers who would have stayed ----------
    # Added after the main results were produced (see AI_USE.md). Not used for model selection.
    subsidy_rows = []
    systems = [("selected model", s_test), ("B2 recency x value rule", test_scores["B2_recency_x_value_rule"]),
               ("B1 recency rule", test_scores["B1_recency_rule"]),
               (f"{selection['selected_system']} risk only", test_scores[f"{selection['selected_system']}|risk_only"])]
    scenarios = [("none (main analysis)", "none", 0.0), ("fixed voucher GBP 5", "fixed", 5.0),
                 ("fixed voucher GBP 10", "fixed", 10.0), ("fixed voucher GBP 20", "fixed", 20.0),
                 ("5% off all next-quarter spend", "percent", 0.05), ("10% off all next-quarter spend", "percent", 0.10)]
    for label, sc in systems:
        m_ = top_k_mask(sc, config.CAPACITY_SHARE)
        stayers = m_ & (y == 0)
        for scen, kind, amt in scenarios:
            extra = amt * stayers.sum() if kind == "fixed" else amt * q[stayers].sum() if kind == "percent" else 0.0
            subsidy_rows.append({"system": label, "offer_design": scen,
                                 "contacted_customers_who_stayed": int(stayers.sum()),
                                 "campaign_value_gbp": round(campaign_value(y, q, m_) - extra, 2)})
    pd.DataFrame(subsidy_rows).to_csv(config.TABLES / "R5_offer_design_subsidy_test.csv", index=False)

    # ---------- robustness 3: noisy spend data ----------
    rng = np.random.default_rng(config.SEED)
    noisy = test.copy()
    for col in ["monetary", "avg_order_value", "spend_last_90", "spend_prev_90"]:
        noisy[col] = noisy[col] * rng.lognormal(0, 0.10, len(noisy))
    p_noisy = final_model.predict_proba(noisy[FEATURES])[:, 1]
    sc_noisy = p_noisy * q if selection["selected_targeting"] == "risk_x_value" else p_noisy
    overlap = (top_k_mask(sc_noisy, config.CAPACITY_SHARE) & mask_sel).sum() / mask_sel.sum()
    p_final = final_model.predict_proba(test[FEATURES])[:, 1]
    save_json({"value_clean_gbp": round(campaign_value(y, q, top_k_mask(p_final * q if selection['selected_targeting']=='risk_x_value' else p_final, config.CAPACITY_SHARE)), 2),
               "value_with_10pct_spend_noise_gbp": round(campaign_value(y, q, top_k_mask(sc_noisy, config.CAPACITY_SHARE)), 2),
               "contact_list_overlap": round(float(overlap), 4)}, "R3_noise_robustness.json")

    # ---------- robustness 4: season shift (validation June vs test September) ----------
    v_sel = val_table[(val_table.system == selection["selected_system"]) & (val_table.targeting == selection["selected_targeting"])].iloc[0]
    save_json({"validation_cutoff": config.VALIDATION_CUTOFF, "validation_churn_rate": round(float(val["churn"].mean()), 4),
               "validation_pr_auc": v_sel["pr_auc"], "validation_roc_auc": v_sel["roc_auc"],
               "test_cutoff": config.TEST_CUTOFF, "test_churn_rate": round(float(test["churn"].mean()), 4),
               "test_pr_auc": t_sel["pr_auc"], "test_roc_auc": t_sel["roc_auc"]}, "R4_season_shift.json")

    # ---------- error analysis by segment (test) ----------
    t = test.copy()
    t["contacted"] = mask_sel
    t["p"] = p_test
    t["segment_orders"] = np.where(t["frequency"] == 1, "one-time buyer", "repeat buyer")
    t["segment_country"] = np.where(t["is_uk"] == 1, "UK", "non-UK")
    t["segment_value"] = pd.qcut(t["quarter_value"], 4, labels=["Q1 lowest value", "Q2", "Q3", "Q4 highest value"])
    t["segment_tenure"] = np.where(t["tenure_days"] < 180, "new (<180 days)", "established")
    seg_rows = []
    for col in ["segment_orders", "segment_country", "segment_value", "segment_tenure"]:
        for level, g in t.groupby(col, observed=True):
            churners = g[g["churn"] == 1]
            seg_rows.append({"segment_type": col.replace("segment_", ""), "segment": str(level), "customers": len(g),
                             "churn_rate": round(g["churn"].mean(), 3),
                             "share_contacted": round(g["contacted"].mean(), 3),
                             "precision_among_contacted": round(g.loc[g.contacted, "churn"].mean(), 3) if g.contacted.any() else None,
                             "churners_reached": round(churners["contacted"].mean(), 3) if len(churners) else None,
                             "churn_value_reached": round((churners.loc[churners.contacted, "quarter_value"].sum() /
                                                          max(churners["quarter_value"].sum(), 1e-9)), 3) if len(churners) else None})
    seg = pd.DataFrame(seg_rows)
    seg.to_csv(config.TABLES / "error_analysis_segments_test.csv", index=False)

    # biggest misses: high-value churners not contacted
    missed = t[(t.churn == 1) & (~t.contacted)].sort_values("quarter_value", ascending=False)
    fp = t[(t.churn == 0) & (t.contacted)]
    save_json({"missed_churners": int(len(missed)),
               "missed_churn_value_gbp": round(float(missed["quarter_value"].sum()), 2),
               "top10_missed_value_gbp": round(float(missed.head(10)["quarter_value"].sum()), 2),
               "top10_missed_median_recency_days": float(missed.head(10)["recency_days"].median()),
               "top10_missed_median_frequency": float(missed.head(10)["frequency"].median()),
               "contacted_non_churners": int(len(fp)),
               "contacted_non_churners_median_recency_days": float(fp["recency_days"].median()),
               "contacted_churners_median_recency_days": float(t[(t.churn == 1) & t.contacted]["recency_days"].median())},
              "error_analysis_misses_test.json")

    # calibration
    frac_pos, mean_pred = calibration_curve(y, p_test, n_bins=10, strategy="quantile")
    pd.DataFrame({"mean_predicted": mean_pred.round(4), "observed_churn_rate": frac_pos.round(4)}).to_csv(
        config.TABLES / "calibration_test.csv", index=False)
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    ax.plot([0, 1], [0, 1], color="grey", ls="--", lw=1, label="perfect calibration")
    ax.plot(mean_pred, frac_pos, marker="o", label="selected model")
    ax.set_xlabel("Predicted churn probability"); ax.set_ylabel("Observed churn rate")
    ax.set_title("Calibration, test period"); ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(config.FIGURES / "calibration_test.png", dpi=160); plt.close(fig)

    # permutation importance on validation (model trained for validation phase)
    m_val, _ = fit_predict(selection["selected_system"], train_val, val)
    pi = permutation_importance(m_val, val[FEATURES], val["churn"], scoring="average_precision",
                                n_repeats=10, random_state=config.SEED, n_jobs=1)
    imp = pd.DataFrame({"feature": FEATURES, "importance_mean": pi.importances_mean.round(4),
                        "importance_std": pi.importances_std.round(4)}).sort_values("importance_mean", ascending=False)
    imp.to_csv(config.TABLES / "permutation_importance_validation.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.barh(imp["feature"][::-1], imp["importance_mean"][::-1], xerr=imp["importance_std"][::-1], color="#4C72B0")
    ax.set_xlabel("Drop in PR-AUC when the feature is shuffled")
    ax.set_title("What the model relies on (validation)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(config.FIGURES / "permutation_importance.png", dpi=160); plt.close(fig)

    # headline comparison figure (test)
    labels = ["B0\nrandom", "B1\nlongest away", "B2\naway x value", "Selected\nmodel"]
    vals = [test_table[test_table.system == "B0_random"].iloc[0]["campaign_value_gbp"],
            test_table[test_table.system == "B1_recency_rule"].iloc[0]["campaign_value_gbp"],
            test_table[test_table.system == "B2_recency_x_value_rule"].iloc[0]["campaign_value_gbp"],
            t_sel["campaign_value_gbp"]]
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    bars = ax.bar(labels, vals, color=["#BBBBBB", "#BBBBBB", "#BBBBBB", "#4C72B0"])
    for b_, v in zip(bars, vals):
        ax.text(b_.get_x() + b_.get_width() / 2, v, f"£{v:,.0f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Expected campaign profit (GBP)")
    ax.set_title("Test period, 20% contact capacity")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(config.FIGURES / "headline_test.png", dpi=160); plt.close(fig)

    print("done")


if __name__ == "__main__":
    main()
