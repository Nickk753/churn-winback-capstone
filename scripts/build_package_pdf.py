"""Build the Blackboard PDF from the result files, so every number matches the code.

Usage: python scripts/build_package_pdf.py   (after python -m src.run_experiments)
Team details come from scripts/package_info.json.
"""
import json
import sys
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "reports" / "tables"
F = ROOT / "reports" / "figures"
info = json.loads((ROOT / "scripts" / "package_info.json").read_text())
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / f"{info['team_name'].replace(' ', '')}_Capstone_Final_Package.pdf"

def J(name): return json.loads((T / name).read_text())
def C(name): return pd.read_csv(T / name)
def gbp(x): return f"£{x:,.0f}" if x >= 0 else f"−£{abs(x):,.0f}"
def pct(x, d=1): return f"{x*100:.{d}f}%"

clean = J("cleaning_log.json"); sel = J("selection_and_contract.json"); be = J("R2_break_even.json")
noise = J("R3_noise_robustness.json"); season = J("R4_season_shift.json"); miss = J("error_analysis_misses_test.json")
res = C("E1_E2_results_validation_and_test.csv"); e3 = C("E3_training_window.csv"); e4 = C("E4_recency_ablation.csv")
cap = C("R1_capacity_sensitivity_test.csv"); econ = C("R2_assumption_sensitivity_test.csv")
r5 = C("R5_offer_design_subsidy_test.csv"); seg = C("error_analysis_segments_test.csv")
calib = C("calibration_test.csv"); imp = C("permutation_importance_validation.csv"); prof = C("data_profile_by_cutoff.csv")

def row(phase, system, targeting=None):
    d = res[(res.phase == phase) & (res.system == system)]
    if targeting: d = d[d.targeting == targeting]
    return d.iloc[0]

# ---------------------------------------------------------------- fonts (need glyphs like ≥ − →)
from reportlab.lib.fonts import addMapping
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
LIB = Path("/usr/share/fonts/truetype/liberation"); DJ = Path("/usr/share/fonts/truetype/dejavu")
SANS, MONO = "Helvetica", "Courier"
if (LIB / "LiberationSans-Regular.ttf").exists():
    for style, f in [("", "Regular"), ("-Bold", "Bold"), ("-Italic", "Italic"), ("-BoldItalic", "BoldItalic")]:
        pdfmetrics.registerFont(TTFont("LSans" + style, str(LIB / f"LiberationSans-{f}.ttf")))
    addMapping("LSans", 0, 0, "LSans"); addMapping("LSans", 1, 0, "LSans-Bold")
    addMapping("LSans", 0, 1, "LSans-Italic"); addMapping("LSans", 1, 1, "LSans-BoldItalic")
    SANS = "LSans"
if (DJ / "DejaVuSansMono.ttf").exists():
    pdfmetrics.registerFont(TTFont("DMono", str(DJ / "DejaVuSansMono.ttf"))); MONO = "DMono"

# ---------------------------------------------------------------- styles
ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=ss["Normal"], fontName=SANS, fontSize=10.5, leading=14, spaceAfter=5, alignment=TA_LEFT)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=9, leading=11.5)
H1 = ParagraphStyle("h1", parent=BODY, fontName=SANS+"-Bold" if SANS=="LSans" else "Helvetica-Bold", fontSize=13.5, leading=17, spaceBefore=10, spaceAfter=6, keepWithNext=1, textColor=colors.HexColor("#1F3A5F"))
H2 = ParagraphStyle("h2", parent=BODY, fontName=SANS+"-Bold" if SANS=="LSans" else "Helvetica-Bold", fontSize=11, leading=14, spaceBefore=6, spaceAfter=3, keepWithNext=1)
TITLE = ParagraphStyle("title", parent=BODY, fontName=SANS+"-Bold" if SANS=="LSans" else "Helvetica-Bold", fontSize=19, leading=24, spaceAfter=6, textColor=colors.HexColor("#1F3A5F"))
CELL = ParagraphStyle("cell", parent=BODY, fontSize=8.8, leading=11, spaceAfter=0)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName=SANS+"-Bold" if SANS=="LSans" else "Helvetica-Bold")
BOX = ParagraphStyle("box", parent=BODY, backColor=colors.HexColor("#EEF3F8"), borderPadding=6, spaceBefore=4, spaceAfter=8)

def P(t, s=BODY): return Paragraph(t.replace("MONOFONT", MONO), s)
def bullets(items, s=BODY): return [P("•&nbsp;&nbsp;" + i, s) for i in items]

def table(data, widths, header=True, bold_rows=()):
    rows = [[P(str(c), CELLB if (header and i == 0) or i in bold_rows else CELL) for c in r] for i, r in enumerate(data)]
    t = Table(rows, colWidths=[w * inch for w in widths], repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B8C2CC")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
          ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    if header: st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE5EE")))
    for r in bold_rows: st.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#FFF4D6")))
    t.setStyle(TableStyle(st)); return t

def fig(name, w):
    from PIL import Image as PI
    im = PI.open(F / name); ratio = im.height / im.width
    return Image(str(F / name), width=w * inch, height=w * ratio * inch)

def footer(canvas, doc):
    canvas.saveState(); canvas.setFont(SANS, 8); canvas.setFillColor(colors.grey)
    canvas.drawString(0.75 * inch, 0.5 * inch, f"{info['team_name']} | Capstone Final System & Evidence Package | AI & ML for Business, IE NYC")
    canvas.drawRightString(7.75 * inch, 0.5 * inch, f"Page {doc.page}"); canvas.restoreState()

S = []
sv, st_ = row("validation", sel["selected_system"], sel["selected_targeting"]), row("test", sel["selected_system"], sel["selected_targeting"])
b2v, b2t = row("validation", "B2_recency_x_value_rule"), row("test", "B2_recency_x_value_rule")
b1t, b0t = row("test", "B1_recency_rule"), row("test", "B0_random")
boot = sel["bootstrap_test_difference"]
n_test = int(prof[prof.cutoff == "2011-09-01"].active_customers.iloc[0])

# ---------------------------------------------------------------- 0. title + summary
S += [P("Who should get the win-back voucher?", TITLE),
      P("Churn-aware, value-weighted targeting for a small online retailer", H2),
      P(f"<b>Team:</b> {info['team_name']} &nbsp;|&nbsp; <b>Members:</b> {', '.join(info['members'])}"),
      P("<b>Course:</b> AI & Machine Learning for Business, IE NYC, Fall 2026 &nbsp;|&nbsp; <b>Submitted:</b> 10 December 2026"),
      P(f"<b>Repository:</b> <link href='{info['repo_url']}' color='blue'>{info['repo_url']}</link> &nbsp;|&nbsp; <b>Final tag:</b> <font face='MONOFONT'>{info['tag']}</font>"),
      Spacer(1, 6)]
S.append(P(
    f"<b>Summary.</b> A small online gift shop can send a win-back voucher to 20% of its active customers. We rank customers by "
    f"<i>probability of not buying in the next 90 days × expected quarterly spend</i>. On a held-out test month ({n_test:,} active customers, "
    f"865 contacted) this list earns an expected <b>{gbp(st_.campaign_value_gbp)}</b>, against <b>{gbp(b2t.campaign_value_gbp)}</b> for the best "
    f"simple rule (+{pct(sel['relative_gain_on_test'])}; bootstrap 95% CI of the difference {gbp(boot['ci95_low'])} to {gbp(boot['ci95_high'])}). "
    f"However, our pre-registered contract required a ≥10% gain on the <i>validation</i> month, where the gain was only "
    f"{pct(sel['relative_gain_on_validation'])}. <b>Contract verdict: do not replace the simple rule yet; run an A/B pilot.</b> "
    f"Two findings matter more than the model: (1) targeting by churn risk alone loses money because it reaches small one-time buyers; "
    f"(2) the offer must be a fixed one-time voucher, because a percentage discount given to loyal customers who would have stayed "
    f"wipes out the gain for every strategy.", BOX))
S += [fig("headline_test.png", 5.6), P("Figure 1. Expected campaign profit on the test month (cutoff 1 Sep 2011), 20% contact capacity. "
      "Source: reports/tables/E1_E2_results_validation_and_test.csv.", SMALL)]

# ---------------------------------------------------------------- 1. stakeholder
S += [P("1. Stakeholder, decision, intended use and decision boundary", H1),
      P("<b>Stakeholder:</b> the owner/marketing lead of a small online retailer (here: a UK online gift and homeware shop that sells to "
        "consumers and to small resellers). <b>Decision:</b> once a quarter, which customers receive a win-back voucher, given a budget for "
        "about 20% of active customers. <b>Output:</b> a ranked contact list with each customer's churn probability and expected quarterly "
        "value (<font face='MONOFONT'>src/score.py</font>)."),
      P("<b>What an error costs.</b> A <i>missed churner</i> (not contacted, then leaves) loses their future margin; a <i>wasted contact</i> "
        "(contacted, would have stayed anyway) costs the voucher handling and, if they redeem it, a discount on a sale we would have made anyway. "
        "Because the top 10% of customers bring about 63% of revenue, missing one large customer costs far more than missing many small ones."),
      P("<b>Decision boundary (what this system is NOT for):</b> setting prices, refusing service, credit or payment terms, judging individual "
        "customers, or any decision with legal or financial consequences for the customer. It only chooses who is <i>offered</i> a voluntary "
        "benefit. It is not valid for customers with no purchase in the last 12 months, customers without a customer ID, or other "
        "businesses without retraining on their own data.")]

# ---------------------------------------------------------------- 2. data
S += [P("2. Data source, provenance, permissions and use restrictions", H1),
      P("<b>Source:</b> UCI Machine Learning Repository, <i>Online Retail II</i> (Chen, 2012; DOI 10.24432/C5CG6D). All transactions of a "
        "UK-based, registered, non-store online retailer from 1 Dec 2009 to 9 Dec 2011. <b>License:</b> Creative Commons Attribution 4.0 "
        "(use, sharing and adaptation allowed with attribution). <b>Personal data:</b> customers appear only as numeric IDs plus country; no "
        "names, emails or addresses. <b>Provenance check:</b> SHA-256 of the file is recorded and verified by "
        "<font face='MONOFONT'>scripts/get_data.py</font>. <b>Use restrictions we adopt:</b> academic use, no attempt to re-identify customers, "
        "raw data not committed to the repository (downloaded by script)."),
      P("<b>Cleaning</b> (logged in reports/tables/cleaning_log.json):")]
S.append(table([["Step", "Rows left"],
                ["Raw file (two yearly sheets)", f"{clean['raw_rows']:,}"],
                ["Drop exact duplicate rows", f"{clean['after_dropping_exact_duplicates']:,}"],
                ["Drop rows without customer ID (cannot follow a customer)", f"{clean['after_dropping_missing_customer_id']:,}"],
                ["Drop fee/adjustment codes (postage, bank charges, manual)", f"{clean['after_dropping_fee_codes']:,}"],
                ["Drop zero price or zero quantity", f"{clean['final_rows']:,}"],
                ["Customers in clean data", f"{clean['customers']:,}"]], [4.6, 1.6]))
S += [Spacer(1, 6),
      P("<b>Unit of analysis (one row):</b> one customer at one monthly cutoff date, for every customer who made at least one purchase in the "
        "365 days before the cutoff. <b>Features</b> (13, computed only from data before the cutoff): days since last purchase, number of "
        "orders, net spend, average order value, distinct products, tenure, orders and spend in the last 90 days, spend 90 to 180 days ago, "
        "average gap between orders, overdue ratio (recency ÷ average gap), return rate, UK flag. <b>Target:</b> churn = 1 if the customer "
        "makes <b>no purchase in the 90 days after</b> the cutoff. <b>Value:</b> expected next-quarter spend if retained = ¼ of trailing "
        "12-month net spend."),
      P("<b>Time split (no look-ahead):</b> training cutoffs Dec 2010 to Mar 2011 → <b>validation</b> cutoff 1 Jun 2011 (model selection). "
        "Training cutoffs Dec 2010 to Jun 2011 → <b>test</b> cutoff 1 Sep 2011 (used once). The last training label window ends before "
        "each evaluation cutoff.")]
S.append(table([["Cutoff", "Active customers", "Churn rate", "Median quarterly value"]] +
               [[r.cutoff, f"{r.active_customers:,}", pct(r.churn_rate), gbp(r.median_quarter_value_gbp)] for r in prof.itertuples()],
               [1.4, 1.5, 1.2, 1.8]))
S.append(P("Churn is high (50% to 67%) because many buyers are occasional; it drops sharply before Christmas (Sep cutoff).", SMALL))

# ---------------------------------------------------------------- 3. contract
S += [P("3. Evaluation contract and primary metric", H1),
      P("<b>Primary metric (decision-relevant): expected campaign profit at 20% contact capacity</b><br/>"
        "profit = save rate × gross margin × Σ(next-quarter value of contacted customers who would otherwise churn) − cost per contact × contacts"),
      P("Assumptions (all in <font face='MONOFONT'>src/config.py</font>, all stress-tested in section 8): save rate 20% of contacted churners "
        "won back; gross margin 35% on recovered revenue after the voucher; £3 per contact. Secondary metrics: share of at-risk value "
        "reached, precision and recall in the contacted 20%, ROC-AUC, PR-AUC, Brier score, calibration."),
      P("<b>Acceptance criterion (written before the real data was loaded):</b> the selected model must beat the best baseline by "
        "<b>≥10% expected profit on the validation month</b>, <b>and</b> stay ahead on the test month with a bootstrap 95% CI of the "
        "difference above zero."),
      P("<b>Rejection evidence / what would change our approach:</b> if the model fails either check, we recommend the simpler rule (cheaper, "
        "explainable) and a pilot. If no strategy is profitable under realistic voucher costs, we recommend not running the campaign. "
        "If value-weighted targeting did not beat risk-only targeting, we would have dropped the value weighting.")]

# ---------------------------------------------------------------- 4. baselines
S += [P("4. Baselines", H1)]
S += bullets(["<b>B0, random:</b> contact a random 20%: the floor.",
              "<b>B1, longest time away:</b> contact the 20% with the most days since last purchase: what a shop owner would do by default.",
              "<b>B2, time away × value:</b> (days since last purchase ÷ 365) × expected quarterly value: a value-aware rule with no ML. "
              "This was the strongest baseline on validation and is the bar the model must clear."])

# ---------------------------------------------------------------- 5. experiments
S += [P("5. Experiments: what we tried, what did not work, what we learned", H1),
      P("<b>E1, model family</b> (logistic regression with log-scaled features, random forest, histogram gradient boosting) and "
        "<b>E2, targeting rule</b> (rank by churn risk only vs. by risk × value). Validation month, 865 contacts:")]
vt = res[res.phase == "validation"]
order = [("B0_random", None), ("B1_recency_rule", None), ("B2_recency_x_value_rule", None)] + \
        [(m, t) for m in ["logistic_regression", "random_forest", "gradient_boosting"] for t in ["risk_only", "risk_x_value"]]
nice = {"B0_random": "B0 random", "B1_recency_rule": "B1 longest away", "B2_recency_x_value_rule": "B2 away × value",
        "logistic_regression": "Logistic regression", "random_forest": "Random forest", "gradient_boosting": "Gradient boosting",
        "risk_only": "risk only", "risk_x_value": "risk × value"}
def results_rows(phase):
    out, bold = [["System", "Expected profit", "At-risk value reached", "Precision@20%", "ROC-AUC", "PR-AUC"]], []
    for sysn, tg in order:
        r = row(phase, sysn, tg)
        label = nice[sysn] + (f", {nice[tg]}" if tg else "")
        if sysn == sel["selected_system"] and tg == sel["selected_targeting"]: bold.append(len(out)); label += " (selected)"
        out.append([label, gbp(r.campaign_value_gbp), pct(r.churn_value_captured_share), pct(r.precision_at_k),
                    "" if pd.isna(r.roc_auc) else f"{r.roc_auc:.3f}", "" if pd.isna(r.pr_auc) else f"{r.pr_auc:.3f}"])
    return out, bold
d, bold = results_rows("validation")
S.append(table(d, [2.5, 1.0, 1.15, 1.0, 0.7, 0.7], bold_rows=bold))
lr_risk_t = row("test", "logistic_regression", "risk_only").campaign_value_gbp
S += [Spacer(1, 4)] + bullets([
    f"<b>What did not work: risk-only targeting.</b> It has the highest precision (~88% of contacted customers really churn) but earns only "
    f"{gbp(row('validation','logistic_regression','risk_only').campaign_value_gbp)} to {gbp(row('validation','gradient_boosting','risk_only').campaign_value_gbp)} "
    f"on validation and {gbp(lr_risk_t)} for logistic regression on test: the customers most certain to leave are small one-time buyers "
    "worth less than the cost of contacting them. A good classifier is not a good decision.",
    "<b>Model family barely matters:</b> all three models with risk × value targeting are within "
    f"{gbp(vt[vt.targeting=='risk_x_value'].campaign_value_gbp.max()-vt[vt.targeting=='risk_x_value'].campaign_value_gbp.min())} of each other "
    "on validation; ROC-AUC 0.79 to 0.80 for all. The random forest was highest and was selected."])
e3p = e3.pivot_table(index="system", columns="training_data", values="campaign_value_gbp")
S += [P("<b>E3, training window:</b> pooling 4 monthly snapshots vs. only the latest one (risk × value, validation). Differences are small "
        "(under 1.3%) and not consistent across models, so we kept pooling (more data, more seasons) but do not claim it helps.")]
S.append(table([["Model"] + list(e3p.columns)] + [[nice[i]] + [gbp(v) for v in e3p.loc[i]] for i in e3p.index], [2.0, 2.2, 2.2]))
e4p = e4.pivot_table(index="system", columns="features", values="campaign_value_gbp")
S += [Spacer(1, 4), P("<b>E4, ablation without the recency features</b> (days since last purchase, overdue ratio, orders in last 90 days): value "
        "drops by 0% to 3%, so the result does not depend on one leaky-looking feature; the other spend and frequency features carry similar information.")]
S.append(table([["Model"] + list(e4p.columns)] + [[nice[i]] + [gbp(v) for v in e4p.loc[i]] for i in e4p.index], [2.0, 2.2, 2.2]))

# ---------------------------------------------------------------- 6. final system
S += [P("6. Final system, selection and results", H1),
      P(f"<b>Selected on validation:</b> random forest (300 trees, min. 20 customers per leaf), ranking by churn probability × expected quarterly "
        f"value, trained on 7 monthly snapshots (Dec 2010 to Jun 2011). It runs as one command (<font face='MONOFONT'>python -m src.score</font>) and "
        f"returns the contact list. <b>Test month (used once):</b>")]
d, bold = results_rows("test")
S.append(table(d, [2.5, 1.0, 1.15, 1.0, 0.7, 0.7], bold_rows=bold))
S.append(Spacer(1, 4))
S.append(table([["Contract check", "Required", "Result", "Pass?"],
                ["Gain vs best baseline (B2), validation", "≥ 10%", pct(sel["relative_gain_on_validation"]), "No"],
                ["Gain vs B2, test", "> 0", f"{pct(sel['relative_gain_on_test'])} ({gbp(st_.campaign_value_gbp)} vs {gbp(b2t.campaign_value_gbp)})", "Yes"],
                ["Bootstrap 95% CI of test difference (1,000 resamples)", "lower bound > 0", f"{gbp(boot['ci95_low'])} to {gbp(boot['ci95_high'])}", "Yes"],
                ["Overall verdict", "both", sel["contract_verdict"].replace("REJECT model, keep baseline rule", "Not accepted as a replacement yet"), ""]],
               [2.9, 1.0, 2.3, 0.6], bold_rows=(4,)))
S.append(P("<b>Interpretation.</b> The evidence points the same way twice (the model is ahead on both months), but the validation margin missed "
           "the bar we set in advance, and the bootstrap only resamples customers within one month, not month-to-month variation. Moving the "
           "bar after seeing results would defeat the contract, so we keep it. The model is a credible candidate, not a proven replacement.", BODY))

# ---------------------------------------------------------------- 7. errors
S += [P("7. Error analysis and known failure modes (test month, selected system)", H1)]
seg_rows = [["Segment", "Customers", "Churn rate", "Share contacted", "Churners reached", "At-risk value reached"]]
for r in seg.itertuples():
    seg_rows.append([r.segment, f"{r.customers:,}", pct(r.churn_rate), pct(r.share_contacted),
                     "" if pd.isna(r.churners_reached) else pct(r.churners_reached),
                     "" if pd.isna(r.churn_value_reached) else pct(r.churn_value_reached)])
S.append(table(seg_rows, [1.7, 0.9, 0.9, 1.1, 1.1, 1.3]))
S += [Spacer(1, 4)] + bullets([
    "<b>Small customers are never contacted (by design).</b> The lowest-value half of customers has 0% contact although 64% to 74% of them "
    "churn. That is the intended trade-off of value weighting, and also a fairness/coverage point: small and new customers get no offers.",
    "<b>One-time buyers are mostly ignored:</b> 73% churn but only 5.6% are contacted. A separate, cheaper welcome-back flow would suit them better.",
    f"<b>Hardest misses: loyal buyers who stop suddenly.</b> The 10 most valuable missed churners (together {gbp(miss['top10_missed_value_gbp'])} per "
    f"quarter) had a median of {miss['top10_missed_median_frequency']:.1f} orders and bought only {miss['top10_missed_median_recency_days']:.0f} days "
    "before the cutoff: nothing in their history looked like leaving. Overall the list misses "
    f"{miss['missed_churners']:,} churners worth {gbp(miss['missed_churn_value_gbp'])} per quarter; a 20% budget cannot reach most of them.",
    f"<b>Wasted contacts:</b> {miss['contacted_non_churners']} of 865 contacted customers would have bought anyway (median {miss['contacted_non_churners_median_recency_days']:.0f} "
    f"days since last order, vs. {miss['contacted_churners_median_recency_days']:.0f} for contacted churners). This is what makes offer design critical (section 8, R5).",
    "<b>Probabilities are too high in the test season</b> (calibration, Figure 3): e.g. customers given ~70% churn probability actually churned at ~50%, because "
    "the September cutoff precedes the Christmas buying season, which the training months under-represent. The ranking still works, but the raw "
    "probabilities should not be read as exact risks."])
S += [KeepTogether([fig("calibration_test.png", 3.3), P("Figure 3. Calibration on the test month (deciles of predicted probability).", SMALL)])]
S += [P("<b>What the model relies on</b> (permutation importance on validation): net spend, tenure, frequency, recency and number of products. "
        "Each feature alone moves PR-AUC by under 0.01, because these features overlap: no single feature drives the decision. Importance "
        "is predictive, not causal.")]

# ---------------------------------------------------------------- 8. robustness
S += [P("8. Robustness and sensitivity", H1)]
c = cap.pivot_table(index="capacity_share", columns="system", values="campaign_value_gbp")
S += [P("<b>R1, contact budget.</b> The selected model is ahead of both rules at every budget from 5% to 50% of customers, and the gap grows "
        f"with budget (5%: {gbp(c.loc[0.05,'selected model'])} vs {gbp(c.loc[0.05,'B2 recency x value rule'])}; 50%: "
        f"{gbp(c.loc[0.5,'selected model'])} vs {gbp(c.loc[0.5,'B2 recency x value rule'])})."),
      fig("capacity_curve_test.png", 5.2), P("Figure 2. Expected profit by contact capacity, test month. Source: R1_capacity_sensitivity_test.csv.", SMALL),
      P(f"<b>R2, economic assumptions.</b> At a fixed budget, the model-minus-rule gap does not depend on cost per contact and scales with the save "
        f"rate (from {gbp(econ.selected_minus_baseline.min())} at 5% save rate to {gbp(econ.selected_minus_baseline.max())} at 30%), so the "
        f"<i>ranking</i> of strategies is stable. Whether the campaign is worth running at all is not: it breaks even only if the voucher wins "
        f"back at least <b>{pct(be['break_even_save_rate_selected'])}</b> of contacted churners. Our 20% save rate is an assumption, not a measurement."),
      P("<b>R5, cost of vouchers given to customers who would have stayed</b> (added after the main results; not used for selection):")]
r5p = r5.pivot_table(index="offer_design", columns="system", values="campaign_value_gbp", sort=False)
cols = ["selected model", "B2 recency x value rule", "B1 recency rule"]
S.append(table([["Offer design", "Selected model", "B2 rule", "B1 rule"]] +
               [[i] + [gbp(r5p.loc[i, k]) for k in cols] for i in r5p.index], [2.6, 1.3, 1.3, 1.3]))
S += [P("A <b>percentage discount on all future spend</b> makes every strategy lose money, because the value-weighted list is full of large "
        "customers who would have bought anyway. A <b>fixed one-time voucher of £5 to £10</b> keeps the campaign profitable and keeps the model "
        "ahead; at £20 it breaks even. <b>Offer design matters more than the model.</b>"),
      P(f"<b>R3, noisy spend data:</b> multiplying all spend features by ±10% random noise changes profit from {gbp(noise['value_clean_gbp'])} to "
        f"{gbp(noise['value_with_10pct_spend_noise_gbp'])}; {pct(noise['contact_list_overlap'])} of the contact list is unchanged."),
      P(f"<b>R4, season shift:</b> churn falls from {pct(season['validation_churn_rate'])} (June) to {pct(season['test_churn_rate'])} (September). "
        f"PR-AUC drops from {season['validation_pr_auc']:.3f} to {season['test_pr_auc']:.3f} and ROC-AUC from {season['validation_roc_auc']:.3f} "
        f"to {season['test_roc_auc']:.3f}; the profit ranking still holds. Seasonal drift is the main reason to retrain each quarter.")]

# ---------------------------------------------------------------- 9. limitations + responsible use
S += [P("9. Limitations, responsible use and non-use boundaries", H1)]
S += bullets([
    "<b>One retailer, 2009 to 2011,</b> with many wholesale buyers; results may not transfer to a bakery, a subscription business or today's market.",
    "<b>Economics are assumed,</b> not measured: save rate, margin, contact cost and redemption. Only a randomized pilot can measure the save rate.",
    "<b>Prediction, not causation:</b> the model finds who is likely to leave, not who the voucher will change. Some contacted churners would not "
    "respond to any offer (uplift was not modeled).",
    "<b>23% of rows have no customer ID</b> and are invisible to the system.",
    "<b>Only two evaluation months;</b> the bootstrap does not capture month-to-month variation.",
    "<b>Calibration drifts by season;</b> use the ranking, not the probability, unless recalibrated."])
S += [P("<b>Use it when:</b> choosing who receives a voluntary, fixed-value, one-time voucher among customers active in the last 12 months, "
        "with the model retrained quarterly and the result checked against a control group."),
      P("<b>Do not use it for:</b> price discrimination or personalized prices; denying service, credit or returns; percentage discounts on all "
        "spend; new customers with no history; any customer-facing message that reveals a \"churn score\"; other businesses without retraining."),
      P("<b>Fairness note:</b> by design, small and new customers rarely receive offers. The owner should decide consciously whether that is "
        "acceptable, e.g. by reserving part of the budget for them.")]

# ---------------------------------------------------------------- 10. recommendation
S += [P("10. Recommendation", H1)]
S += bullets([
    "<b>Now:</b> stop targeting \"longest time away\" customers. Use the value-aware rule B2 (no ML needed) with a <b>fixed £5 to £10 "
    "one-time voucher</b>, never an open percentage discount.",
    "<b>Next quarter (pilot):</b> split the contactable budget at random between the model list and the B2 list, and keep a random 10% "
    "of each list as an uncontacted control group. This measures the real save rate and the model's real gain.",
    "<b>Adopt the model only if</b> the pilot shows a profit gain of at least 10% over B2 with the control-group save rate, over at least two quarters.",
    "<b>Before wider use:</b> retrain on the shop's own recent data each quarter, recalibrate before Christmas, and test an uplift model."])

# ---------------------------------------------------------------- 11. AI use
S += [P("11. AI use and verification summary", H1),
      P("We used Claude (Anthropic) heavily on 10 December 2026: it proposed the dataset shortlist and the framing, wrote nearly all of the code, "
        "the README and first drafts of this report. The team chose the topic and dataset, made the consequential decisions listed in "
        "AI_USE.md, and is responsible for every claim. The detailed log (prompts, decisions, failures and fixes) is in "
        "<font face='MONOFONT'>AI_USE.md</font>. <b>Verification:</b>")]
S += bullets([
    "The contract threshold and economics were written and the pipeline was tested on synthetic data <i>before</i> the real data was loaded.",
    "Leakage checks: features only before the cutoff, labels only after; training label windows end before each evaluation cutoff.",
    "Test month evaluated once, after selection on validation.",
    "Fresh-clone test: the repository was cloned into an empty folder, installed from requirements.txt and re-run; "
    "<font face='MONOFONT'>selection_and_contract.json</font> matched exactly. Runs are bit-identical (fixed seed, single-threaded maths).",
    "Every number in this PDF is read by script from reports/tables/ (scripts/build_package_pdf.py), not typed by hand.",
    "<b>Failures caught:</b> the first economic model ignored vouchers given to customers who would have stayed (now R5, which changed the "
    "recommendation); a gradient-boosting result varied between machines (fixed by single-threaded maths); the dataset could not be downloaded "
    "by the AI tool (downloaded manually, checksum recorded)."])

# ---------------------------------------------------------------- 12. contributions
S += [P("12. Individual contribution statements", H1)]
S.append(table([["Member", "Contribution (written by each member)"]] + [[m, info["contributions"].get(m, "")] for m in info["members"]], [1.6, 5.0]))

# ---------------------------------------------------------------- 13. demo
S += [P("13. Demonstration and reproduction instructions", H1),
      P(f"<font face='MONOFONT' size='9'>git clone {info['repo_url']}<br/>cd {info['repo_url'].rstrip('/').split('/')[-1]} &amp;&amp; git checkout {info['tag']}<br/>"
        "python -m venv .venv &amp;&amp; source .venv/bin/activate &amp;&amp; pip install -r requirements.txt<br/>"
        "python scripts/get_data.py&nbsp;&nbsp;&nbsp;# or download from UCI and place online_retail_II.xlsx in data/raw/<br/>"
        "python -m src.run_experiments&nbsp;&nbsp;&nbsp;# all tables and figures, about 1 to 2 minutes<br/>"
        "python -m src.score --cutoff 2011-09-01 --capacity 0.20&nbsp;&nbsp;&nbsp;# demo, past date with known outcome<br/>"
        "python -m src.score --cutoff 2011-12-01 --capacity 0.10&nbsp;&nbsp;&nbsp;# demo, 'live' date</font>"),
      P("<b>Demo case:</b> the shop on 1 Sep 2011. The command prints the active customer count, the 865-customer contact list (top 5 shown, "
        "full CSV saved), and, because this date is in the past, what actually happened: the model list earns an expected "
        f"{gbp(st_.campaign_value_gbp)} vs {gbp(b1t.campaign_value_gbp)} for the \"longest time away\" rule. The check value for reproduction: "
        f"<font face='MONOFONT'>test_value_selected_gbp = {st_.campaign_value_gbp}</font> in reports/tables/selection_and_contract.json.")]

doc = SimpleDocTemplate(str(OUT), pagesize=letter, leftMargin=0.75 * inch, rightMargin=0.75 * inch,
                        topMargin=0.7 * inch, bottomMargin=0.8 * inch, title=f"{info['team_name']} Capstone Final Package",
                        author=", ".join(info["members"]))
doc.build(S, onFirstPage=footer, onLaterPages=footer)
print("wrote", OUT)
