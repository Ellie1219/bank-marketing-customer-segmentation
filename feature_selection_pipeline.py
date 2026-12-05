#!/usr/bin/env python
# coding: utf-8

# =============================================================================
# PART 1 — Core Analysis
# =============================================================================

import os
import warnings

import matplotlib.patches as mpatches  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2_contingency
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, auc, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
os.makedirs("output", exist_ok=True)


# -----------------------------------------------------------------------------
# 1.1  LOAD AND EXPLORE THE DATA
# -----------------------------------------------------------------------------

# Load the dataset — semicolon-delimited CSV
df_raw = pd.read_csv("data/bank-additional-full.csv", sep=";")

# Count rows and columns
number_of_rows = df_raw.shape[0]
number_of_cols = df_raw.shape[1]

# Get column names and data types
column_names = df_raw.columns.tolist()
column_types = df_raw.dtypes

# Check for NaN-style missing values
missing_value_counts = df_raw.isnull().sum()

# Count "unknown" string values in each text column.
# Numeric columns cannot contain "unknown" so we skip them.
text_columns = df_raw.select_dtypes(include="object").columns

unknown_counts = {}
for col in text_columns:
    count = (df_raw[col] == "unknown").sum()
    if count > 0:
        unknown_counts[col] = count

# Part 1 reports on the full raw dataset — no rows are dropped here.
# df: cleaned copy used by Part 2 (unknowns removed in modelling columns).
CLEAN_COLS = ["job", "marital", "housing", "loan"]
df = df_raw.copy()
keep_mask = ~df[CLEAN_COLS].isin(["unknown"]).any(axis=1)
# Row number in the original CSV, so recommendations can be traced back
raw_row_id = df_raw.index[keep_mask].to_numpy()
df = df[keep_mask].reset_index(drop=True)
rows_removed = len(df_raw) - len(df)
print(
    f"[INFO] Rows after dropping unknowns in {CLEAN_COLS}: "
    f"{len(df):,} (removed {rows_removed:,})"
)


# -----------------------------------------------------------------------------
# 1.2  RELATIONSHIP ANALYSIS
# -----------------------------------------------------------------------------
# For each grouping variable, calculate what proportion of customers said "yes"
# within each category — this is the subscription success rate.

analysis_variables = ["job", "marital", "education", "housing"]

# Store results per variable so we can reuse them for the report and charts
analysis_results = {}

for variable in analysis_variables:
    # Add a 1/0 indicator then take the mean per group.
    # Mean of a 0/1 column equals the proportion of 1s (i.e. success rate).
    yes_indicator = (df_raw["y"] == "yes").astype(int)
    success_rates = (
        df_raw
        .assign(is_yes=yes_indicator)
        .groupby(variable)["is_yes"]
        .mean()
    )

    # Build a tidy DataFrame with category and success rate columns
    rates_table = success_rates.rename("success_rate").reset_index()
    rates_table = rates_table.sort_values("success_rate", ascending=False)

    # Find the best and worst performing categories
    best_row = rates_table.iloc[0]
    worst_row = rates_table.iloc[-1]

    analysis_results[variable] = {
        "rates_table": rates_table,
        "best_category": best_row[variable],
        "best_rate": best_row["success_rate"],
        "worst_category": worst_row[variable],
        "worst_rate": worst_row["success_rate"],
    }


# -----------------------------------------------------------------------------
# 1.3  WRITE ALL OUTPUTS TO analysis_report.txt
# -----------------------------------------------------------------------------
# We build a list of lines, print each one to the console,
# then write the same lines to a text file.

report_lines = []


def print_and_save(text=""):
    """Print a line to the console and add it to the report buffer."""
    print(text)
    report_lines.append(text)


# ── Section 1.1 output ───────────────────────────────────────────────────────
print_and_save("=" * 65)
print_and_save("PART 1 — BASIC ANALYSIS REPORT")
print_and_save("=" * 65)

print_and_save("\n── 1.1  DATA EXPLORATION ──────────────────────────────")
print_and_save(f"Rows    : {number_of_rows}")
print_and_save(f"Columns : {number_of_cols}")
print_and_save(f"\nColumn names:\n  {column_names}")

print_and_save("\nData types per column:")
for col_name, col_type in column_types.items():
    print_and_save(f"  {col_name:<20} {col_type}")

print_and_save("\nMissing values (NaN) per column:")
if missing_value_counts.sum() == 0:
    print_and_save("  None detected.")
else:
    non_zero = missing_value_counts[missing_value_counts > 0]
    for col_name, count in non_zero.items():
        print_and_save(f"  {col_name:<20} {count}")

print_and_save("\n'Unknown' value counts per column:")
if unknown_counts:
    for col_name, count in unknown_counts.items():
        print_and_save(f"  {col_name:<20} {count:>6} unknown values")
    total_unknowns = sum(unknown_counts.values())
    num_cols_with_unknowns = len(unknown_counts)
    print_and_save(
        f"  {'TOTAL':<20} {total_unknowns:>6} "
        f"across {num_cols_with_unknowns} column(s)"
    )
else:
    print_and_save("  No 'unknown' values detected in any column.")


# ── Section 1.2 output ───────────────────────────────────────────────────────
print_and_save("\n── 1.2  RELATIONSHIP ANALYSIS ──────────────────────────")

for variable, results in analysis_results.items():
    print_and_save(f"\n  Variable: '{variable}'")
    print_and_save(f"  {'Category':<20} {'Success Rate':>14}")
    print_and_save(f"  {'-' * 36}")

    for _, row in results["rates_table"].iterrows():
        category_name = str(row[variable])
        rate_value = row["success_rate"]
        print_and_save(f"  {category_name:<20} {rate_value:>13.4f}")

    best_cat = results['best_category']
    best_rate = results['best_rate']
    worst_cat = results['worst_category']
    worst_rate = results['worst_rate']
    print_and_save(f"\n  >> Highest: '{best_cat}'  ({best_rate:.4f})")
    print_and_save(f"  >> Lowest : '{worst_cat}'  ({worst_rate:.4f})")

print_and_save("\n" + "=" * 65)

# Save all printed lines to the report file
with open("output/analysis_report.txt", "w", encoding="utf-8") as report_file:
    report_file.write("\n".join(report_lines))

print("\n[INFO] Report saved to 'output/analysis_report.txt'")


# -----------------------------------------------------------------------------
# 1.4  DATA VISUALISATION
# -----------------------------------------------------------------------------

# ── Plot 1: Horizontal bar chart — success rate by job (highest → lowest) ────
# Sorted ascending so the highest bar sits at the TOP of a horizontal chart
job_data = (
    analysis_results["job"]["rates_table"]
    .sort_values("success_rate", ascending=True)
)

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.barh(
    job_data["job"],
    job_data["success_rate"],
    color="#2563EB",
    edgecolor="white",
    linewidth=0.7,
)

# Add value label at the right end of each bar
for bar in bars:
    ax.text(
        bar.get_width() + 0.002,
        bar.get_y() + bar.get_height() / 2,
        f"{bar.get_width():.3f}",
        ha="left",
        va="center",
        fontsize=9,
    )

ax.set_title(
    "Subscription Success Rate by Job Category",
    fontsize=13,
    fontweight="bold",
    pad=12,
)
ax.set_xlabel("Success Rate (proportion 'yes')", fontsize=11)
ax.set_ylabel("Job Category", fontsize=11)
ax.set_xlim(0, job_data["success_rate"].max() * 1.18)
ax.grid(True, axis="x", linestyle="--", alpha=0.45)
plt.tight_layout()
plt.savefig("output/plot1.png", dpi=150, bbox_inches="tight")
plt.show()


# ── Plot 2: Grouped bar chart — success rate by education and housing status ─
# For each education level, two bars are shown side by side:
#   - "With Housing Loan"    (housing = "yes")
#   - "Without Housing Loan" (housing = "no")

# Calculate success rate for each education × housing combination.
# Mean of the 0/1 indicator per group equals the proportion who said "yes".
df_edu_housing = df_raw.copy()
df_edu_housing["is_yes"] = (df_edu_housing["y"] == "yes").astype(int)

edu_housing_rates = (
    df_edu_housing
    .groupby(["education", "housing"])["is_yes"]
    .mean()
    .reset_index()
)
edu_housing_rates.columns = ["education", "housing", "success_rate"]

# Separate the two housing groups
with_loan = edu_housing_rates[edu_housing_rates["housing"] == "yes"]
without_loan = edu_housing_rates[edu_housing_rates["housing"] == "no"]

# Use the education levels as the x-axis labels
education_levels = with_loan["education"].tolist()

# Set bar positions — two bars per education level, side by side
bar_width = 0.35
positions = range(len(education_levels))
left_positions = [p - bar_width / 2 for p in positions]
right_positions = [p + bar_width / 2 for p in positions]

fig, ax = plt.subplots(figsize=(12, 6))

bars_with = ax.bar(
    left_positions,
    with_loan["success_rate"].values,
    width=bar_width,
    label="With Housing Loan",
    color="#2563EB",
    edgecolor="white",
)
bars_without = ax.bar(
    right_positions,
    without_loan["success_rate"].values,
    width=bar_width,
    label="Without Housing Loan",
    color="#F59E0B",
    edgecolor="white",
)

# Add value labels above each bar
for bar in bars_with:
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.003,
        f"{bar.get_height():.3f}",
        ha="center",
        va="bottom",
        fontsize=8,
    )

for bar in bars_without:
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.003,
        f"{bar.get_height():.3f}",
        ha="center",
        va="bottom",
        fontsize=8,
    )

ax.set_title(
    "Subscription Success Rate by Education and Housing Status",
    fontsize=13,
    fontweight="bold",
    pad=12,
)
ax.set_xlabel("Education Level", fontsize=11)
ax.set_ylabel("Success Rate (proportion 'yes')", fontsize=11)
ax.set_xticks(list(positions))
ax.set_xticklabels(education_levels, rotation=30, ha="right", fontsize=9)
ax.legend(fontsize=10)
ax.grid(True, axis="y", linestyle="--", alpha=0.45)
plt.tight_layout()
plt.savefig("output/plot2.png", dpi=150, bbox_inches="tight")
plt.show()


# =============================================================================
# PART 2 — Extension: Feature Selection & Modelling Pipeline
# =============================================================================
# Picks up from df (cleaned in Part 1) — 'unknown' rows already removed.
# Pipeline order:
#   Step 1: Encode target, define feature lists, train/test split
#   Step 2: Feature selection on X_train (Pearson, multicollinearity, chi-sq)
#   Step 3: One-hot encode — fit on X_train, reindex X_test
#   Step 4: Backward selection on X_train only
#   Step 5: Train final model on X_train, evaluate on X_test

# ── Tunable parameters ───────────────────────────────────────────────────────
TARGET_CORR_THRESH = 0.10   # min |r| with target to keep a numeric variable
MULTICOL_THRESH = 0.80      # max |r| between features; drop the weaker
CHISQ_ALPHA = 0.05          # chi-square significance cutoff for categoricals
PVAL_THRESH = 0.05          # backward-selection p-value cutoff
OPT_THRESHOLD = 0.20        # probability cutoff used for "Call" recommendation
RS = 42                     # global random state


# =============================================================================
# STEP 1 — Load & immediately split
# =============================================================================

# Encode binary target: "yes" → 1, "no" → 0
df["y_encoded"] = (df["y"] == "yes").astype(int)

# 'duration' excluded — it is measured AFTER the call and causes leakage.
# All remaining numeric columns (except the encoded target) are candidates.
num_cols = [
    c for c in df.select_dtypes(include=np.number).columns
    if c not in ("y_encoded", "duration")]
cat_cols = [c for c in df.select_dtypes(include="object").columns if c != "y"]

y = df["y_encoded"]

# Stratified split preserves the ~11% positive-class ratio in both halves
X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
    df[num_cols + cat_cols], y, test_size=0.2, random_state=RS, stratify=y)


# =============================================================================
# STEP 2 — Feature selection on X_train ONLY
# =============================================================================

def select_numeric(X_num, y_series):
    """Pearson y-correlation filter, then pairwise multicollinearity drop."""
    corr = (
        X_num.reset_index(drop=True)
        .corrwith(y_series.reset_index(drop=True))
        .abs())
    kept = corr[corr >= TARGET_CORR_THRESH].index.tolist()
    fc = X_num[kept].corr().abs()
    drop = set()
    for i, a in enumerate(kept):
        for b in kept[i + 1:]:
            if a in drop or b in drop:
                continue
            if fc.loc[a, b] > MULTICOL_THRESH:
                drop.add(b if corr[a] >= corr[b] else a)
    return [c for c in kept if c not in drop], corr


def select_categorical(X_cat, y_series):
    """Keep categorical columns whose chi-square p-value <= CHISQ_ALPHA."""
    return [col for col in X_cat.columns
            if chi2_contingency(pd.crosstab(X_cat[col], y_series))[1]
            <= CHISQ_ALPHA]


def backward_select(X, y_series):
    """Iteratively drop highest-p-value feature until all p <= PVAL_THRESH."""
    sel = list(X.columns)
    while sel:
        pv = sm.Logit(
            y_series, sm.add_constant(X[sel], has_constant="add")
        ).fit(disp=0).pvalues.drop("const")
        if pv.max() <= PVAL_THRESH:
            break
        sel.remove(pv.idxmax())
    return sel


final_num, _ = select_numeric(X_tr_raw[num_cols], y_tr)
final_cat = select_categorical(X_tr_raw[cat_cols], y_tr)

print("=" * 65)
print(f"Numeric  kept ({len(final_num)}): {final_num}")
print(f"Numeric  dropped: {[c for c in num_cols if c not in final_num]}")
print(f"Categor. kept ({len(final_cat)}): {final_cat}")
print(f"Categor. dropped: {[c for c in cat_cols if c not in final_cat]}")
print("=" * 65)


# =============================================================================
# STEP 3 — One-Hot Encoding: fit on X_train, reindex X_test
# =============================================================================
# OHE column set is determined from X_train only.
# X_test is reindexed to the exact same columns, filling any unseen categories
# with 0 — so no information from X_test influences the encoding.

def ohe_train_test(X_tr, X_te, cols):
    """OHE fitted on X_train only; X_test aligned to same columns."""
    if not cols:
        return pd.DataFrame(index=range(len(X_tr))), \
               pd.DataFrame(index=range(len(X_te)))
    tr_ohe = pd.get_dummies(X_tr[cols].reset_index(drop=True), drop_first=True)
    te_ohe = (
        pd.get_dummies(X_te[cols].reset_index(drop=True), drop_first=True)
        .reindex(columns=tr_ohe.columns, fill_value=0))
    return tr_ohe, te_ohe


def build_X(X_raw, num, ohe):
    """Concatenate numeric columns and OHE columns into a float DataFrame."""
    return pd.concat(
        [X_raw[num].reset_index(drop=True), ohe], axis=1).astype(float)


tr_ohe, te_ohe = ohe_train_test(X_tr_raw, X_te_raw, final_cat)
X_tr_filt = build_X(X_tr_raw, final_num, tr_ohe)
X_te_filt = build_X(X_te_raw, final_num, te_ohe)


# =============================================================================
# STEP 4 — Backward selection on X_train only
# =============================================================================

sel_feats = backward_select(X_tr_filt, y_tr.reset_index(drop=True))
X_tr_sel = X_tr_filt[sel_feats]
X_te_sel = X_te_filt[sel_feats]
print(f"\nBackward-selected features ({len(sel_feats)}): {sel_feats}")


# =============================================================================
# STEP 5 — Train & evaluate models
# =============================================================================

def fit_eval(X_tr, X_te, y_tr_, y_te_, label):
    """Fit LogisticRegression; return model & metrics with probabilities."""
    clf = LogisticRegression(max_iter=1000, random_state=RS, solver="lbfgs")
    clf.fit(X_tr, y_tr_)
    yp = clf.predict(X_te)
    proba = clf.predict_proba(X_te)[:, 1]
    return clf, {
        "label": label, "n_features": X_tr.shape[1],
        "accuracy": accuracy_score(y_te_, yp),
        "precision": precision_score(y_te_, yp, zero_division=0),
        "recall": recall_score(y_te_, yp, zero_division=0),
        "f1": f1_score(y_te_, yp, zero_division=0),
        "y_test": y_te_, "y_proba": proba, }


# Baseline: all features (no selection), same split, OHE-encoded
base_tr_ohe, base_te_ohe = ohe_train_test(X_tr_raw, X_te_raw, cat_cols)
X_tr_base = build_X(X_tr_raw, num_cols, base_tr_ohe)
X_te_base = build_X(X_te_raw, num_cols, base_te_ohe)

_, m_base = fit_eval(X_tr_base, X_te_base, y_tr, y_te,
                     "Baseline (all features)")
clf_final, m_sel = fit_eval(X_tr_sel, X_te_sel, y_tr, y_te,
                            "Final (backward-selected)")

row_fmt = "  {:<14} {:>12} {:>12} {:>14}"
print("\n" + "=" * 65 + "\nMODEL PERFORMANCE\n" + "=" * 65)
print(row_fmt.format("Metric", "Baseline", "Final", "Delta"))
print("  " + "-" * 55)
for metric in ["accuracy", "precision", "recall", "f1"]:
    d = m_sel[metric] - m_base[metric]
    print(row_fmt.format(
        metric.capitalize(),
        f"{m_base[metric]:.4f}",
        f"{m_sel[metric]:.4f}",
        f"{'+' if d >= 0 else ''}{d:.4f}", ))
print("  " + "-" * 55)
print(row_fmt.format(  # Performance comparison table
    "# Features", m_base["n_features"], m_sel["n_features"],
    m_sel["n_features"] - m_base["n_features"], ))
print("=" * 65)


# =============================================================================
# GRAPH 1 — ROC Curves (Baseline vs Final Model)
# =============================================================================

fig, ax = plt.subplots(figsize=(8, 6))
for m, colour, ls in [(m_base, "#2563EB", "-"), (m_sel, "#DC2626", "--")]:
    fpr, tpr, _ = roc_curve(m["y_test"], m["y_proba"])
    ax.plot(fpr, tpr, color=colour, ls=ls, lw=2,
            label=f"{m['label']}  (AUC = {auc(fpr, tpr):.3f})")
ax.plot([0, 1], [0, 1], color="grey", ls=":", lw=1.5,
        label="Random (AUC = 0.500)")
ax.set(title="ROC Curves — Baseline vs Final Model",
       xlabel="False Positive Rate", ylabel="True Positive Rate",
       xlim=[0, 1], ylim=[0, 1.02])
ax.legend(fontsize=10, loc="lower right")
ax.grid(True, ls="--", alpha=0.5)
plt.tight_layout()
plt.savefig("output/roc_curves.png", dpi=150, bbox_inches="tight")
plt.show()


# =============================================================================
# CUSTOMER SEGMENTATION — Percentile-Based Tier Thresholds
# =============================================================================
# Because the model uses default class weights, predicted probabilities cluster
# Percentile-based thresholds guarantee a meaningful split regardless of the
# absolute probability scale the model produces.

proba = m_sel["y_proba"]
p90, p75, p50 = (np.percentile(proba, q) for q in (90, 75, 50))

# Define call threshold as the 90th percentile
call_threshold = p90

# Define tiers with consistent boundaries
tiers = pd.cut(
    proba,
    bins=[-np.inf, p50, p75, p90, np.inf],
    labels=["Low", "Medium-Low", "Medium-High", "High"],
    right=False, )
cust_df = pd.DataFrame({
    "customer_id": raw_row_id[X_te_raw.index],
    "predicted_probability": proba,
    "subscribed": y_te.to_numpy(),
    "recommended_action": np.where(proba
                                   >= call_threshold, "Call", "Do Not Call"),
    "tier": tiers,
}).sort_values("predicted_probability", ascending=False).reset_index(drop=True)

cust_df.to_csv("output/customer_recommendations.csv", index=False)
print(f"\n[CSV] {len(cust_df):,} rows -> 'customer_recommendations.csv'")
print(cust_df.head(10).to_string(index=False))

TIER_ORDER = ["High", "Medium-High", "Medium-Low", "Low"]

# Check the tiers against what customers actually did in the test set
tier_summary = (
    cust_df.groupby("tier", observed=True)
    .agg(customers=("customer_id", "count"),
         subscribers=("subscribed", "sum"))
    .reindex(TIER_ORDER)
    .reset_index())
tier_summary["subscription_rate"] = (
    tier_summary["subscribers"] / tier_summary["customers"])
tier_summary["share_of_all_subscribers"] = (
    tier_summary["subscribers"] / tier_summary["subscribers"].sum())
overall_rate = cust_df["subscribed"].mean()
test_auc = roc_auc_score(cust_df["subscribed"], cust_df["predicted_probability"])

print("\n" + "=" * 65 + "\nTIER RESULTS ON THE TEST SET\n" + "=" * 65)
print(tier_summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print(f"  Average subscription rate: {overall_rate:.3f} | Test AUC: {test_auc:.3f}")

fig, ax1 = plt.subplots(figsize=(9, 5))
ax1.bar(tier_summary["tier"], tier_summary["subscription_rate"] * 100,
        color="#257de0", width=0.55, zorder=2)
for i, row in tier_summary.iterrows():
    # keep labels clear of the average line
    label_y = max(row["subscription_rate"] * 100 + 1, overall_rate * 100 + 1.5)
    ax1.text(i, label_y,
             f"{row['subscription_rate']:.0%} subscribed\n"
             f"{int(row['customers']):,} customers",
             ha="center", va="bottom", fontsize=9, color="#191919")
ax1.axhline(overall_rate * 100, color="#666666", ls="--", lw=1.2, zorder=3)
ax1.text(0.35, overall_rate * 100 - 0.8, f"average {overall_rate:.0%}",
         ha="left", va="top", fontsize=9, color="#666666")
ax1.set(xlabel="Customer tier (by predicted probability)",
        ylabel="Actual subscription rate (%)",
        ylim=(0, tier_summary["subscription_rate"].max() * 100 * 1.3))
ax1.spines[["top", "right"]].set_visible(False)
ax1.grid(True, axis="y", color="#eeeeee", zorder=1)
ax1.set_title("Test set: how often each tier actually subscribed",
              loc="left", fontsize=12)
plt.tight_layout()
plt.savefig("output/customer_segmentation.png", dpi=150, bbox_inches="tight")
plt.show()

n_call = (cust_df["recommended_action"] == "Call").sum()
n_total = len(cust_df)
print("\n" + "=" * 65 + "\nBUSINESS RECOMMENDATIONS\n" + "=" * 65)
print(f"  1. Prioritise 'High' tier (P >= {p90:.4f}) — top 10%.")
print(f"  2. Include 'Medium-High' ({p75:.4f}-{p90:.4f}) if budget permits.")
print("  3. 'Low' and 'Medium-Low' — lower priority.")


# In[ ]:




