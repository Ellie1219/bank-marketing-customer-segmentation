# Who should the bank call? Targeting a term-deposit campaign

An end-to-end analysis of a bank's phone campaign. It covers data quality and exploration (Python and SQL), a predictive model to rank customers, and a call plan that shows how many calls buy how many sign-ups and where to stop.

## Summary

A Portuguese bank phoned 41,188 customers to sell term deposits, and only 11% said yes. Using data the bank would have *before* each call:

- **Calling the top 20% of a model-ranked list reaches 64% of all sign-ups.** Each sign-up takes 2.8 calls instead of 8.9, so the list is 3.2 times as productive as calling at random.
- **Timing mattered as much as targeting.** When interest rates were above 2%, 5% of calls converted. When rates fell below 1%, 46% did.
- **Extra calls to the same person lose value quickly.** Conversion drops from 13% on the first call to about 7.5% by the fifth.
- **I chose logistic regression over gradient boosting.** Gradient boosting scored slightly higher on a random split (AUC 0.81 vs 0.80), but it fell to 0.64 when tested on later calls, while logistic regression held at 0.75.

![Cumulative gains](output/figures/gains_curve.png)

## The business question

> With a limited call budget, who should be at the top of the call list, how deep should the bank go, and when should it stop calling the same person?

Data: [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) (`bank-additional-full.csv`). It has 41,188 contacts from May 2008 to November 2010, with customer details, campaign history and economic indicators.

## How the analysis is organised

| Step | Notebook | What it does |
|---|---|---|
| 1 | [Data quality and exploration](notebooks/01_data_quality_and_eda.ipynb) | Audits unknowns, placeholder values and leakage; explores who says yes; profiles segments in SQL |
| 2 | [Modelling](notebooks/02_modelling.ipynb) | Compares logistic regression and gradient boosting with 5-fold CV, a held-out test set and a time-based test; explains the drivers |
| 3 | [Campaign strategy](notebooks/03_campaign_strategy.ipynb) | Turns scores into a call plan: gains curve, budget table, break-even stopping rule, recommendations |
| | [`sql/segment_profile.sql`](sql/segment_profile.sql) | Segment conversion and lift by job × channel × previous outcome (DuckDB on the raw CSV) |
| | [`feature_selection_pipeline.py`](feature_selection_pipeline.py) | Earlier statistical feature-selection pipeline (correlation and chi-square filters, then backward selection) that cuts 48 features to 19 |

## 1. Data quality and exploration

Three things in the data would have misled a model:

- **Call duration** correlates 0.41 with the outcome, but it's only known after the call. I **excluded** it, because using it would leak the answer.
- **`pdays = 999`** means "never contacted before" (96% of rows), not 999 days. I turned it into a flag.
- **Unknown values:** 21% of `default` is unknown, so I kept "unknown" as its own category. For job, marital status, housing and loan, unknowns are under 3% each, so I dropped those 1,385 rows.

What drives a yes:

| Signal | Subscription rate |
|---|---|
| Said yes to the previous campaign | 65% (1,373 customers) |
| Reached on mobile vs landline | 15% vs 5% |
| 1st call vs 5th call to the same person | 13% vs 7.5% |
| Called when 3-month Euribor < 1% vs > 2% | 46% vs 5% |

![Call fatigue](output/figures/call_fatigue.png)

![Rate environment](output/figures/rate_environment.png)

**Segment profile (SQL).** The [query](sql/segment_profile.sql) groups customers by job, channel and previous outcome, keeps segments with at least 200 customers, and ranks them by lift. Admin staff on mobile who said yes before convert at 67% (5.9× average). Landline customers with no previous contact convert at about 4% across most job types (0.34–0.40× average).

## 2. Modelling

Both models use the same 20 pre-call features and the same stratified 80/20 split.

| Model | 5-fold CV AUC | Test AUC | Test avg precision | AUC on latest 20% of calls |
|---|---|---|---|---|
| Logistic regression | 0.787 ± 0.011 | 0.802 | 0.466 | **0.752** |
| Gradient boosting | 0.799 ± 0.012 | 0.812 | 0.487 | 0.643 |

I judged the models on ranking (AUC and average precision), not accuracy. With 11% yes answers, predicting "no" for everyone is already 89% accurate.

The time-based test changed the decision. The data is in date order, and the subscription rate jumped from 6% in earlier calls to 31% in the latest ones. Gradient boosting learned patterns specific to the earlier period. **Logistic regression is nearly as good on a random split, much more robust over time, and easy to explain**, so it's the model behind the call plan.

![Drivers](output/figures/drivers.png)

The customer-level drivers a marketing team can act on are a previous yes, being retired or a student, and mobile contact (raise the odds); landline contact and a previous no (lower them). Month and economic indicators are in the model but left out of this chart, because they mainly capture *when* the call happened and move together.

## 3. Campaign strategy

Results on 7,961 test customers the model never saw:

| Call the top | Calls | Sign-ups | Share of all sign-ups | Conversion | Calls per sign-up |
|---|---|---|---|---|---|
| 10% | 796 | 406 | 45% | 51.0% | 2.0 |
| 20% | 1,592 | 578 | 64% | 36.3% | 2.8 |
| 30% | 2,388 | 652 | 73% | 27.3% | 3.7 |
| 50% | 3,980 | 736 | 82% | 18.5% | 5.4 |
| Everyone | 7,961 | 897 | 100% | 11.3% | 8.9 |

**Where to stop.** A call is worth making while *probability of a yes × value of a deposit > cost of a call*. The dataset has neither figure, so the notebook shows the stopping point for a range of cost-to-value ratios. For example, at 1:10 the bank would call the top 24% of the list and reach 68% of sign-ups. At 1:20 it would call 61% and reach 87%.

## Recommendations

1. **Sort the call list by model score**, and choose the depth from the budget table. The top 20–30% delivers most of the sign-ups.
2. **Set the cut-off from the bank's own call cost and deposit value** using the break-even rule, not a fixed percentage.
3. **Call previous yes customers first, and use mobile numbers** wherever possible.
4. **Cap repeat calls at about four per customer** in a campaign.
5. **Retrain every campaign, and plan volumes around the rate environment.** The ranking held up over time; the overall response level didn't.

## Limitations and next steps

- The dataset covers one bank in 2008–2010, so the levels won't transfer directly. The method (rank, choose depth by break-even, cap repeats) does.
- No cost or revenue data, so the stopping rule is shown for a range of ratios rather than in dollars.
- Next: calibrate probabilities on recent calls so the break-even rule uses current response levels, and test the call cap as an A/B experiment rather than inferring it from observational data.

## Run it

```bash
pip install -r requirements.txt
# put bank-additional-full.csv from the UCI link above into data/
jupyter notebook notebooks/      # run 01 → 02 → 03
duckdb -c ".read sql/segment_profile.sql"   # optional: the SQL profile on its own
```

The data file is not stored in this repo.

Tools: Python (pandas, scikit-learn, statsmodels, matplotlib), SQL (DuckDB), Jupyter.

Data: Moro, S., Rita, P. & Cortez, P. (2014). Bank Marketing. UCI Machine Learning Repository (CC BY 4.0).

---

*Started as a Master of Business Analytics assignment at Melbourne Business School (2026), then extended with the SQL profiling, model comparison, time-based validation and campaign strategy.*
