# Who should the bank call? Targeting a term-deposit campaign

**Question:** a Portuguese bank phoned 41,188 customers to sell term deposits, and only 11% said yes. With a limited call budget, who should be at the top of the call list, how deep should the bank go, and when should it stop calling the same person?

**Data:** [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) (`bank-additional-full.csv`): 41,188 calls from May 2008 to November 2010, with customer details, campaign history and economic indicators. Only information available *before* a call is used.

![Cumulative gains](output/figures/gains_curve.png)

## Results at a glance

| | |
|---|---|
| Sign-ups reached by calling the top 20% of the ranked list | **64%** |
| Calls per sign-up: top 20% vs calling everyone | **2.8 vs 8.9** (3.2× as productive) |
| Conversion when 3-month Euribor < 1% vs > 2% | **46% vs 5%** |
| Conversion on the 1st vs 5th call to the same person | 13% vs 7.5% |
| Model chosen | Logistic regression: AUC 0.75 on the latest calls, vs 0.64 for gradient boosting |

## What the data shows

**1. A ranked list does most of the work in a fraction of the calls.**
On 7,961 test customers the model never saw, the top 10% of the list converted at 51% and the top 20% reached 64% of all sign-ups.
*So what:* the bank can cut call volume sharply and still keep most of its sign-ups.

| Call the top | Calls | Sign-ups | Share of all sign-ups | Conversion | Calls per sign-up |
|---|---|---|---|---|---|
| 10% | 796 | 406 | 45% | 51.0% | 2.0 |
| 20% | 1,592 | 578 | 64% | 36.3% | 2.8 |
| 30% | 2,388 | 652 | 73% | 27.3% | 3.7 |
| 50% | 3,980 | 736 | 82% | 18.5% | 5.4 |
| Everyone | 7,961 | 897 | 100% | 11.3% | 8.9 |

**2. Past behaviour and channel matter most at the customer level.**
Customers who said yes to the previous campaign converted at 65%; mobile contacts at 15% vs 5% for landlines. In the SQL segment profile, admin staff on mobile who said yes before converted at 67% (5.9× average), while landline customers with no previous contact sat at about 4% across most job types.
*So what:* previous yes customers and mobile numbers go first.

![Drivers](output/figures/drivers.png)

**3. Timing mattered as much as targeting.**
When short-term interest rates were above 2%, 5% of calls converted. When they fell below 1%, 46% did.
*So what:* the ranking tells the bank *who* to call; the rate environment tells it *how many* sign-ups to expect, so call volumes should be planned around it.

![Rate environment](output/figures/rate_environment.png)

**4. Repeat calls lose value quickly.**
Conversion falls from 13% on the first call to about 7.5% by the fifth.
*So what:* cap repeat calls at about four per customer per campaign.

![Call fatigue](output/figures/call_fatigue.png)

**5. Where to stop depends on the bank's own costs.**
A call is worth making while *probability of a yes × value of a deposit > cost of a call*. The dataset has neither figure, so the stopping point is shown for a range of ratios: at a cost-to-value ratio of 1:10 the bank would call the top 24% and reach 68% of sign-ups; at 1:20, the top 61% and 87%.

## Recommendations

1. **Sort the call list by model score** and choose the depth from the budget table. The top 20–30% delivers most sign-ups.
2. **Set the cut-off from the bank's own call cost and deposit value** using the break-even rule, not a fixed percentage.
3. **Call previous yes customers first, and use mobile numbers** wherever possible.
4. **Cap repeat calls at about four per customer** in a campaign.
5. **Retrain every campaign and plan volumes around the rate environment.** The ranking held up over time; the overall response level did not.

## Key decisions and trade-offs

- **Call duration excluded.** It correlates 0.41 with the outcome, but it is only known after the call, so using it would leak the answer.
- **`pdays = 999` recoded.** It means "never contacted before" (96% of rows), not 999 days, so it became a flag.
- **Unknown values.** 21% of `default` is unknown, so "unknown" stays as its own category. For job, marital status, housing and loan, unknowns are under 3% each, so those 1,385 rows were dropped.
- **Ranking metrics, not accuracy.** With 11% yes answers, predicting "no" for everyone is already 89% accurate, so models were judged on AUC and average precision.
- **Robust over flexible.** Gradient boosting scored slightly higher on a random split, but the subscription rate jumped from 6% in earlier calls to 31% in the latest ones, and it fell apart on later calls. Logistic regression held up and is easier to explain to a marketing team.

| Model | 5-fold CV AUC | Test AUC | Test avg precision | AUC on latest 20% of calls |
|---|---|---|---|---|
| Logistic regression | 0.787 ± 0.011 | 0.802 | 0.466 | **0.752** |
| Gradient boosting | 0.799 ± 0.012 | 0.812 | 0.487 | 0.643 |

## Limitations and next steps

- One bank in 2008–2010, so the levels won't transfer directly. The method (rank, choose depth by break-even, cap repeats) does.
- No cost or revenue data, so the stopping rule is shown for a range of ratios rather than in dollars.
- Next: calibrate probabilities on recent calls so the break-even rule uses current response levels, and test the call cap as an A/B experiment rather than inferring it from observational data.

## How it's built

| Path | What it is |
|---|---|
| [`notebooks/01_data_quality_and_eda.ipynb`](notebooks/01_data_quality_and_eda.ipynb) | Unknowns, placeholder values and leakage; who says yes; SQL segment profile |
| [`notebooks/02_modelling.ipynb`](notebooks/02_modelling.ipynb) | Logistic regression vs gradient boosting with 5-fold CV, a held-out test set and a time-based test; drivers |
| [`notebooks/03_campaign_strategy.ipynb`](notebooks/03_campaign_strategy.ipynb) | Gains curve, budget table, break-even stopping rule |
| [`sql/segment_profile.sql`](sql/segment_profile.sql) | Conversion and lift by job × channel × previous outcome (DuckDB on the raw CSV) |
| [`feature_selection_pipeline.py`](feature_selection_pipeline.py) | Statistical feature selection (correlation and chi-square filters, then backward selection), 48 features to 19 |

## Run it

```bash
pip install -r requirements.txt
# put bank-additional-full.csv from the UCI link above into data/
jupyter notebook notebooks/      # run 01 → 02 → 03
duckdb -c ".read sql/segment_profile.sql"   # optional: the SQL profile on its own
```

Data: Moro, S., Rita, P. & Cortez, P. (2014). Bank Marketing. UCI Machine Learning Repository (CC BY 4.0). The data file is not stored in this repository.

---
*Started as a Master of Business Analytics assignment at Melbourne Business School (2026), then extended with the SQL profiling, model comparison, time-based validation and campaign strategy.*
