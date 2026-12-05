# Who should the bank call? Scoring customers for a term-deposit campaign

A Python pipeline that predicts how likely each bank customer is to open a term deposit, then sorts customers into four call-priority tiers a marketing team can act on.

## The business question

A Portuguese bank ran phone campaigns to sell term deposits. Only about 11% of the people it called said yes, so most calls were wasted. The question:

> If the team can only make a limited number of calls, who should be at the top of the list, and how much better is that than calling at random?

Data: the [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing), with 41,188 calls and 20 customer, campaign and economic fields.

## Results

Tested on 7,961 customers the model had never seen:

| Tier | Customers | Actually subscribed | Share of all subscribers | Calls per sale |
|---|---|---|---|---|
| High (top 10%) | 797 | **51%** | 45% | 2.0 |
| Medium-High (next 15%) | 1,224 | 17% | 23% | 6.0 |
| Medium-Low | 1,977 | 6% | 14% | 16.1 |
| Low (bottom 50%) | 3,963 | 4% | 18% | 24.3 |
| Everyone | 7,961 | 11% | 100% | 8.9 |

- **Calling only the top 10% reaches 45% of all subscribers** with a tenth of the calls. About one in two calls converts, compared with one in nine when calling everyone.
- **Calling the top 25% reaches 68% of subscribers** with a quarter of the calls.
- The model separates likely and unlikely customers reasonably well (test AUC 0.80).

![Subscription rate by tier](output/customer_segmentation.png)

## What I'd recommend to the marketing team

- **Tight budget:** call the High tier only. Each sale takes about 2 calls instead of 9.
- **Normal budget:** add Medium-High. That captures two-thirds of the likely sign-ups with a quarter of the call list.
- **Don't cold-call the bottom half.** It produces 18% of sign-ups but takes 50% of the calls. Use cheaper channels such as email for these customers.
- **Who converts:** students (31%) and retirees (25%) subscribe far more often than blue-collar customers (7%). So do people who said yes to an earlier campaign. These are good segments to tailor the call script to.

![Subscription rate by job](output/plot1.png)

## Approach

1. **Exploration and cleaning.** I audited the "unknown" values in every column and removed 1,385 rows with unknowns in job, marital status, housing or loan. I dropped call `duration` because it's only known *after* the call, so using it would leak the answer into the model.
2. **Feature selection on training data only** (stratified 80/20 split):
   - numeric features with weak correlation to the outcome (|r| < 0.10) were dropped, and so was the weaker feature of any highly correlated pair;
   - categorical features were kept only if a chi-square test showed a real link to the outcome (p ≤ 0.05);
   - backward selection on a logistic regression then cut the list from 48 to 19 features.
3. **Model.** A logistic regression. With 19 features it performs almost the same as with all 48 (accuracy 0.899 vs 0.900, precision 0.63 vs 0.65), and it's much easier to explain to a marketing manager.
4. **Tiers.** Customers are ranked by predicted probability and split at the 50th, 75th and 90th percentiles. I used percentiles rather than a fixed 0.5 cut-off because, with only 11% yes answers, almost nobody scores above 0.5.
5. **Checking the tiers against what actually happened.** For each tier, I compared the prediction with the real outcome on the test set (the table above).

## What was hard

- **Leakage.** The single strongest predictor in the raw data, call duration, can't be used: you don't know how long a call will last before you make it.
- **Class imbalance.** I chose not to rebalance the classes (with SMOTE or class weights), so that predicted probabilities stay close to the real 11% rate. That keeps the ranking honest, but it means the model's "yes/no" output at 0.5 has low recall (24%). The tiers, not the yes/no flag, are what the team should use.
- **A bug I found and fixed.** Customer IDs in the output file were the row numbers *after* the unknown rows were dropped, so they didn't match the original customer list. The pipeline now keeps the original row number, and the tier check above uses it.

## What I'd improve next

- Add the cost of a call and the value of a deposit, so the cut-off is set where profit is highest rather than at a fixed percentile.
- Compare against a tree-based model (e.g. gradient boosting) to see whether better ranking is worth the loss in explainability.
- Split by time (train on earlier months, test on later ones), since economic conditions changed during the campaign.

## Tools

Python: pandas, scikit-learn, statsmodels, SciPy, matplotlib.

## Run it yourself

```bash
pip install -r requirements.txt
# download bank-additional-full.csv from the UCI link above into data/
python code.py
```

Outputs go to `output/`: the charts, `analysis_report.txt` and `customer_recommendations.csv` (one row per test customer, with probability, tier and recommended action). The data file isn't stored in this repo.

```
code.py            full pipeline: exploration → feature selection → model → tiers
data/              put the UCI CSV here
output/            charts (report and CSV are generated when you run it)
```

Data: Moro, S., Rita, P. & Cortez, P. (2014). Bank Marketing. UCI Machine Learning Repository (CC BY 4.0).
