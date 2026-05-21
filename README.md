# bank-marketing-customer-segmentation
A feature selection and customer segmentation pipeline that scores bank customers by their likelihood to subscribe to a term deposit — enabling smarter, more efficient marketing campaigns.

## 📌 Project Overview
Banks collect extensive customer data but cannot afford to contact everyone. Cold-calling all customers wastes time and budget on people who are unlikely to subscribe. This project addresses that problem by building a logistic regression model that predicts each customer's subscription probability, then segments customers into four actionable tiers so marketing teams can prioritise outreach with confidence.
The project uses the UCI [Bank Marketing Dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing), which contains records from direct marketing campaigns run by a Portuguese bank.

## ⚙️ Pipeline Overview
The code is structured in two parts.
### Part 1 — Exploratory Data Analysis
- Dataset shape, column types, and missing value audit
- Detection and reporting of "unknown" string values across categorical columns
- Subscription success rate analysis across four variables: job, marital, education, and housing
- Two visualisations:
  - Horizontal bar chart: success rate by job category ![Customer Segmentation](output/plot1.png)
  - Grouped bar chart: success rate by education level and housing loan status ![Customer Segmentation](output/plot2.png)

### Part 2 — Feature Selection & Segmentation Pipeline
**Step 1: Data Cleaning & Train/Test Split**
- Rows with "unknown" values in job, marital, housing, or loan were removed
- "duration" was excluded to prevent data leakage (it is measured after the call ends)
- Stratified 80/20 train/test split preserves the original 11% positive-class ratio

**Step 2: Feature Selection (Training Data Only)**
All selection decisions are made on the training set only, the test set is never seen during this process.

Numeric features — two-stage filter:
1. Pearson correlation with target: features with |r| < 0.10 are dropped
2. Multicollinearity check: if two features have |r| > 0.80 with each other, the one with weaker target correlation is dropped

Categorical features:
Chi-square test (p ≤ 0.05): only features with a statistically significant association with the target are kept

**Step 3: One-Hot Encoding**
One-hot encoding was fitted on the training set only. The test set was then aligned to the same columns (unseen categories filled with 0), preventing any test data from influencing the encoding.

**Step 4: Backward Selection**
Starting with all post-encoding features, the pipeline iteratively removed the feature with the highest p-value from a logistic regression until all remaining features had p ≤ 0.05. This reduced the feature set to 19 final features.
Final features: "pdays", "cons.price.idx", "nr.employed", plus 16 one-hot encoded dummies across job, default, contact, month, day_of_week, and poutcome.

**Step 5: Model Training & Evaluation**
| Metric  | Baseline (48 features) | Final (19 features) | Δ |
| ------------- | ------------- | ------------- | ------------- |
| Accuracy | 0.9006 | 0.8989 | -0.0018 |
| Precision | 0.6688 | 0.6345 | -0.0343 |
| Recall | 0.2341 | 0.2419 | +0.0078 |
| F1 | 0.3468 | 0.3503 | +0.0035 |

The final model achieves nearly identical performance with 60% fewer features — a meaningful gain in simplicity, interpretability, and operational efficiency.

**Note on class imbalance**: Balancing techniques (SMOTE, class weights, etc.) were deliberately not applied. The goal is to rank customers by their true likelihood of subscribing, which requires predicted probabilities to reflect real-world class prevalence (~11% yes). Artificially balancing the classes would inflate predicted probabilities and make it harder to distinguish high-potential from medium-potential customers when tiering.

## 🎯 Customer Segmentation — The Tier System
Customers are segmented into four tiers based on their predicted subscription probability, using percentile-based thresholds calculated from the test set:
| Tier  | Threshold | Recommended Action |
| ------------- | ------------- | ------------- |
| 🟢 High | Top 10% (≥ P90) | Call |
| 🔵 Medium-High | P75 – P90 | Call if budget permits |
| 🟡 Medium-Low | P50 – P75 | Lower priority |
| 🔴 Low | Bottom 50% | Do Not Call |

Percentile-based thresholds were chosen deliberately — because predicted probabilities cluster around the mean in an imbalanced dataset, fixed cutoffs (e.g. 0.5) would be meaningless. Percentiles guarantee a meaningful split regardless of the absolute probability scale.
The pipeline outputs a customer_recommendations.csv file with each customer's predicted probability, tier assignment, and recommended action — ready to hand to a marketing team.

## 💼 Business Value
To illustrate the impact: in a bank with 10,000 new customers, this pipeline would direct the marketing team to call only ~1,000 customers in the High tier rather than all 10,000. In the test set, the High tier contained just 797 out of 7,961 customers (~10%) — a dramatic reduction in wasted outreach.
The tiering system is also intentionally flexible. A manager can adjust which tiers receive calls based on available budget:
- Tight budget → High tier only
- More resources → extend to Medium-High
- Threshold cutoffs can be tuned to match any campaign strategy

This replaces subjective judgment ("who should we call?") with a transparent, data-driven framework.

### 🎓 Academic Context
Built as a school project for the Master of Business Analytics program of Melbourne Business School, 2026. This project was developed with AI-assisted code generation, reflecting modern analytics workflows where the ability to effectively prompt, evaluate, and validate AI-generated output is itself a core skill.
