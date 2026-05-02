## Repository Structure
powerco-churn-prediction/
│
├── data/
│   ├── client_data.csv                  # Raw historical customer data
│   ├── price_data.csv                   # Raw historical pricing data
│   ├── clean_data_after_eda.csv         # Cleaned dataset post-EDA
│   └── data_for_predictions.csv        # Final feature-engineered dataset
│
├── notebooks/
│   ├── BCG_EDA_Churn_Analysis.ipynb     # Step 2: Exploratory Data Analysis
│   └── BCG_Churn_RandomForest.ipynb     # Step 4: Model training & evaluation
│
├── scripts/
│   └── feature_engineering.py          # Step 3: Feature engineering pipeline
│
├── outputs/
│   ├── engineered_features.csv         # Output of feature engineering
│   ├── confusion_matrix.png
│   ├── roc_pr_curves.png
│   ├── feature_importance.png
│   ├── probability_distribution.png
│   └── PowerCo_Executive_Abstract.pdf  # Steering committee summary slide
│
└── README.md

---

## Project Workflow

The project follows a four-step data science pipeline:

### Step 1 — Business Understanding & Data Receipt
Reviewed three client datasets:
- **Historical customer data** — usage, margins, contract dates, forecasts (14,606 SME customers)
- **Historical pricing data** — variable and fixed prices across off-peak, peak, and mid-peak periods (193,002 records)
- **Churn indicator** — whether each customer churned within the next 3 months

### Step 2 — Exploratory Data Analysis (`BCG_EDA_Churn_Analysis.ipynb`)
- Profiled data types, missing values, and descriptive statistics across both datasets
- Identified a **9.7% churn rate** — significant class imbalance requiring attention in modelling
- Found consumption columns are highly right-skewed (log transformation required)
- Observed that `channel_sales`, `has_gas`, and margin features show meaningful variation by churn status
- Analysed price trends over time across all pricing periods

### Step 3 — Feature Engineering (`feature_engineering.py`)
Expanded from 44 → 68 features across five categories:

| Category | Features Created |
|---|---|
| Date-derived | `tenure_days`, `days_to_end`, `days_to_renewal`, `contract_ending_soon`, `recently_modified` |
| Consumption | `gas_consumption_ratio`, `cons_last_month_vs_avg`, `forecast_vs_actual_ratio` |
| Margin & Revenue | `margin_per_pow`, `net_margin_per_product`, `meter_rent_to_margin`, `est_annual_energy_cost` |
| Price sensitivity | `price_spread_peak_offpeak`, `max_6m_price_change`, `max_year_price_change`, `has_price_decrease` |
| Log transforms | `log_cons_12m`, `log_net_margin`, `log_margin_gross_pow_ele`, and 6 others |

Categorical columns (`channel_sales`, `origin_up`) were encoded using **frequency encoding** and **target (churn rate) encoding**.

### Step 4 — Modelling & Evaluation (`BCG_Churn_RandomForest.ipynb`)
Trained a **Random Forest Classifier** with:
- Stratified 75/25 train-test split
- `class_weight='balanced'` to handle the 9:1 class imbalance
- 5-fold stratified cross-validation to confirm stability

**Test set results:**

| Metric | Score |
|---|---|
| Accuracy | 90.5% |
| ROC-AUC | 0.706 |
| PR-AUC | 0.299 |
| Precision | 54.8% |
| Recall | 13.0% |
| F1 Score | 0.210 |

> Note: Accuracy is misleading here due to class imbalance. ROC-AUC (0.706 vs 0.500 baseline) and PR-AUC (0.299 vs 0.097 baseline) are the more meaningful metrics.

**Top churn predictors:** `margin_net_pow_ele`, `margin_gross_pow_ele`, `cons_12m`, `forecast_meter_rent_12m`, `net_margin`, `months_activ`

---

## Key Findings

1. **Margin is the strongest churn signal** — low-margin customers are disproportionately likely to leave, outperforming price-change features as a standalone predictor.
2. **Price sensitivity is real but secondary** — year-on-year off-peak price changes do appear in the top predictors, partially confirming the central hypothesis.
3. **Contract timing creates a churn window** — customers near renewal or with recently modified products show elevated risk, indicating a ~90-day intervention window.
4. **Single-product customers churn ~2× more** — cross-sell is an under-exploited retention lever.
5. **Gas customers are stickier** — dual-fuel customers churn at a lower rate, suggesting multi-product engagement builds switching costs.

---

## Business Recommendation

Deploy the model to generate monthly churn risk scores across the SME portfolio. Prioritise the **top 200–300 highest-risk customers** for proactive retention offers (targeted discounts or contract incentives), focusing on the 90-day window before renewal.

Estimated impact: retaining 25–35% of at-risk churners would protect **~EUR 85K–125K in annual revenue** — substantially exceeding the cost of targeted discount campaigns.

---

## Setup & Usage

### Requirements

```bash
pip install pandas numpy matplotlib seaborn scikit-learn reportlab jupyter
```

### Run the pipeline

```bash
# 1. Exploratory Data Analysis
jupyter notebook notebooks/BCG_EDA_Churn_Analysis.ipynb

# 2. Feature Engineering
python scripts/feature_engineering.py

# 3. Model Training & Evaluation
jupyter notebook notebooks/BCG_Churn_RandomForest.ipynb
```

---

## Notes on Data

All customer and company identifiers in the dataset are hashed. The `id` column links the client and price datasets and is dropped before modelling. The dataset reflects a snapshot of PowerCo's SME portfolio circa 2015–2016.

---

## Author

Completed as part of the BCG X Data Science Job Simulation on Forage.
