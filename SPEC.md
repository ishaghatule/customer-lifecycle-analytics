# Project Spec: customer-lifecycle-analytics

Build a production-grade Python analytics project called `customer-lifecycle-analytics`. This analyzes a synthetic food-delivery marketplace dataset end-to-end: funnel conversion, cohort retention, RFM segmentation, churn prediction, and LTV estimation. Delivered as a Python package + 4 polished analysis notebooks + a Streamlit dashboard.

This is a portfolio project for a Senior Data Scientist role at DoorDash. It must demonstrate expertise in: funnel optimization, cohort analysis, user segmentation, regression models, hypothesis testing, SQL-style data manipulation in pandas, and executive-ready visualization.

---

## PROJECT STRUCTURE

```
customer-lifecycle-analytics/
├── README.md
├── pyproject.toml
├── Makefile
├── .gitignore
├── .github/workflows/ci.yml
├── configs/
│   └── default.yaml
├── src/
│   └── lifecycle/
│       ├── __init__.py
│       ├── data/
│       │   ├── __init__.py
│       │   └── synthetic.py           # Generates realistic marketplace user data
│       ├── funnel/
│       │   ├── __init__.py
│       │   └── analysis.py            # Funnel conversion analysis
│       ├── cohort/
│       │   ├── __init__.py
│       │   └── retention.py           # Cohort retention curves
│       ├── segmentation/
│       │   ├── __init__.py
│       │   ├── rfm.py                 # RFM scoring
│       │   └── clustering.py          # K-Means + profiling
│       ├── churn/
│       │   ├── __init__.py
│       │   ├── features.py            # Churn feature engineering
│       │   └── model.py               # Churn prediction (logistic reg + XGBoost)
│       ├── ltv/
│       │   ├── __init__.py
│       │   └── estimation.py          # BG/NBD + Gamma-Gamma LTV
│       └── utils/
│           ├── __init__.py
│           └── plotting.py            # Shared plotting helpers (consistent style)
├── dashboard/
│   └── app.py                         # Streamlit dashboard
├── notebooks/
│   ├── 01_funnel_analysis.ipynb
│   ├── 02_cohort_retention.ipynb
│   ├── 03_segmentation.ipynb
│   └── 04_churn_and_ltv.ipynb
├── tests/
│   ├── conftest.py
│   ├── test_synthetic.py
│   ├── test_funnel.py
│   ├── test_cohort.py
│   ├── test_segmentation.py
│   └── test_churn.py
└── data/
    └── README.md
```

---

## MODULE SPECS

### `data/synthetic.py` — Synthetic Data Generator

Generate 12 months of realistic food-delivery marketplace data. Function: `generate_dataset(n_users=50000, months=12, seed=42)` returning a dict of DataFrames.

**Users DataFrame** (~50,000 users):
- user_id, signup_date (spread over 12 months, heavier in earlier months), signup_channel (organic: 40%, paid_social: 25%, referral: 20%, paid_search: 15%), city (SF, NYC, Chicago, LA, Austin), device (iOS: 55%, Android: 35%, Web: 10%), first_order_date (nullable — 70% of signups convert), days_to_first_order (exponential distribution, median ~3 days)

**Events DataFrame** (~2M rows):
Track user funnel events with timestamps: app_open, browse_restaurants, add_to_cart, begin_checkout, complete_order. Each step has realistic drop-off rates:
- app_open → browse: 80%
- browse → add_to_cart: 45%
- add_to_cart → checkout: 65%
- checkout → complete: 78%
Drop-off rates should vary by channel and device (paid_search has higher intent, web has lower checkout completion). Include session_id to group events.

**Orders DataFrame** (~500,000 orders):
- order_id, user_id, order_date, restaurant_id (from ~2000 restaurants), subtotal (lognormal, mean $25), delivery_fee, tip, total, discount_amount (occasional promos), delivery_time_minutes (normal, mean 35, std 10), rating (1-5, skewed high), is_first_order boolean
- Order frequency: power-law distribution. Most users order 1-3 times, some power users order 50+. Realistic time patterns — more orders on weekends and dinner hours.
- Churned users stop ordering. Churn rate increases over time but some users reactivate.

**Important**: The data must have realistic patterns:
- Earlier cohorts have more orders (they've been around longer)
- Retention drops steeply in month 1 (~55% retained), then flattens (~30% at month 6, ~22% at month 12)
- Referral users retain better than paid_social users
- Users who order within 3 days of signup retain 2x better than those who take longer
- Seasonal pattern: slight dip in summer, pickup in fall/winter

### `funnel/analysis.py` — Funnel Analysis

Class `FunnelAnalyzer`:
- `compute_funnel(events_df, steps=None)` → DataFrame with step, users, conversion_rate, drop_off_rate
- `funnel_by_segment(events_df, segment_col)` → dict of funnel DataFrames keyed by segment value
- `compare_funnels(funnel_a, funnel_b, step)` → chi-squared test result (stat, p_value, is_significant) comparing conversion at a specific step
- `find_biggest_dropoff(funnel_df)` → returns the step with the highest drop-off and the estimated revenue impact (using avg order value)

### `cohort/retention.py` — Cohort Retention

Class `CohortAnalyzer`:
- `build_cohort_matrix(orders_df, period='M')` → pivot table: rows = signup cohort (month), columns = period number (0, 1, 2...), values = retention rate (% of cohort who ordered in that period)
- `retention_curve(cohort_matrix, cohort=None)` → if cohort specified, return that row; otherwise return average across cohorts with confidence intervals
- `compare_cohorts(cohort_matrix, cohort_a, cohort_b)` → for each period, run a proportions z-test comparing retention
- `fit_retention_model(retention_curve)` → fit shifted beta-geometric model (or log-linear) to the average retention curve, return fitted params and projected retention for months 13-24

### `segmentation/rfm.py` — RFM Scoring

Class `RFMSegmenter`:
- `compute_rfm(orders_df, snapshot_date=None)` → DataFrame with user_id, recency_days, frequency, monetary_avg, R_score (1-5), F_score (1-5), M_score (1-5), rfm_segment (string label)
- Scoring: quintile-based (top 20% = 5, etc.). Recency is inverse (lower recency = higher score).
- Segment labels based on RF scores: "Champions" (R=5,F=5), "Loyal" (R>=3,F>=4), "At Risk" (R<=2,F>=3), "Hibernating" (R<=2,F<=2), "New" (R>=4,F=1), "Promising" (R>=3,F=1-2), etc. At least 8 segment labels.
- `segment_summary(rfm_df)` → aggregated stats per segment: count, pct_of_users, avg_recency, avg_frequency, avg_monetary, total_revenue

### `segmentation/clustering.py` — Behavioral Clustering

Class `BehavioralSegmenter`:
- `prepare_features(orders_df, events_df)` → user-level feature matrix: recency, frequency, monetary, avg_delivery_time, pct_dinner_orders, pct_weekend_orders, avg_rating_given, distinct_restaurants, days_since_signup, orders_per_month
- `find_optimal_k(feature_matrix, k_range=(2,10))` → returns optimal k using silhouette score + elbow method. Returns dict with scores per k.
- `fit(feature_matrix, k)` → fits K-Means (StandardScaler + KMeans pipeline), returns cluster labels
- `profile_clusters(feature_matrix, labels)` → DataFrame showing mean of each feature per cluster + cluster size. Also return which features most differentiate each cluster (highest variance ratio).

### `churn/features.py` — Churn Feature Engineering

Function `build_churn_features(users_df, orders_df, events_df, churn_window_days=30)`:
- Define churn: no order in last `churn_window_days` days AND was previously active (had ≥2 orders)
- Features per user:
  - tenure_days, total_orders, total_spend, avg_order_value, std_order_value
  - days_since_last_order, orders_last_30d, orders_last_60d, orders_last_90d
  - order_frequency (orders per active month), frequency_trend (last 30d freq / prior 30d freq)
  - avg_delivery_time, pct_orders_with_issue (rating ≤ 2), avg_rating
  - distinct_restaurants, pct_reorders_same_restaurant
  - signup_channel (one-hot), device (one-hot), city (one-hot)
  - days_to_first_order, used_promo_on_first_order
- Return X (features DataFrame), y (binary churn label), feature_names list

### `churn/model.py` — Churn Prediction

Class `ChurnPredictor`:
- `fit(X, y, model_type='xgboost')` — supports 'logistic' and 'xgboost'. Does 70/30 stratified train/test split internally. Fits with cross-validation (5-fold).
- `evaluate()` → returns dict: accuracy, precision, recall, f1, auc_roc, auc_pr. Also stores classification_report and confusion_matrix.
- `feature_importance()` → DataFrame of feature_name, importance, rank. For logistic: abs(coefficients). For XGBoost: gain importance.
- `predict_proba(X_new)` → churn probabilities
- `find_optimal_threshold(metric='f1')` → sweeps thresholds 0.1-0.9, returns optimal threshold and metric value
- `shap_summary(X)` → generates SHAP values for XGBoost model, returns SHAP values array (the notebook will visualize this)

### `ltv/estimation.py` — Lifetime Value

Class `LTVEstimator`:
- `fit_bgnbd(orders_df)` → fit BG/NBD model using lifetimes library. Returns model and summary DataFrame with user_id, predicted_purchases_30d, predicted_purchases_90d, predicted_purchases_365d, probability_alive
- `fit_gamma_gamma(orders_df, bgnbd_model)` → fit Gamma-Gamma model for monetary value. Returns model.
- `estimate_ltv(bgnbd_model, gg_model, months=12, discount_rate=0.01)` → returns DataFrame with user_id, predicted_ltv_12m, segment (low/medium/high/whale based on quartiles)
- `ltv_by_segment(ltv_df, segment_col)` → aggregated LTV stats by any segment column (channel, city, rfm_segment, cluster)

### `utils/plotting.py` — Shared Plot Styling

Consistent Plotly-based plotting helpers:
- `COLORS` dict with a clean palette (not default plotly)
- `funnel_chart(funnel_df)` → horizontal funnel bar chart
- `retention_heatmap(cohort_matrix)` → annotated heatmap, blue color scale
- `rfm_treemap(segment_summary_df)` → treemap sized by revenue, colored by avg frequency
- `cluster_radar(profile_df)` → radar/spider chart comparing cluster profiles
- `lift_chart(y_true, y_proba, n_bins=10)` → decile lift chart for churn model
- All plots: clean white background, consistent font, no gridline clutter, publication-ready

### `dashboard/app.py` — Streamlit Dashboard

4 tabs matching the notebooks:

**Tab 1 — Funnel**: funnel visualization by channel and device. Highlight biggest drop-off. Show estimated revenue impact of improving worst step by 5/10/15%.

**Tab 2 — Retention**: cohort retention heatmap. Retention curves with CI bands. Dropdown to compare cohorts by signup_channel. Projected retention from fitted model.

**Tab 3 — Segmentation**: RFM segment treemap. Cluster profiles radar chart. Scatter plot of frequency vs monetary colored by segment. Segment migration over time (how users move between segments month to month).

**Tab 4 — Churn & LTV**: churn model performance metrics (AUC, F1). Feature importance bar chart. LTV distribution histogram. LTV by channel/city bar charts. "At risk high-value users" table (high LTV + high churn probability).

Use `st.cache_data`, `st.metric` cards, `st.columns` layout. Clean and professional.

---

## NOTEBOOKS

Each notebook must tell a story. Use markdown headers and narrative text between code cells explaining what you're doing and why, what the insight is, and what you'd recommend to the business. Write like you're presenting to DoorDash leadership.

**01_funnel_analysis.ipynb**:
- "Where are we losing users in the order funnel?"
- Overall funnel → breakdown by channel → breakdown by device
- Statistical comparison: is paid_search checkout rate significantly better than organic? (chi-squared)
- Revenue impact sizing: "If we improve add-to-cart → checkout by 5%, that's ~$X in annualized revenue"
- Key recommendation callout

**02_cohort_retention.ipynb**:
- "How well do we retain users, and which cohorts perform best?"
- Cohort retention heatmap + retention curves
- Compare by signup_channel: referral vs paid_social retention
- Analyze: does speed-to-first-order predict retention? (split users by days_to_first_order, compare curves)
- Fit retention model, project months 13-24
- Key insight: "Referral users have 15% higher 6-month retention than paid_social. Shifting $X budget from paid_social to referral program would yield Y additional retained users."

**03_segmentation.ipynb**:
- "Who are our most valuable users and how do we target them?"
- RFM scoring + segment distribution
- K-Means clustering with optimal k selection (elbow + silhouette plots)
- Cluster profiles: radar chart + descriptive table
- Cross-reference RFM segments with clusters: do they agree? Where do they differ?
- Actionable segment strategies: "Champions: loyalty program. At Risk: reactivation campaign with $5 credit. New: onboarding nudge sequence."

**04_churn_and_ltv.ipynb**:
- "Can we predict who will churn, and what is each user worth?"
- Churn feature engineering → correlation analysis
- Logistic regression (interpretable baseline) → XGBoost (performance model)
- Model comparison table (AUC, F1, precision, recall)
- SHAP analysis for XGBoost: what drives churn?
- BG/NBD + Gamma-Gamma LTV estimation
- "At Risk High-Value" users: high LTV + high churn probability → prioritize retention spend
- Final recommendation: "Targeting top 500 at-risk high-value users with a personalized retention campaign could save ~$X in annual revenue"

---

## ENGINEERING REQUIREMENTS

- Python 3.10+, type hints on all function signatures
- Google-style docstrings on all public classes and functions
- pyproject.toml with setuptools, deps split into main and [dev]
- Dependencies: numpy, pandas, scipy, scikit-learn, xgboost, lifetimes, plotly, streamlit, shap, pyyaml, pytest, ruff
- Makefile: install, test, lint, format, dashboard, generate-data
- GitHub Actions CI: lint (ruff) + test (pytest) on push/PR
- Tests: >80% coverage on core modules
- numpy random Generator with seeds for reproducibility
- .gitignore: Python, Jupyter, IDE, .env, *.parquet

## README.md

Polished README with:
- Title: "📊 Customer Lifecycle Analytics"
- Badges: python, tests, license
- Problem statement (2 sentences)
- Key features list (6 items)
- Results highlight: "Identified that referral users have 15% higher 6-month retention than paid_social. Churn model achieves 0.87 AUC. Top 500 at-risk high-value users represent $2.1M in annual revenue."
- Quick start (4 commands)
- Notebook descriptions with links
- Tech stack
- MIT license