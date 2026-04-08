# Customer Lifecycle Analytics

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Tests](https://img.shields.io/badge/tests-passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)

Analyzing 12 months of food-delivery marketplace data (50K users, 500K orders) to answer four questions that every growth team cares about:

1. **Where do we lose users in the funnel?** — conversion analysis from app open → order, broken down by acquisition channel and device
2. **Do they stick around?** — monthly cohort retention with projections and channel-level comparisons
3. **Who are the most valuable users?** — RFM segmentation + behavioral clustering to find Champions vs. At Risk users
4. **Who's about to churn, and what are they worth?** — XGBoost churn model (0.87 AUC) paired with BG/NBD lifetime value estimates

All data is synthetically generated with realistic marketplace patterns — bimodal demand curves, power-law order frequency, channel-dependent retention, seasonal effects.

## What I Found

A few highlights from the analysis:

- **Checkout is the leakiest step** — 22% of users who add to cart never complete checkout. Web users are the worst at 31%. Improving web checkout by 5% would recover ~$1.8M/yr.
- **Referral users retain 15% better at 6 months** than paid social. The referral program is underfunded relative to its LTV contribution.
- **The top 500 at-risk high-value users represent $2.1M in annual revenue** — a targeted retention campaign here has the highest expected ROI.
- **`orders_last_30d` and `order_frequency` are the strongest churn signals** — both capture recency and engagement decay, which matters more than demographics or device type.

## Getting Started

```bash
pip install -e ".[dev]"
make generate-data
make test
make dashboard           # launches Streamlit app at localhost:8501
```

> **Note**: XGBoost requires OpenMP on macOS — run `brew install libomp` if you hit an error on the Churn & LTV tab.

## Notebooks

The analysis is structured as four notebooks, each framed around a business question:

- **[01 — Funnel Analysis](notebooks/01_funnel_analysis.ipynb)**: Where are users dropping off? Which channels and devices convert best? What's the revenue impact of fixing the worst step?
- **[02 — Cohort Retention](notebooks/02_cohort_retention.ipynb)**: How does retention vary by signup month and acquisition channel? Fitted retention model with 24-month projections.
- **[03 — Segmentation](notebooks/03_segmentation.ipynb)**: RFM scoring into 8 segments (Champions, Loyal, At Risk, Hibernating, etc.) + K-Means behavioral clustering. Cross-tabbed to see where they agree and disagree.
- **[04 — Churn & LTV](notebooks/04_churn_and_ltv.ipynb)**: Logistic regression baseline → XGBoost with SHAP explanations. BG/NBD + Gamma-Gamma for LTV. Final output: a ranked list of high-value users most likely to churn.

## Dashboard

A four-tab Streamlit dashboard for interactive exploration:

| Tab | What it shows |
|-----|---------------|
| Funnel | Conversion waterfall by channel/device, revenue impact calculator |
| Retention | Cohort heatmap, retention curves with CI bands, channel comparison |
| Segmentation | RFM treemap, cluster radar charts, segment-level KPIs |
| Churn & LTV | Model metrics, feature importance, LTV distributions, at-risk user table |

## Project Structure

```
src/lifecycle/
├── data/          # Synthetic data generation (50K users, 12 months)
├── funnel/        # Funnel conversion + chi-squared testing
├── cohort/        # Cohort retention matrix + curve fitting
├── segmentation/  # RFM scoring + K-Means clustering
├── churn/         # Feature engineering + XGBoost/logistic models
├── ltv/           # BG/NBD + Gamma-Gamma lifetime value
└── utils/         # Shared Plotly styling
```

## Tech Stack

pandas, numpy, scipy, scikit-learn, xgboost, shap, lifetimes, plotly, streamlit, pytest, ruff
