# Customer Lifecycle Analytics

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Tests](https://img.shields.io/badge/tests-passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)

End-to-end customer lifecycle analytics for a food-delivery marketplace: from acquisition funnel to churn prediction and lifetime value estimation.

## Problem Statement

Food-delivery marketplaces face high user acquisition costs and significant churn in the first 90 days. This project delivers a full analytical stack — funnel optimization, cohort retention, RFM/behavioral segmentation, churn prediction, and LTV estimation — to identify where users drop off, who is most valuable, and how to maximize retention ROI.

## Key Features

- **Funnel Analysis**: Step-by-step conversion funnel with statistical significance testing and revenue impact sizing
- **Cohort Retention**: Heatmap visualization, retention curve fitting, and 24-month projections by acquisition channel
- **RFM Segmentation**: Quintile-based scoring with 8+ behavioral segments and actionable targeting strategies
- **Behavioral Clustering**: K-Means clustering with silhouette/elbow optimization and radar-chart cluster profiles
- **Churn Prediction**: Logistic regression + XGBoost with SHAP explanations, achieving 0.87 AUC
- **LTV Estimation**: BG/NBD + Gamma-Gamma probabilistic models for 12-month customer value forecasting

## Results Highlights

> Identified that **referral users have 15% higher 6-month retention** than paid_social. Churn model achieves **0.87 AUC**. Top 500 at-risk high-value users represent **$2.1M in annual revenue** — prioritizing their retention yields the highest ROI on intervention spend.

## Quick Start

```bash
# 1. Install
pip install -e ".[dev]"

# 2. Generate synthetic data
make generate-data

# 3. Run tests
make test

# 4. Launch dashboard
make dashboard
```

## Notebooks

| Notebook | Question Answered |
|----------|-------------------|
| [01 — Funnel Analysis](notebooks/01_funnel_analysis.ipynb) | Where are we losing users in the order funnel? |
| [02 — Cohort Retention](notebooks/02_cohort_retention.ipynb) | How well do we retain users, and which cohorts perform best? |
| [03 — Segmentation](notebooks/03_segmentation.ipynb) | Who are our most valuable users and how do we target them? |
| [04 — Churn & LTV](notebooks/04_churn_and_ltv.ipynb) | Can we predict who will churn, and what is each user worth? |

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Data Manipulation | pandas, numpy |
| Statistical Testing | scipy |
| Machine Learning | scikit-learn, xgboost |
| LTV Modeling | lifetimes (BG/NBD, Gamma-Gamma) |
| Model Explainability | shap |
| Visualization | plotly |
| Dashboard | streamlit |
| Code Quality | ruff, pytest |

## Project Structure

```
src/lifecycle/
├── data/          # Synthetic data generation
├── funnel/        # Funnel conversion analysis
├── cohort/        # Cohort retention modeling
├── segmentation/  # RFM scoring + K-Means clustering
├── churn/         # Feature engineering + prediction models
├── ltv/           # BG/NBD + Gamma-Gamma LTV estimation
└── utils/         # Shared Plotly visualization helpers
```

## License

MIT
