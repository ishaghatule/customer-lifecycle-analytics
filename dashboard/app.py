"""Streamlit dashboard for Customer Lifecycle Analytics.

Four tabs covering the full analytics story:
1. Funnel Analysis — where are we losing users?
2. Cohort Retention — how well do we retain?
3. Segmentation — who are our most valuable users?
4. Churn & LTV — who will churn and what are they worth?
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Customer Lifecycle Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_PATH = Path(__file__).parent.parent / "data" / "dataset.pkl"


@st.cache_data(show_spinner="Generating synthetic dataset...")
def load_data() -> dict:
    """Load or generate the analytics dataset."""
    if DATA_PATH.exists():
        with open(DATA_PATH, "rb") as f:
            return pickle.load(f)

    from lifecycle.data.synthetic import generate_dataset

    data = generate_dataset(n_users=50000, months=12, seed=42)
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(DATA_PATH, "wb") as f:
        pickle.dump(data, f)
    return data


@st.cache_data(show_spinner="Running funnel analysis...")
def run_funnel(_data: dict) -> dict:
    from lifecycle.funnel.analysis import FunnelAnalyzer

    analyzer = FunnelAnalyzer()
    events_df = _data["events"]
    funnel_df = analyzer.compute_funnel(events_df)
    by_channel = analyzer.funnel_by_segment(events_df, "channel")
    by_device = analyzer.funnel_by_segment(events_df, "device")
    dropoff = analyzer.find_biggest_dropoff(funnel_df)
    improvement = analyzer.revenue_impact_of_improvement(funnel_df, dropoff.step)
    return {
        "funnel": funnel_df,
        "by_channel": by_channel,
        "by_device": by_device,
        "dropoff": dropoff,
        "improvement": improvement,
    }


@st.cache_data(show_spinner="Building cohort matrix...")
def run_cohort(_data: dict) -> dict:
    from lifecycle.cohort.retention import CohortAnalyzer

    analyzer = CohortAnalyzer()
    matrix = analyzer.build_cohort_matrix(_data["orders"])
    avg_curve = analyzer.retention_curve(matrix)
    model_result = analyzer.fit_retention_model(avg_curve)
    return {"matrix": matrix, "avg_curve": avg_curve, "model_result": model_result}


@st.cache_data(show_spinner="Computing RFM segments...")
def run_segmentation(_data: dict) -> dict:
    from lifecycle.segmentation.rfm import RFMSegmenter
    from lifecycle.segmentation.clustering import BehavioralSegmenter

    rfm = RFMSegmenter()
    rfm_df = rfm.compute_rfm(_data["orders"])
    summary = rfm.segment_summary(rfm_df)

    seg = BehavioralSegmenter()
    features = seg.prepare_features(_data["orders"])
    labels = seg.fit(features, k=4)
    profile = seg.profile_clusters(features, labels)

    return {"rfm_df": rfm_df, "summary": summary, "features": features, "labels": labels, "profile": profile}


@st.cache_data(show_spinner="Training churn model and estimating LTV...")
def run_churn_ltv(_data: dict) -> dict:
    from lifecycle.churn.features import build_churn_features
    from lifecycle.churn.model import ChurnPredictor
    from lifecycle.ltv.estimation import LTVEstimator

    X, y, feat_names = build_churn_features(_data["users"], _data["orders"])
    predictor = ChurnPredictor()
    predictor.fit(X, y, model_type="xgboost")
    metrics = predictor.evaluate()
    importance = predictor.feature_importance()

    estimator = LTVEstimator()
    bgnbd, _ = estimator.fit_bgnbd(_data["orders"])
    gg_model = estimator.fit_gamma_gamma(_data["orders"], bgnbd)
    ltv_df = estimator.estimate_ltv(bgnbd, gg_model)

    churn_proba = predictor.predict_proba(X)
    churn_df = pd.DataFrame({"user_id": X.index, "churn_probability": churn_proba})
    at_risk = churn_df.merge(ltv_df[["user_id", "predicted_ltv_12m"]], on="user_id", how="inner")
    ltv_p75 = at_risk["predicted_ltv_12m"].quantile(0.75)
    at_risk_hv = at_risk[
        (at_risk["churn_probability"] > 0.6) & (at_risk["predicted_ltv_12m"] > ltv_p75)
    ].sort_values("predicted_ltv_12m", ascending=False).head(50)

    return {
        "metrics": metrics, "importance": importance, "ltv_df": ltv_df,
        "at_risk_hv": at_risk_hv, "churn_df": churn_df,
    }


def main() -> None:
    """Render the Streamlit dashboard."""
    st.title("📊 Customer Lifecycle Analytics")
    st.caption("Food-delivery marketplace | 50K users | 12 months of synthetic data")

    data = load_data()
    users_df = data["users"]
    orders_df = data["orders"]

    with st.sidebar:
        st.header("Dataset Overview")
        st.metric("Total Users", f"{len(users_df):,}")
        st.metric("Total Orders", f"{len(orders_df):,}")
        converted = users_df["first_order_date"].notna().sum()
        st.metric("Converted Users", f"{converted:,}")
        st.metric("Conversion Rate", f"{converted / len(users_df):.1%}")
        if not orders_df.empty:
            st.metric("Avg Order Value", f"${orders_df['total'].mean():.2f}")
        st.divider()
        st.caption("Synthetic data · Portfolio project")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["🔽 Funnel", "📈 Retention", "🎯 Segmentation", "⚠️ Churn & LTV"]
    )

    # ------------------------------------------------------------------
    # Tab 1: Funnel
    # ------------------------------------------------------------------
    with tab1:
        st.header("Funnel Analysis")
        st.caption("Where are we losing users in the order funnel?")

        try:
            fa = run_funnel(data)
        except Exception as e:
            st.error(f"Funnel analysis failed: {e}")
            st.stop()

        from lifecycle.utils.plotting import funnel_chart

        funnel_df = fa["funnel"]
        top = int(funnel_df["users"].iloc[0])
        bottom = int(funnel_df["users"].iloc[-1])

        col1, col2, col3 = st.columns(3)
        col1.metric("Top of Funnel", f"{top:,}")
        col2.metric("Orders Completed", f"{bottom:,}")
        col3.metric("End-to-End Conv.", f"{bottom / top:.1%}")

        st.subheader("Overall Funnel")
        st.plotly_chart(funnel_chart(funnel_df), use_container_width=True)

        dropoff = fa["dropoff"]
        st.warning(
            f"**Biggest drop-off:** {dropoff.from_step} → {dropoff.step} "
            f"({dropoff.drop_off_rate:.1%} drop, {dropoff.users_lost:,} users). "
            f"Annual revenue impact: **${dropoff.revenue_impact:,.0f}**"
        )

        st.subheader("Revenue Impact of Improving Worst Step")
        st.dataframe(fa["improvement"], use_container_width=True)

        st.subheader("Funnel by Acquisition Channel")
        channels = list(fa["by_channel"].keys())
        col1, col2 = st.columns(2)
        sel_ch = col1.selectbox("Channel", options=channels)
        if sel_ch:
            st.plotly_chart(
                funnel_chart(fa["by_channel"][sel_ch], title=f"Funnel — {sel_ch}"),
                use_container_width=True,
            )

        cols = st.columns(min(4, len(channels)))
        for i, ch in enumerate(channels):
            ch_f = fa["by_channel"][ch]
            t = int(ch_f["users"].iloc[0])
            b = int(ch_f["users"].iloc[-1])
            cols[i % len(cols)].metric(ch, f"{b / t:.1%}", f"{t:,} users")

    # ------------------------------------------------------------------
    # Tab 2: Retention
    # ------------------------------------------------------------------
    with tab2:
        st.header("Cohort Retention")
        st.caption("How well do we retain users, and which cohorts perform best?")

        try:
            ca = run_cohort(data)
        except Exception as e:
            st.error(f"Cohort analysis failed: {e}")
            st.stop()

        from lifecycle.utils.plotting import retention_heatmap

        matrix = ca["matrix"]
        avg_curve = ca["avg_curve"]
        model_result = ca["model_result"]

        col1, col2, col3 = st.columns(3)
        if len(avg_curve) > 1:
            m1 = float(avg_curve.iloc[1]["retention"])
            m6 = float(avg_curve.iloc[min(6, len(avg_curve) - 1)]["retention"])
            col1.metric("Month-1 Retention", f"{m1:.1%}")
            col2.metric("Month-6 Retention", f"{m6:.1%}")
        col3.metric("Model R²", f"{model_result.r_squared:.3f}")

        st.subheader("Cohort Retention Heatmap")
        st.plotly_chart(retention_heatmap(matrix), use_container_width=True)

        st.subheader("Average Retention Curve with 95% CI")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=avg_curve["period"], y=avg_curve["retention"],
            mode="lines+markers", name="Observed",
            line=dict(color="#2563EB", width=3),
        ))
        fig.add_trace(go.Scatter(
            x=list(avg_curve["period"]) + list(avg_curve["period"])[::-1],
            y=list(avg_curve["ci_upper"]) + list(avg_curve["ci_lower"])[::-1],
            fill="toself", fillcolor="rgba(37,99,235,0.1)",
            line=dict(color="rgba(255,255,255,0)"), name="95% CI",
        ))
        if len(model_result.projected_values) > 0:
            n_obs = len(avg_curve)
            proj_p = list(range(n_obs, n_obs + len(model_result.projected_values)))
            fig.add_trace(go.Scatter(
                x=proj_p, y=model_result.projected_values.tolist(),
                mode="lines", line=dict(dash="dash", color="#D97706"),
                name="Projected (13-24m)",
            ))
        fig.update_layout(
            xaxis_title="Months Since First Order",
            yaxis_title="Retention Rate",
            yaxis_tickformat=".0%",
            paper_bgcolor="white", plot_bgcolor="white",
        )
        st.plotly_chart(fig, use_container_width=True)

    # ------------------------------------------------------------------
    # Tab 3: Segmentation
    # ------------------------------------------------------------------
    with tab3:
        st.header("User Segmentation")
        st.caption("Who are our most valuable users and how do we target them?")

        try:
            seg = run_segmentation(data)
        except Exception as e:
            st.error(f"Segmentation failed: {e}")
            st.stop()

        from lifecycle.utils.plotting import rfm_treemap, cluster_radar

        summary = seg["summary"]
        rfm_df = seg["rfm_df"]
        profile = seg["profile"]

        col1, col2, col3 = st.columns(3)
        col1.metric("RFM Segments", str(summary["rfm_segment"].nunique()))
        col2.metric("Top Segment Revenue", f"${summary['total_revenue'].max():,.0f}")
        champ_pct = summary[summary["rfm_segment"] == "Champions"]["pct_of_users"].sum()
        col3.metric("Champions Share", f"{champ_pct:.1f}%")

        st.subheader("RFM Segment Revenue Treemap")
        st.plotly_chart(rfm_treemap(summary), use_container_width=True)

        st.subheader("Segment Summary Table")
        st.dataframe(summary, use_container_width=True)

        st.subheader("Behavioral Cluster Profiles (k=4)")
        st.plotly_chart(cluster_radar(profile), use_container_width=True)

        st.subheader("Frequency vs. Monetary by RFM Segment")
        scatter_df = rfm_df.sample(min(5000, len(rfm_df)), random_state=42)
        fig = px.scatter(
            scatter_df, x="frequency", y="monetary_avg",
            color="rfm_segment", opacity=0.5,
            title="Order Frequency vs. Average Order Value",
            labels={"frequency": "Order Frequency", "monetary_avg": "Avg Order Value ($)"},
        )
        fig.update_layout(paper_bgcolor="white", plot_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)

    # ------------------------------------------------------------------
    # Tab 4: Churn & LTV
    # ------------------------------------------------------------------
    with tab4:
        st.header("Churn Prediction & Lifetime Value")
        st.caption("Can we predict who will churn, and what is each user worth?")

        try:
            cl = run_churn_ltv(data)
        except Exception as e:
            st.error(f"Churn/LTV analysis failed: {e}")
            st.stop()

        metrics = cl["metrics"]
        importance = cl["importance"]
        ltv_df = cl["ltv_df"]
        at_risk_hv = cl["at_risk_hv"]

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("AUC-ROC", f"{metrics['auc_roc']:.3f}")
        col2.metric("F1 Score", f"{metrics['f1']:.3f}")
        col3.metric("Precision", f"{metrics['precision']:.3f}")
        col4.metric("Recall", f"{metrics['recall']:.3f}")

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Top 20 Feature Importances")
            fig = px.bar(
                importance.head(20), x="importance", y="feature_name",
                orientation="h", color="importance",
                color_continuous_scale="Blues",
                title="XGBoost Feature Importance (Gain)",
            )
            fig.update_layout(
                yaxis=dict(categoryorder="total ascending"),
                showlegend=False, paper_bgcolor="white", plot_bgcolor="white",
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("LTV Distribution by Segment")
            fig = px.histogram(
                ltv_df, x="predicted_ltv_12m", color="segment",
                nbins=50, log_y=True,
                title="12-Month Predicted LTV Distribution",
                labels={"predicted_ltv_12m": "Predicted LTV ($)"},
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            fig.update_layout(paper_bgcolor="white", plot_bgcolor="white")
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("LTV by Acquisition Channel & City")
        ltv_enriched = ltv_df.merge(
            data["users"][["user_id", "signup_channel", "city"]], on="user_id", how="left"
        )
        col1, col2 = st.columns(2)
        with col1:
            ltv_ch = (
                ltv_enriched.groupby("signup_channel")["predicted_ltv_12m"]
                .mean().reset_index().rename(columns={"predicted_ltv_12m": "avg_ltv"})
                .sort_values("avg_ltv", ascending=False)
            )
            fig = px.bar(
                ltv_ch, x="signup_channel", y="avg_ltv", color="signup_channel",
                title="Avg LTV by Channel", labels={"avg_ltv": "Avg LTV ($)"},
                text_auto=".2f",
            )
            fig.update_layout(showlegend=False, paper_bgcolor="white", plot_bgcolor="white")
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            ltv_city = (
                ltv_enriched.groupby("city")["predicted_ltv_12m"]
                .mean().reset_index().rename(columns={"predicted_ltv_12m": "avg_ltv"})
                .sort_values("avg_ltv", ascending=False)
            )
            fig = px.bar(
                ltv_city, x="city", y="avg_ltv", color="city",
                title="Avg LTV by City", labels={"avg_ltv": "Avg LTV ($)"},
                text_auto=".2f",
            )
            fig.update_layout(showlegend=False, paper_bgcolor="white", plot_bgcolor="white")
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("At-Risk High-Value Users")
        st.caption("High LTV (top 25%) + High churn probability (>60%) — highest ROI for retention spend")
        if len(at_risk_hv) > 0:
            st.metric(
                "Annual Revenue at Risk (top 50 users)",
                f"${at_risk_hv['predicted_ltv_12m'].sum():,.0f}",
            )
            display = at_risk_hv.copy()
            display["churn_probability"] = display["churn_probability"].map(lambda x: f"{x:.1%}")
            display["predicted_ltv_12m"] = display["predicted_ltv_12m"].map(lambda x: f"${x:,.2f}")
            st.dataframe(display, use_container_width=True)
        else:
            st.info("No at-risk high-value users found with current thresholds.")


if __name__ == "__main__":
    main()
