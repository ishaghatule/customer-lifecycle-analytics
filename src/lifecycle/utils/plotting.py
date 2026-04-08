"""Shared Plotly visualization helpers with consistent styling.

All plots use a clean white background, consistent color palette,
and publication-ready formatting suitable for executive presentations.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


COLORS = {
    "primary": "#2563EB",
    "secondary": "#7C3AED",
    "success": "#059669",
    "warning": "#D97706",
    "danger": "#DC2626",
    "neutral": "#6B7280",
    "light": "#F3F4F6",
    "dark": "#111827",
    "accent1": "#0891B2",
    "accent2": "#DB2777",
    "palette": [
        "#2563EB", "#7C3AED", "#059669", "#D97706",
        "#DC2626", "#0891B2", "#DB2777", "#6B7280",
    ],
    "sequential": px.colors.sequential.Blues,
    "diverging": px.colors.diverging.RdBu,
}

_LAYOUT_DEFAULTS = dict(
    paper_bgcolor="white",
    plot_bgcolor="white",
    font=dict(family="Inter, Arial, sans-serif", size=13, color="#111827"),
    margin=dict(l=60, r=40, t=60, b=60),
)


def _apply_style(fig: go.Figure, title: str = "") -> go.Figure:
    """Apply consistent styling to a Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=18, color="#111827"), x=0.0, xanchor="left"),
        **_LAYOUT_DEFAULTS,
    )
    fig.update_xaxes(
        showgrid=True, gridcolor="#F3F4F6", zeroline=False, linecolor="#E5E7EB",
        tickfont=dict(color="#111827"), title=dict(font=dict(color="#111827")),
    )
    fig.update_yaxes(
        showgrid=True, gridcolor="#F3F4F6", zeroline=False, linecolor="#E5E7EB",
        tickfont=dict(color="#111827"), title=dict(font=dict(color="#111827")),
    )
    return fig


def funnel_chart(
    funnel_df: pd.DataFrame,
    title: str = "Conversion Funnel",
) -> go.Figure:
    """Create a horizontal funnel bar chart.

    Args:
        funnel_df: DataFrame with columns [step, step_num, users,
            conversion_rate, drop_off_rate] from FunnelAnalyzer.compute_funnel().
        title: Chart title.

    Returns:
        Plotly Figure object.
    """
    df = funnel_df.copy()
    if "step_num" in df.columns:
        df = df.sort_values("step_num", ascending=True)

    n = len(df)
    colors = [
        f"rgba(37, 99, 235, {0.4 + 0.6 * (1 - i / max(n - 1, 1))})"
        for i in range(n)
    ]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=df["users"],
        y=df["step"],
        orientation="h",
        marker_color=colors,
        text=[
            f"{row['users']:,} ({row['conversion_rate']:.1%})"
            for _, row in df.iterrows()
        ],
        textposition="inside",
        textfont=dict(color="#111827", size=12),
        hovertemplate=(
            "<b>%{y}</b><br>Users: %{x:,}<br>"
            "Cumulative: %{customdata[0]:.1%}<br>"
            "Drop-off: %{customdata[1]:.1%}<extra></extra>"
        ),
        customdata=df[["conversion_rate", "drop_off_rate"]].values,
    ))

    fig = _apply_style(fig, title)
    fig.update_layout(
        yaxis=dict(categoryorder="array", categoryarray=df["step"].tolist()[::-1]),
        xaxis_title="Users",
        showlegend=False,
        height=max(300, 80 * n),
    )
    return fig


def retention_heatmap(
    cohort_matrix: pd.DataFrame,
    title: str = "Cohort Retention Heatmap",
) -> go.Figure:
    """Create an annotated cohort retention heatmap.

    Args:
        cohort_matrix: Pivot table from CohortAnalyzer.build_cohort_matrix().
        title: Chart title.

    Returns:
        Plotly Figure object.
    """
    z = cohort_matrix.values
    x = [str(c) for c in cohort_matrix.columns]
    y = [str(i) for i in cohort_matrix.index]

    text = [
        [f"{v:.0%}" if not np.isnan(v) else "" for v in row]
        for row in z
    ]

    fig = go.Figure(go.Heatmap(
        z=z, x=x, y=y,
        text=text, texttemplate="%{text}",
        textfont=dict(color="#111827", size=11),
        colorscale="Blues", zmin=0, zmax=1,
        colorbar=dict(title="Retention", tickformat=".0%", tickfont=dict(color="#111827"), titlefont=dict(color="#111827")),
        hovertemplate="Cohort: %{y}<br>Period: %{x}<br>Retention: %{z:.1%}<extra></extra>",
    ))

    fig = _apply_style(fig, title)
    fig.update_layout(
        xaxis_title="Period (months since first order)",
        yaxis_title="Signup Cohort",
        height=max(400, 40 * len(y)),
    )
    return fig


def rfm_treemap(
    segment_summary_df: pd.DataFrame,
    title: str = "RFM Segment Revenue Treemap",
) -> go.Figure:
    """Create a treemap of RFM segments sized by revenue, colored by frequency.

    Args:
        segment_summary_df: Output of RFMSegmenter.segment_summary().
        title: Chart title.

    Returns:
        Plotly Figure object.
    """
    df = segment_summary_df.copy()

    fig = px.treemap(
        df,
        path=["rfm_segment"],
        values="total_revenue",
        color="avg_frequency",
        color_continuous_scale="Blues",
        hover_data={"count": True, "pct_of_users": True, "avg_monetary": True},
        title=title,
    )
    fig.update_traces(
        textinfo="label+value+percent root",
        textfont=dict(color="#111827", size=12),
        hovertemplate=(
            "<b>%{label}</b><br>Revenue: $%{value:,.0f}<br>"
            "Users: %{customdata[0]:,} (%{customdata[1]:.1f}%)<br>"
            "Avg Order: $%{customdata[2]:.2f}<extra></extra>"
        ),
    )
    fig.update_layout(
        paper_bgcolor="white",
        margin=dict(t=60, l=10, r=10, b=10),
        font=dict(color="#111827"),
        title=dict(font=dict(color="#111827")),
    )
    return fig


def cluster_radar(
    profile_df: pd.DataFrame,
    feature_cols: Optional[list[str]] = None,
    title: str = "Cluster Behavioral Profiles",
) -> go.Figure:
    """Create a radar chart comparing cluster profiles.

    Args:
        profile_df: Output of BehavioralSegmenter.profile_clusters().
        feature_cols: Feature columns to include. Defaults to all numeric
            columns except cluster/size/pct_of_users/top_differentiators.
        title: Chart title.

    Returns:
        Plotly Figure object.
    """
    exclude = {"cluster", "size", "pct_of_users", "top_differentiators"}
    if feature_cols is None:
        feature_cols = [
            c for c in profile_df.columns
            if c not in exclude and pd.api.types.is_numeric_dtype(profile_df[c])
        ]

    numeric = profile_df[feature_cols].copy()
    normalized = (numeric - numeric.min()) / (numeric.max() - numeric.min() + 1e-10)
    normalized["cluster"] = profile_df["cluster"].values

    fig = go.Figure()
    palette = COLORS["palette"]

    for i, row in normalized.iterrows():
        cluster_id = int(row["cluster"])
        values = row[feature_cols].tolist()
        values_closed = values + [values[0]]
        features_closed = feature_cols + [feature_cols[0]]

        size = int(profile_df.iloc[i]["size"]) if "size" in profile_df.columns else 0
        pct = float(profile_df.iloc[i]["pct_of_users"]) if "pct_of_users" in profile_df.columns else 0.0

        fig.add_trace(go.Scatterpolar(
            r=values_closed,
            theta=features_closed,
            fill="toself",
            name=f"Cluster {cluster_id} ({size:,} users, {pct:.1f}%)",
            line_color=palette[cluster_id % len(palette)],
            opacity=0.75,
        ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1], showticklabels=False),
            bgcolor="white",
            angularaxis=dict(tickfont=dict(color="#111827")),
        ),
        title=dict(text=title, font=dict(size=18, color="#111827")),
        paper_bgcolor="white",
        font=dict(color="#111827"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.3, font=dict(color="#111827")),
        height=550,
    )
    return fig


def lift_chart(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray | pd.Series,
    n_bins: int = 10,
    title: str = "Churn Model Decile Lift Chart",
) -> go.Figure:
    """Create a decile lift chart for churn model evaluation.

    Args:
        y_true: True binary labels.
        y_proba: Predicted churn probabilities.
        n_bins: Number of deciles.
        title: Chart title.

    Returns:
        Plotly Figure object.
    """
    df = pd.DataFrame({"y_true": y_true, "y_proba": y_proba})
    df = df.sort_values("y_proba", ascending=False).reset_index(drop=True)
    df["decile"] = pd.qcut(df.index, q=n_bins, labels=range(1, n_bins + 1))

    decile_stats = (
        df.groupby("decile")
        .agg(churn_rate=("y_true", "mean"), count=("y_true", "count"))
        .reset_index()
    )

    baseline = float(np.mean(y_true))
    decile_stats["lift"] = decile_stats["churn_rate"] / baseline

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Churn Rate by Decile", "Cumulative Lift"),
    )

    fig.add_trace(go.Bar(
        x=decile_stats["decile"].astype(str),
        y=decile_stats["churn_rate"],
        marker_color=COLORS["primary"],
        name="Churn Rate",
        hovertemplate="Decile %{x}<br>Churn Rate: %{y:.1%}<extra></extra>",
    ), row=1, col=1)

    fig.add_hline(
        y=baseline, line_dash="dash", line_color=COLORS["danger"],
        annotation_text=f"Baseline ({baseline:.1%})", row=1, col=1,
    )

    cumulative_events = decile_stats["churn_rate"] * decile_stats["count"]
    cum_lift = cumulative_events.cumsum() / (decile_stats["count"].cumsum() * baseline)

    fig.add_trace(go.Scatter(
        x=decile_stats["decile"].astype(str),
        y=cum_lift,
        mode="lines+markers",
        line_color=COLORS["secondary"],
        name="Cumulative Lift",
        hovertemplate="Top %{x} deciles<br>Lift: %{y:.2f}x<extra></extra>",
    ), row=1, col=2)

    fig = _apply_style(fig, title)
    fig.update_yaxes(tickformat=".0%", title_text="Churn Rate", row=1, col=1)
    fig.update_yaxes(title_text="Cumulative Lift", row=1, col=2)
    fig.update_xaxes(title_text="Decile (1 = highest risk)", row=1, col=1)
    fig.update_xaxes(title_text="Decile (1 = highest risk)", row=1, col=2)
    return fig
