"""Visualization module generating Matplotlib PNG charts and interactive Plotly HTML dashboards."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def generate_dashboards(
    df: pd.DataFrame,
    metrics: dict,
    out_dir: Path,
) -> dict[str, str]:
    """Generate static Matplotlib PNG charts and an interactive Plotly HTML dashboard."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    df["review_date"] = pd.to_datetime(df["review_date"])

    # 1. Weekly sentiment trends PNG (full 7-day bins starting from first review date)
    weekly = (
        df.groupby([pd.Grouper(key="review_date", freq="7D", origin="start"), "sentiment"])
        .size()
        .unstack(fill_value=0)
        .sort_index()
    )
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=150, constrained_layout=True)
    if "positive" in weekly.columns:
        ax.plot(weekly.index, weekly["positive"], marker="o", linewidth=2.2, color="#16a34a", label="Positive")
    if "negative" in weekly.columns:
        ax.plot(weekly.index, weekly["negative"], marker="o", linewidth=2.2, color="#dc2626", label="Negative")
    ax.set_title("Weekly Customer Feedback Sentiment Trend (n=10,000 Reviews)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Week Start")
    ax.set_ylabel("Review Count")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend()
    fig.autofmt_xdate()
    trend_png = out_dir / "sentiment_trends.png"
    fig.savefig(trend_png)
    plt.close(fig)

    # 2. Topic & Complaint Themes PNG (stacked layout prevents y-label clipping)
    topic_counts = df.groupby(["topic", "sentiment"]).size().unstack(fill_value=0)
    topic_counts = topic_counts.loc[topic_counts.sum(axis=1).sort_values(ascending=True).index]

    fig2, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 7.6), dpi=150, constrained_layout=True)
    y_pos = range(len(topic_counts))
    neg_vals = topic_counts.get("negative", pd.Series(0, index=topic_counts.index))
    pos_vals = topic_counts.get("positive", pd.Series(0, index=topic_counts.index))
    ax1.barh(y_pos, neg_vals, color="#ef4444", label="Negative")
    ax1.barh(y_pos, pos_vals, left=neg_vals, color="#22c55e", label="Positive")
    ax1.set_yticks(list(y_pos))
    ax1.set_yticklabels(topic_counts.index, fontsize=9.5)
    ax1.set_title("Sentiment Breakdown by Feedback Topic", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Reviews")
    ax1.legend()

    themes = metrics.get("complaint_themes", [])
    if themes:
        labels = [t["theme"] for t in themes][::-1]
        shares = [t["share_of_negative_reviews"] * 100 for t in themes][::-1]
        ax2.barh(range(len(labels)), shares, color=["#f97316", "#ea580c", "#dc2626"][: len(labels)])
        ax2.set_yticks(range(len(labels)))
        ax2.set_yticklabels(labels, fontsize=9.5)
        ax2.set_title("Top 3 Recurring Complaint Themes (% of Negative Reviews)", fontsize=11.5, fontweight="bold")
        ax2.set_xlabel("Share of Negative Feedback (%)")
        for idx, val in enumerate(shares):
            ax2.text(val + 0.8, idx, f"{val:.1f}%", va="center", fontsize=9.5)
        ax2.set_xlim(0, max(shares) + 12)

    themes_png = out_dir / "complaint_themes.png"
    fig2.savefig(themes_png)
    plt.close(fig2)

    # 3. Interactive Plotly Multi-Panel Dashboard HTML
    plotly_fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Weekly Sentiment Volume",
            "Feedback Topic Breakdown (Positive vs. Negative)",
        ),
    )
    if "positive" in weekly.columns:
        plotly_fig.add_trace(
            go.Scatter(
                x=weekly.index.astype(str),
                y=weekly["positive"],
                mode="lines+markers",
                name="Positive",
                line={"color": "#16a34a"},
            ),
            row=1,
            col=1,
        )
    if "negative" in weekly.columns:
        plotly_fig.add_trace(
            go.Scatter(
                x=weekly.index.astype(str),
                y=weekly["negative"],
                mode="lines+markers",
                name="Negative",
                line={"color": "#dc2626"},
            ),
            row=1,
            col=1,
        )

    plotly_fig.add_trace(
        go.Bar(
            x=topic_counts.index.tolist(),
            y=neg_vals.tolist(),
            name="Negative Topics",
            marker_color="#ef4444",
        ),
        row=1,
        col=2,
    )
    plotly_fig.add_trace(
        go.Bar(
            x=topic_counts.index.tolist(),
            y=pos_vals.tolist(),
            name="Positive Topics",
            marker_color="#22c55e",
        ),
        row=1,
        col=2,
    )
    plotly_fig.update_layout(
        title_text="Customer Feedback Sentiment & Topic Cluster Dashboard",
        barmode="stack",
        template="plotly_white",
        height=480,
    )
    interactive_html = out_dir / "interactive_dashboard.html"
    plotly_fig.write_html(str(interactive_html), include_plotlyjs="cdn")

    # Save JSON summary of dashboard data
    summary_json = out_dir / "dashboard_summary.json"
    summary_json.write_text(
        json.dumps(
            {
                "total_reviews": int(len(df)),
                "complaint_themes": themes,
                "topic_counts": topic_counts.to_dict(),
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    return {
        "sentiment_trends_png": str(trend_png),
        "complaint_themes_png": str(themes_png),
        "interactive_dashboard_html": str(interactive_html),
    }
