"""
utils/charts.py — Reusable Plotly chart helpers for the ChurnIQ platform.
All charts use a unified dark-theme aesthetic.
"""

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import Optional, List


# ─── Layout Defaults ────────────────────────────────────────────────────────────
def _dark_layout(**overrides) -> dict:
    """Base dark-theme Plotly layout dict."""
    base = dict(
        plot_bgcolor  = "rgba(0,0,0,0)",
        paper_bgcolor = "rgba(0,0,0,0)",
        font          = dict(color="#e2e8f0", family="Outfit, sans-serif"),
        xaxis         = dict(gridcolor="rgba(255,255,255,0.05)", zeroline=False,
                             linecolor="rgba(255,255,255,0.1)"),
        yaxis         = dict(gridcolor="rgba(255,255,255,0.05)", zeroline=False,
                             linecolor="rgba(255,255,255,0.1)"),
        legend        = dict(bgcolor="rgba(0,0,0,0)", bordercolor="rgba(255,255,255,0.1)"),
        margin        = dict(l=12, r=12, t=36, b=12),
        height        = 360,
        title_font    = dict(size=14, color="#c7d2fe"),
    )
    base.update(overrides)
    return base


CHURN_COLORS = {
    "Yes": "#f87171", "No": "#34d399", "1": "#f87171", "0": "#34d399",
    1: "#f87171", 0: "#34d399",
    "High": "#ef4444", "Medium": "#f59e0b", "Low": "#10b981",
}
GRADIENT_SEQ = ["#6366f1", "#8b5cf6", "#a855f7", "#c084fc", "#e879f9"]
BLUE_SEQ     = ["#1e3a5f", "#1d4ed8", "#3b82f6", "#60a5fa", "#93c5fd"]
RED_SEQ      = ["#7f1d1d", "#b91c1c", "#ef4444", "#f87171", "#fca5a5"]
GREEN_SEQ    = ["#064e3b", "#065f46", "#10b981", "#34d399", "#6ee7b7"]


# ─── Chart 1: Churn Distribution Pie / Donut ────────────────────────────────────
def churn_donut(df: pd.DataFrame, target_col: str, title: str = "Churn Distribution") -> go.Figure:
    counts = df[target_col].value_counts().reset_index()
    counts.columns = ["Category", "Count"]
    fig = px.pie(
        counts, names="Category", values="Count",
        color="Category",
        color_discrete_map={"Yes": "#f87171", "No": "#34d399", "1": "#f87171", "0": "#34d399"},
        hole=0.52,
    )
    fig.update_traces(textinfo="percent+label", textfont_size=13,
                      marker=dict(line=dict(color="rgba(0,0,0,0)", width=0)))
    fig.update_layout(**_dark_layout(title=title, height=330,
                                     showlegend=True, margin=dict(l=10, r=10, t=36, b=10)))
    return fig


# ─── Chart 2: Feature Distribution Histogram ────────────────────────────────────
def feature_histogram(df: pd.DataFrame, col: str, target_col: Optional[str] = None,
                       title: str = "") -> go.Figure:
    title = title or f"Distribution: {col}"
    if target_col and target_col in df.columns:
        fig = px.histogram(df, x=col, color=target_col, nbins=40, barmode="overlay",
                           opacity=0.75, color_discrete_map=CHURN_COLORS)
    else:
        fig = px.histogram(df, x=col, nbins=40, color_discrete_sequence=GRADIENT_SEQ)
    fig.update_layout(**_dark_layout(title=title, xaxis_title=col, yaxis_title="Count"))
    return fig


# ─── Chart 3: Correlation Heatmap ───────────────────────────────────────────────
def correlation_heatmap(df: pd.DataFrame, title: str = "Feature Correlation Heatmap") -> go.Figure:
    num_df = df.select_dtypes(include=[np.number])
    if num_df.empty or num_df.shape[1] < 2:
        fig = go.Figure()
        fig.add_annotation(text="Not enough numeric columns for correlation.",
                           showarrow=False, font=dict(color="#9ca3af", size=14))
        fig.update_layout(**_dark_layout(title=title))
        return fig

    corr = num_df.corr()
    # Limit to 20 cols for readability
    if corr.shape[0] > 20:
        corr = corr.iloc[:20, :20]

    fig = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=corr.columns.tolist(),
        y=corr.index.tolist(),
        colorscale=[
            [0.0, "#1e3a5f"],
            [0.5, "#0f172a"],
            [1.0, "#7c3aed"],
        ],
        zmid=0,
        text=np.round(corr.values, 2),
        texttemplate="%{text}",
        textfont=dict(size=9),
        showscale=True,
        colorbar=dict(thickness=12, outlinewidth=0, tickfont=dict(color="#9ca3af")),
    ))
    fig.update_layout(**_dark_layout(
        title=title, height=480,
        xaxis=dict(tickangle=-45, gridcolor="rgba(0,0,0,0)", linecolor="rgba(0,0,0,0)"),
        yaxis=dict(gridcolor="rgba(0,0,0,0)", linecolor="rgba(0,0,0,0)"),
    ))
    return fig


# ─── Chart 4: Feature Importance Bar Chart ──────────────────────────────────────
def feature_importance_chart(feature_names: list, importances: list,
                               top_n: int = 15, title: str = "Feature Importance") -> go.Figure:
    fi_df = pd.DataFrame({"Feature": feature_names, "Importance": importances})
    fi_df = fi_df.sort_values("Importance", ascending=True).tail(top_n)

    fig = go.Figure(go.Bar(
        x=fi_df["Importance"],
        y=fi_df["Feature"],
        orientation="h",
        marker=dict(
            color=fi_df["Importance"],
            colorscale=[[0, "#4338ca"], [0.5, "#7c3aed"], [1, "#c084fc"]],
            showscale=False,
            line=dict(width=0),
        ),
        text=fi_df["Importance"].round(4),
        textposition="outside",
        textfont=dict(color="#c7d2fe", size=11),
    ))
    fig.update_layout(**_dark_layout(
        title=title, height=max(320, top_n * 28),
        xaxis_title="Importance Score",
        margin=dict(l=10, r=60, t=36, b=10),
    ))
    return fig


# ─── Chart 5: ROC Curve Comparison ──────────────────────────────────────────────
def roc_curve_chart(results: dict, title: str = "ROC Curve Comparison") -> go.Figure:
    """results: {model_name: {'fpr': [...], 'tpr': [...], 'roc_auc': float}}"""
    fig = go.Figure()
    colors = GRADIENT_SEQ + ["#f87171", "#34d399"]

    for i, (name, data) in enumerate(results.items()):
        auc = data.get("roc_auc", 0)
        fpr = data.get("fpr", [])
        tpr = data.get("tpr", [])
        if not fpr or not tpr:
            continue
        fig.add_trace(go.Scatter(
            x=fpr, y=tpr,
            name=f"{name} (AUC={auc:.3f})",
            mode="lines",
            line=dict(color=colors[i % len(colors)], width=2.5),
        ))

    # Diagonal reference line
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        name="Random Classifier",
        mode="lines",
        line=dict(color="rgba(255,255,255,0.2)", dash="dash", width=1.5),
    ))
    fig.update_layout(**_dark_layout(
        title=title, height=420,
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
    ))
    return fig


# ─── Chart 6: Model Comparison Bar Chart ────────────────────────────────────────
def model_comparison_chart(results_df: pd.DataFrame, metric: str = "ROC-AUC",
                             title: str = "Model Comparison") -> go.Figure:
    df = results_df.sort_values(metric, ascending=True)
    fig = go.Figure(go.Bar(
        x=df[metric],
        y=df.index if "Model" not in df.columns else df["Model"],
        orientation="h",
        marker=dict(
            color=df[metric],
            colorscale=[[0, "#4338ca"], [0.7, "#7c3aed"], [1, "#c084fc"]],
            showscale=False,
        ),
        text=df[metric].round(4),
        textposition="outside",
        textfont=dict(color="#c7d2fe"),
    ))
    fig.update_layout(**_dark_layout(
        title=f"{title}: {metric}",
        xaxis_title=metric,
        xaxis_range=[0, 1.05],
        height=300,
        margin=dict(l=10, r=60, t=36, b=10),
    ))
    return fig


# ─── Chart 7: Confusion Matrix ──────────────────────────────────────────────────
def confusion_matrix_chart(cm: list, labels: list = ["Not Churned", "Churned"],
                             title: str = "Confusion Matrix") -> go.Figure:
    cm_arr = np.array(cm)
    fig = go.Figure(data=go.Heatmap(
        z=cm_arr,
        x=labels,
        y=labels,
        colorscale=[[0, "#0f172a"], [0.5, "#4338ca"], [1, "#c084fc"]],
        showscale=False,
        text=cm_arr,
        texttemplate="<b>%{text}</b>",
        textfont=dict(size=20, color="white"),
    ))
    fig.update_layout(**_dark_layout(
        title=title, height=300,
        xaxis_title="Predicted",
        yaxis_title="Actual",
        xaxis=dict(gridcolor="rgba(0,0,0,0)"),
        yaxis=dict(gridcolor="rgba(0,0,0,0)"),
    ))
    return fig


# ─── Chart 8: Risk Distribution Pie ────────────────────────────────────────────
def risk_distribution_pie(risk_counts: dict, title: str = "Risk Distribution") -> go.Figure:
    labels = list(risk_counts.keys())
    values = list(risk_counts.values())
    colors = [CHURN_COLORS.get(l, "#818cf8") for l in labels]
    fig = go.Figure(data=go.Pie(
        labels=labels, values=values,
        marker=dict(colors=colors, line=dict(color="rgba(0,0,0,0)", width=0)),
        hole=0.48,
        textinfo="percent+label",
        textfont=dict(size=13),
    ))
    fig.update_layout(**_dark_layout(title=title, height=320,
                                      margin=dict(l=10, r=10, t=36, b=10)))
    return fig


# ─── Chart 9: Probability Histogram ────────────────────────────────────────────
def probability_histogram(probs: list, title: str = "Churn Probability Distribution") -> go.Figure:
    fig = go.Figure(go.Histogram(
        x=probs,
        nbinsx=40,
        marker=dict(
            color=probs,
            colorscale=[[0, "#10b981"], [0.3, "#f59e0b"], [0.7, "#ef4444"], [1, "#7f1d1d"]],
            showscale=False,
            line=dict(width=0),
        ),
    ))
    fig.add_vline(x=0.3, line_dash="dash", line_color="#f59e0b",
                  annotation_text="Medium Risk", annotation_font_color="#f59e0b",
                  annotation_position="top right")
    fig.add_vline(x=0.7, line_dash="dash", line_color="#ef4444",
                  annotation_text="High Risk", annotation_font_color="#ef4444",
                  annotation_position="top right")
    fig.update_layout(**_dark_layout(
        title=title, height=340,
        xaxis_title="Churn Probability",
        yaxis_title="Customer Count",
    ))
    return fig


# ─── Chart 10: SHAP Summary Bar ─────────────────────────────────────────────────
def shap_importance_bar(feature_names: list, mean_shap: list, top_n: int = 15,
                          title: str = "SHAP Feature Importance (Mean |SHAP|)") -> go.Figure:
    df = pd.DataFrame({"Feature": feature_names, "SHAP": mean_shap})
    df = df.sort_values("SHAP", ascending=True).tail(top_n)

    fig = go.Figure(go.Bar(
        x=df["SHAP"],
        y=df["Feature"],
        orientation="h",
        marker=dict(
            color=df["SHAP"],
            colorscale=[[0, "#1e3a8a"], [0.5, "#7c3aed"], [1, "#ec4899"]],
            showscale=False,
        ),
        text=df["SHAP"].round(4),
        textposition="outside",
        textfont=dict(color="#c7d2fe", size=11),
    ))
    fig.update_layout(**_dark_layout(
        title=title,
        height=max(300, top_n * 28),
        xaxis_title="Mean |SHAP Value|",
        margin=dict(l=10, r=60, t=40, b=10),
    ))
    return fig


# ─── Chart 11: Churn by Categorical Column ──────────────────────────────────────
def churn_by_category(df: pd.DataFrame, col: str, target_col: str,
                        title: str = "") -> go.Figure:
    title = title or f"Churn Rate by {col}"
    try:
        target_binary = pd.to_numeric(df[target_col], errors="coerce")
        if target_binary.isna().all():
            # Map Yes/No to 1/0
            mapping = {"yes": 1, "no": 0, "true": 1, "false": 0}
            target_binary = df[target_col].astype(str).str.lower().map(mapping)

        df2 = df.copy()
        df2["_target"] = target_binary
        grp = df2.groupby(col)["_target"].mean().mul(100).sort_values(ascending=True).reset_index()
        grp.columns = [col, "Churn Rate (%)"]

        fig = go.Figure(go.Bar(
            x=grp["Churn Rate (%)"],
            y=grp[col].astype(str),
            orientation="h",
            marker=dict(
                color=grp["Churn Rate (%)"],
                colorscale=[[0, "#10b981"], [0.5, "#f59e0b"], [1, "#ef4444"]],
                showscale=False,
            ),
            text=grp["Churn Rate (%)"].round(1).astype(str) + "%",
            textposition="outside",
            textfont=dict(color="#c7d2fe"),
        ))
        fig.update_layout(**_dark_layout(
            title=title, height=max(280, len(grp) * 36),
            xaxis_title="Churn Rate (%)",
            margin=dict(l=10, r=60, t=36, b=10),
        ))
        return fig
    except Exception:
        fig = go.Figure()
        fig.add_annotation(text=f"Cannot compute churn rate for column: {col}",
                           showarrow=False, font=dict(color="#9ca3af"))
        fig.update_layout(**_dark_layout(title=title))
        return fig


# ─── Chart 12: Churn Gauge ──────────────────────────────────────────────────────
def churn_gauge(probability: float, title: str = "Churn Probability") -> go.Figure:
    pct = probability * 100
    if pct >= 70:
        bar_color = "#ef4444"
    elif pct >= 30:
        bar_color = "#f59e0b"
    else:
        bar_color = "#10b981"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=pct,
        number={"suffix": "%", "font": {"size": 36, "color": "white"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#9ca3af"},
            "bar": {"color": bar_color, "thickness": 0.22},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 30],  "color": "rgba(16,185,129,0.12)"},
                {"range": [30, 70], "color": "rgba(245,158,11,0.12)"},
                {"range": [70, 100],"color": "rgba(239,68,68,0.12)"},
            ],
            "threshold": {
                "line": {"color": bar_color, "width": 3},
                "thickness": 0.8,
                "value": pct,
            },
        },
        title={"text": title, "font": {"color": "#cbd5e1", "size": 14}},
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font_color="white",
        height=230,
        margin=dict(l=10, r=10, t=30, b=0),
    )
    return fig


# ─── Chart 13: Scatter Plot ──────────────────────────────────────────────────────
def scatter_2d(df: pd.DataFrame, x: str, y: str, color_col: Optional[str] = None,
                title: str = "") -> go.Figure:
    title = title or f"{x} vs {y}"
    color_map = None
    if color_col:
        color_map = CHURN_COLORS
    fig = px.scatter(
        df, x=x, y=y, color=color_col,
        color_discrete_map=color_map,
        opacity=0.65,
    )
    fig.update_layout(**_dark_layout(title=title, height=380))
    return fig
