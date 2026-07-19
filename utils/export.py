"""
utils/export.py — PDF, CSV, and Excel export utilities for the ChurnIQ platform.
"""

import io
import json
from datetime import datetime
from typing import Optional
import pandas as pd


# ─── CSV Export ─────────────────────────────────────────────────────────────────
def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Convert DataFrame to CSV bytes for st.download_button."""
    return df.to_csv(index=False).encode("utf-8")


# ─── Excel Export ───────────────────────────────────────────────────────────────
def df_to_excel_bytes(
    predictions_df: pd.DataFrame,
    summary_dict:   Optional[dict] = None,
    insights:       Optional[list] = None,
) -> bytes:
    """
    Create a multi-sheet Excel workbook.
    Sheets: Predictions | Summary | Business Insights
    """
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        # Sheet 1: Full predictions
        predictions_df.to_excel(writer, sheet_name="Predictions", index=False)

        # Sheet 2: Summary stats
        if summary_dict:
            summary_df = pd.DataFrame(
                list(summary_dict.items()), columns=["Metric", "Value"]
            )
            summary_df.to_excel(writer, sheet_name="Summary", index=False)

        # Sheet 3: Business Insights
        if insights:
            ins_df = pd.DataFrame({"Business Recommendation": insights})
            ins_df.to_excel(writer, sheet_name="Business Insights", index=False)

    return output.getvalue()


# ─── PDF Export ─────────────────────────────────────────────────────────────────
def generate_platform_pdf(
    dataset_name:      str,
    total_rows:        int,
    total_cols:        int,
    dq_score:          float,
    target_col:        str,
    model_name:        str,
    metrics:           dict,
    feature_importance: list,
    high_risk_df:      pd.DataFrame,
    predictions_df:    pd.DataFrame,
    recommendations:   list,
    session_id:        str = "",
) -> bytes:
    """
    Generate a comprehensive corporate-branded PDF report.
    Sections:
      1. Cover Page
      2. Executive Summary
      3. Dataset Overview & Data Quality
      4. Model Performance
      5. Feature Importance
      6. High-Risk Customers
      7. Business Recommendations
      8. Appendix: Prediction Sample
    """
    try:
        from fpdf import FPDF
        from fpdf.enums import XPos, YPos
    except ImportError:
        return b""

    INDIGO = (99, 102, 241)
    PURPLE = (168, 85, 247)
    DARK   = (15, 23, 42)
    WHITE  = (255, 255, 255)
    LIGHT  = (241, 245, 249)
    GRAY   = (100, 116, 139)
    RED    = (239, 68, 68)
    GREEN  = (16, 185, 129)
    AMBER  = (245, 158, 11)

    generated_at = datetime.now().strftime("%d %B %Y, %H:%M")

    class PDF(FPDF):
        def header(self):
            # Only on interior pages
            if self.page_no() > 1:
                self.set_fill_color(*DARK)
                self.rect(0, 0, 210, 14, "F")
                self.set_y(3)
                self.set_font("Helvetica", "B", 9)
                self.set_text_color(*INDIGO)
                self.cell(0, 8, "ChurnIQ  •  AI Customer Analytics Platform", align="L",
                          new_x=XPos.LMARGIN, new_y=YPos.NEXT)
                self.set_y(15)

        def footer(self):
            self.set_y(-13)
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(*GRAY)
            self.cell(0, 8,
                f"Page {self.page_no()}  |  Generated {generated_at}  |  ChurnIQ AI Platform",
                align="C")

        def section_title(self, num: str, title: str):
            self.ln(6)
            self.set_font("Helvetica", "B", 13)
            self.set_text_color(*INDIGO)
            self.cell(0, 8, f"{num}. {title}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            self.set_draw_color(*INDIGO)
            self.set_line_width(0.5)
            self.line(10, self.get_y(), 200, self.get_y())
            self.ln(5)
            self.set_text_color(55, 65, 81)

        def kv_row(self, key: str, value: str, fill: bool = False):
            self.set_font("Helvetica", "B", 9)
            self.set_fill_color(*LIGHT) if fill else self.set_fill_color(*WHITE)
            self.set_text_color(31, 41, 55)
            self.cell(70, 6, key, border=1, fill=fill)
            self.set_font("Helvetica", "", 9)
            self.cell(120, 6, str(value), border=1, fill=fill, new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf = PDF()
    pdf.set_auto_page_break(auto=True, margin=16)

    # ── COVER PAGE ──────────────────────────────────────────────────────────────
    pdf.add_page()
    pdf.set_fill_color(*DARK)
    pdf.rect(0, 0, 210, 297, "F")

    # Accent bar
    pdf.set_fill_color(*INDIGO)
    pdf.rect(0, 0, 8, 297, "F")

    pdf.set_y(60)
    pdf.set_font("Helvetica", "B", 32)
    pdf.set_text_color(*WHITE)
    pdf.cell(0, 14, "ChurnIQ", align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_font("Helvetica", "", 14)
    pdf.set_text_color(148, 163, 184)
    pdf.cell(0, 8, "AI-Powered Customer Analytics Platform", align="C",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(20)

    pdf.set_font("Helvetica", "B", 22)
    pdf.set_text_color(*WHITE)
    pdf.cell(0, 10, "Churn Analysis Report", align="C",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(8)

    pdf.set_font("Helvetica", "", 12)
    pdf.set_text_color(148, 163, 184)
    pdf.cell(0, 7, f"Dataset: {dataset_name}", align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.cell(0, 7, f"Generated: {generated_at}", align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    if session_id:
        pdf.cell(0, 7, f"Session: {session_id[:12]}...", align="C",
                 new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    # Divider
    pdf.ln(30)
    pdf.set_draw_color(*INDIGO)
    pdf.set_line_width(0.5)
    pdf.line(30, pdf.get_y(), 180, pdf.get_y())

    # ── EXECUTIVE SUMMARY ───────────────────────────────────────────────────────
    pdf.add_page()
    pdf.section_title("1", "Executive Summary")

    total_pred   = len(predictions_df)
    if "Risk_Level" in predictions_df.columns:
        high_cnt  = (predictions_df["Risk_Level"] == "High").sum()
        med_cnt   = (predictions_df["Risk_Level"] == "Medium").sum()
        low_cnt   = (predictions_df["Risk_Level"] == "Low").sum()
    else:
        high_cnt = med_cnt = low_cnt = 0

    if "Churn_Probability" in predictions_df.columns:
        churn_rate = (predictions_df["Churn_Probability"] >= 0.5).mean() * 100
    else:
        churn_rate = 0.0

    acc   = metrics.get("Accuracy",  0) * 100
    auc   = metrics.get("ROC-AUC",   0) * 100
    f1    = metrics.get("F1 Score",  0) * 100

    summary_text = (
        f"This report presents the results of an AI-powered churn analysis conducted on the "
        f"'{dataset_name}' dataset containing {total_rows:,} customer records across {total_cols} "
        f"features. The analysis was performed using the ChurnIQ AutoML platform. The champion "
        f"model ({model_name}) achieved {acc:.1f}% accuracy and {auc:.1f}% ROC-AUC. "
        f"Of {total_pred:,} customers analyzed, {high_cnt:,} are classified as HIGH RISK "
        f"({(high_cnt/total_pred*100) if total_pred else 0:.1f}%), {med_cnt:,} as MEDIUM RISK, "
        f"and {low_cnt:,} as LOW RISK."
    )
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(55, 65, 81)
    pdf.multi_cell(0, 6, summary_text)
    pdf.ln(8)

    # KPI Grid
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_text_color(31, 41, 55)
    kpis = [
        ("Total Customers",   f"{total_pred:,}"),
        ("High Risk",         f"{high_cnt:,}"),
        ("Medium Risk",       f"{med_cnt:,}"),
        ("Low Risk",          f"{low_cnt:,}"),
        ("Predicted Churn Rate", f"{churn_rate:.1f}%"),
        ("Champion Model",    model_name),
        ("Model Accuracy",    f"{acc:.1f}%"),
        ("ROC-AUC Score",     f"{auc:.1f}%"),
        ("F1 Score",          f"{f1:.1f}%"),
        ("Data Quality Score",f"{dq_score:.0f} / 100"),
    ]
    for i, (k, v) in enumerate(kpis):
        pdf.kv_row(k, v, fill=(i % 2 == 0))

    # ── DATASET OVERVIEW ────────────────────────────────────────────────────────
    pdf.section_title("2", "Dataset Overview & Data Quality")
    dataset_kpis = [
        ("Dataset Name",  dataset_name),
        ("Total Rows",    f"{total_rows:,}"),
        ("Total Columns", str(total_cols)),
        ("Target Column", target_col),
        ("Data Quality Score", f"{dq_score:.1f} / 100"),
    ]
    for i, (k, v) in enumerate(dataset_kpis):
        pdf.kv_row(k, v, fill=(i % 2 == 0))

    # ── MODEL PERFORMANCE ───────────────────────────────────────────────────────
    pdf.section_title("3", "Model Performance")
    pdf.kv_row("Champion Model", model_name, fill=False)
    for i, (mk, mv) in enumerate(metrics.items()):
        if isinstance(mv, (int, float)):
            pdf.kv_row(mk, f"{mv:.4f}", fill=(i % 2 == 0))

    # ── FEATURE IMPORTANCE ──────────────────────────────────────────────────────
    if feature_importance:
        pdf.section_title("4", "Top Feature Importance")
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_fill_color(*LIGHT)
        pdf.cell(100, 6, "Feature", border=1, fill=True)
        pdf.cell(90, 6, "Importance Score", border=1, fill=True,
                 new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 9)
        for i, (feat, imp) in enumerate(feature_importance[:15]):
            pdf.set_fill_color(*LIGHT) if i % 2 == 0 else pdf.set_fill_color(*WHITE)
            pdf.cell(100, 5.5, str(feat), border=1, fill=(i%2==0))
            pdf.cell(90,  5.5, f"{imp:.4f}", border=1, fill=(i%2==0),
                     new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    # ── HIGH-RISK CUSTOMERS ──────────────────────────────────────────────────────
    if not high_risk_df.empty:
        pdf.section_title("5", "High-Risk Customer Accounts (Top 20)")
        cols_to_show = [c for c in high_risk_df.columns if c not in ["Prediction"]][:6]
        col_w = int(180 / len(cols_to_show)) if cols_to_show else 30

        pdf.set_font("Helvetica", "B", 8)
        pdf.set_fill_color(*LIGHT)
        for c in cols_to_show:
            pdf.cell(col_w, 6, str(c)[:18], border=1, fill=True)
        pdf.ln()

        pdf.set_font("Helvetica", "", 8)
        for i, (_, row) in enumerate(high_risk_df.head(20).iterrows()):
            for c in cols_to_show:
                val = str(row.get(c, ""))[:18]
                pdf.set_fill_color(*LIGHT) if i % 2 == 0 else pdf.set_fill_color(*WHITE)
                pdf.cell(col_w, 5.5, val, border=1, fill=(i%2==0))
            pdf.ln()

    # ── BUSINESS RECOMMENDATIONS ─────────────────────────────────────────────────
    if recommendations:
        pdf.section_title("6", "Business Recommendations")
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(31, 41, 55)
        for rec in recommendations:
            pdf.multi_cell(0, 5.5, f"\u2022  {rec}")
            pdf.ln(2)

    return bytes(pdf.output())
