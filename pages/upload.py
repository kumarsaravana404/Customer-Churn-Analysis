"""
pages/upload.py — Step 1: Upload Dataset
Handles CSV / XLSX upload, displays dataset overview and statistical summary.
"""

from typing import cast, Any
import pandas as pd
import streamlit as st
from utils.styles import page_header, section_header, kpi_card


def read_uploaded_file(uploaded_file: Any) -> pd.DataFrame:
    """Parse uploaded CSV or XLSX into a DataFrame."""
    name = str(uploaded_file.name).lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    elif name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file, engine="openpyxl")
    else:
        raise ValueError("Unsupported file format. Please upload CSV or XLSX.")


def render() -> None:
    page_header(
        "📂 Upload Your Dataset",
        "Upload a CSV or Excel file containing your customer data to begin the AI analysis.",
    )

    # ── Upload Widget ────────────────────────────────────────────────────────
    _ = st.markdown("""
    <div class='glass'>
        <div style='text-align:center; padding: 10px 0 20px'>
            <div style='font-size:3rem'>☁️</div>
            <div style='font-size:1.1rem; font-weight:600; color:#c7d2fe; margin-bottom:8px'>
                Drag & Drop your dataset here
            </div>
            <div style='font-size:0.85rem; color:#64748b'>
                Supported formats: <b style='color:#818cf8'>CSV</b> &nbsp;•&nbsp; <b style='color:#818cf8'>XLSX / XLS</b>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    uploaded = st.file_uploader(
        label="Upload Dataset",
        type=["csv", "xlsx", "xls"],
        help="Upload your customer dataset in CSV or Excel format.",
        label_visibility="collapsed",
    )

    if uploaded is None:
        # Show sample suggestions
        _ = st.markdown("<br>", unsafe_allow_html=True)
        section_header("💡 What datasets work well?", "")
        cols = st.columns(3)
        examples = [
            ("📱", "Telecom", "Tenure, Contract, Monthly Charges, Internet Service"),
            ("🏦", "Banking", "Credit Score, Balance, Products, Active Member"),
            ("☁️", "SaaS", "MRR, Login Count, Plan Type, Feature Usage"),
        ]
        for col, (icon, title, desc) in zip(cols, examples):
            with col:
                _ = st.markdown(f"""
                <div class='glass-sm' style='text-align:center'>
                    <div style='font-size:2rem'>{icon}</div>
                    <div style='font-weight:700; color:#c7d2fe; margin:6px 0'>{title}</div>
                    <div style='font-size:0.78rem; color:#64748b'>{desc}</div>
                </div>""", unsafe_allow_html=True)
        return

    # ── Parse File ────────────────────────────────────────────────────────────
    try:
        with st.spinner("⚙️ Reading dataset…"):
            df = read_uploaded_file(uploaded)
        st.success(f"✅ Dataset loaded: **{uploaded.name}** — {len(df):,} rows × {len(df.columns)} columns")
    except Exception as e:
        st.error(f"❌ Failed to read file: {e}")
        return

    # Store in session
    st.session_state["uploaded_df"]   = df
    st.session_state["dataset_name"]  = uploaded.name
    st.session_state["step_upload"]   = True

    # ── KPI Cards ─────────────────────────────────────────────────────────────
    section_header("📊 Dataset Overview", "")
    n_rows   = len(df)
    n_cols   = len(df.columns)
    n_miss   = int(cast(Any, df.isnull().sum().sum()))
    n_dup    = int(cast(Any, df.duplicated().sum()))
    miss_pct = round(n_miss / max(n_rows * n_cols, 1) * 100, 1)

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: _ = st.markdown(kpi_card(f"{n_rows:,}", "Total Rows",    "📋"), unsafe_allow_html=True)
    with c2: _ = st.markdown(kpi_card(f"{n_cols}",   "Total Columns", "📐"), unsafe_allow_html=True)
    with c3: _ = st.markdown(kpi_card(f"{n_miss:,}", "Missing Cells", "❓",
                                   color="amber" if n_miss > 0 else "green"), unsafe_allow_html=True)
    with c4: _ = st.markdown(kpi_card(f"{n_dup:,}",  "Duplicate Rows","🔁",
                                   color="amber" if n_dup > 0 else "green"), unsafe_allow_html=True)
    with c5: _ = st.markdown(kpi_card(f"{miss_pct}%","Missing %",     "📉",
                                   color="red" if miss_pct > 20 else ("amber" if miss_pct > 5 else "green")),
                          unsafe_allow_html=True)

    # ── Column Info Table ─────────────────────────────────────────────────────
    section_header("🗂️ Column Information", "")
    col_info = pd.DataFrame({
        "Column":     list(df.columns),
        "Data Type":  [str(df[c].dtype) for c in df.columns],
        "Non-Null":   [int(cast(Any, df[c].notna().sum())) for c in df.columns],
        "Null %":     [round(float(cast(Any, df[c].isnull().mean())) * 100, 1) for c in df.columns],
        "Unique":     [int(cast(Any, df[c].nunique(dropna=True))) for c in df.columns],
        "Sample":     [
            str(df[c].dropna().iloc[0]) if len(df[c].dropna()) > 0 else "—"
            for c in df.columns
        ],
    })
    st.dataframe(col_info, use_container_width=True, height=280)

    # ── Dataset Preview ───────────────────────────────────────────────────────
    section_header("👁️ Dataset Preview (First 10 Rows)", "")
    st.dataframe(df.head(10), use_container_width=True)

    # ── Statistical Summary ───────────────────────────────────────────────────
    section_header("📈 Statistical Summary", "")
    numeric_df = df.select_dtypes(include=["number"])
    if not numeric_df.empty:
        desc = numeric_df.describe().T.round(3)
        st.dataframe(desc, use_container_width=True)
    else:
        st.info("No numerical columns found for statistical summary.")

    # ── Proceed Button ────────────────────────────────────────────────────────
    _ = st.markdown("<br>", unsafe_allow_html=True)
    col_btn, col_tip = st.columns([1, 3])
    with col_btn:
        if st.button("🤖 Proceed to AI Analysis →", type="primary", use_container_width=True):
            st.session_state["current_step"] = "analysis"
            st.rerun()
    with col_tip:
        _ = st.markdown("""
        <div class='insight-box' style='margin-top:8px'>
            Next: The AI will automatically analyze your dataset, detect column types,
            compute a Data Quality Score, and suggest the target column.
        </div>""", unsafe_allow_html=True)
