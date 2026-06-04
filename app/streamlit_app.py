# pyright: reportUnusedCallResult=false
# pyright: reportUnknownMemberType=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false
# pyright: reportUnknownParameterType=false
# pyright: reportUnknownLambdaType=false

"""
Customer Churn Prediction & Explainable AI Dashboard
=====================================================
An enterprise-grade, portfolio-ready Machine Learning analytics platform.

Run with:
    streamlit run app/streamlit_app.py
"""

import os
import sys
import warnings
import json
import logging
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH  = os.path.join(BASE_DIR, "data", "Churn.csv")
MODEL_DIR  = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

# ─────────────────────────────────────────────────────────────────────────────
# LOGGING CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
os.makedirs(REPORT_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(REPORT_DIR, "predictions.log"), encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("ChurnApp")

# ─────────────────────────────────────────────────────────────────────────────
# ENVIRONMENT CHECK & VALIDATION
# ─────────────────────────────────────────────────────────────────────────────
def check_environment():
    missing = []
    if not os.path.exists(DATA_PATH):
        missing.append(f"Dataset 'Churn.csv' at {DATA_PATH}")
    
    required_files = ["best_model.pkl", "xgb_model.pkl", "scaler.pkl", "label_encoders.pkl", "feature_names.pkl"]
    for rf in required_files:
        path = os.path.join(MODEL_DIR, rf)
        if not os.path.exists(path):
            missing.append(f"Model artifact '{rf}' at {path}")
            
    return missing

missing_resources = check_environment()
if missing_resources:
    st.set_page_config(page_title="Environment Alert", page_icon="⚠️")
    st.error("### ⚠️ Environment Setup Incomplete")
    st.write("The application cannot launch because the following files are missing:")
    for item in missing_resources:
        st.write(f"- `{item}`")
    st.info("💡 **Resolution:** Run the pipeline training script `python train.py` first to process the data and generate model artifacts.")
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Churn AI Enterprise Platform",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# ENTERPRISE GLASSMORPHISM CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Outfit', sans-serif;
    color: #e2e8f0;
}

/* Main Area Dark Theme Override */
.main {
    background-color: #030712;
    background-image: 
        radial-gradient(at 0% 0%, rgba(99, 102, 241, 0.12) 0px, transparent 50%),
        radial-gradient(at 100% 100%, rgba(167, 139, 250, 0.08) 0px, transparent 50%);
}

/* Translucent Glassmorphism Containers */
.glass-container {
    background: rgba(17, 24, 39, 0.55);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 16px;
    padding: 24px;
    margin-bottom: 24px;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.4);
}

/* Glassmorphism KPI Dashboard Cards */
.kpi-card {
    background: rgba(17, 24, 39, 0.65);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 16px;
    padding: 20px 18px;
    box-shadow: 0 8px 24px 0 rgba(0, 0, 0, 0.35);
    text-align: center;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    margin-bottom: 12px;
}
.kpi-card:hover {
    transform: translateY(-4px);
    border-color: rgba(99, 102, 241, 0.35);
    box-shadow: 0 12px 30px 0 rgba(99, 102, 241, 0.18);
}
.kpi-value {
    font-size: 1.9rem;
    font-weight: 700;
    background: linear-gradient(90deg, #818cf8, #c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1.15;
}
.kpi-label {
    font-size: 0.76rem;
    color: #9ca3af;
    margin-top: 4px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}
.kpi-trend {
    font-size: 0.76rem;
    font-weight: 600;
    margin-top: 5px;
    display: inline-flex;
    align-items: center;
}

/* Styled Section Headers */
.section-header {
    font-size: 1.25rem;
    font-weight: 700;
    color: #f8fafc;
    border-left: 5px solid #818cf8;
    padding-left: 12px;
    margin: 24px 0 16px 0;
    text-shadow: 0 2px 4px rgba(0, 0, 0, 0.3);
}

/* Alert Boxes with soft blurs */
.alert-high {
    background: rgba(239, 68, 68, 0.12);
    border: 1px solid rgba(239, 68, 68, 0.35);
    border-radius: 12px;
    padding: 18px;
    color: #fca5a5;
    box-shadow: 0 4px 18px rgba(239,68,68,0.1);
}
.alert-medium {
    background: rgba(245, 158, 11, 0.12);
    border: 1px solid rgba(245, 158, 11, 0.35);
    border-radius: 12px;
    padding: 18px;
    color: #fde047;
    box-shadow: 0 4px 18px rgba(245,158,11,0.1);
}
.alert-low {
    background: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(16, 185, 129, 0.35);
    border-radius: 12px;
    padding: 18px;
    color: #6ee7b7;
    box-shadow: 0 4px 18px rgba(16,185,129,0.1);
}

/* Highlight boxes for insights */
.insight-box {
    background: rgba(99, 102, 241, 0.07);
    border-left: 3px solid #818cf8;
    padding: 12px 16px;
    border-radius: 0 10px 10px 0;
    margin: 8px 0;
    color: #c7d2fe;
    font-size: 0.9rem;
}
.rec-box {
    background: rgba(16, 185, 129, 0.07);
    border-left: 3px solid #34d399;
    padding: 12px 16px;
    border-radius: 0 10px 10px 0;
    margin: 8px 0;
    color: #a7f3d0;
    font-size: 0.9rem;
}

hr { border-color: rgba(99, 102, 241, 0.15) !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# LOAD CORE DATASETS & ARTIFACTS
# ─────────────────────────────────────────────────────────────────────────────
def segment_customer(row):
    """Segment customers dynamically using tenure and monthly charges."""
    if row['MonthlyCharges'] >= 80 and row['tenure'] >= 24:
        return 'High Value'
    elif row['MonthlyCharges'] <= 40 or row['tenure'] <= 12:
        return 'Low Value'
    else:
        return 'Medium Value'

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())
    df['Churn_Binary'] = (df['Churn'] == 'Yes').astype(int)
    df['Segment'] = df.apply(segment_customer, axis=1)
    return df

@st.cache_resource
def load_model_artifacts():
    artifacts = {}
    try:
        artifacts['model']          = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))
        artifacts['scaler']         = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
        artifacts['label_encoders'] = joblib.load(os.path.join(MODEL_DIR, "label_encoders.pkl"))
        artifacts['feature_names']  = joblib.load(os.path.join(MODEL_DIR, "feature_names.pkl"))
        
        xgb_path = os.path.join(MODEL_DIR, "xgb_model.pkl")
        if os.path.exists(xgb_path):
            artifacts['xgb_model'] = joblib.load(xgb_path)
        else:
            artifacts['xgb_model'] = artifacts['model']
            
        artifacts['trained'] = True
    except Exception as e:
        logger.error(f"Failed to load model artifacts: {e}", exc_info=True)
        artifacts['trained'] = False
    return artifacts

@st.cache_data
def load_model_results():
    path = os.path.join(REPORT_DIR, "model_results.json")
    if os.path.exists(path):
        try:
            with open(path) as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed to load model_results.json: {e}")
    return None

def _plotly_dark(**extra):
    """Layout override settings for premium look visual charts."""
    base = dict(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font_color='#e2e8f0',
        xaxis=dict(gridcolor='rgba(255,255,255,0.06)', zeroline=False),
        yaxis=dict(gridcolor='rgba(255,255,255,0.06)', zeroline=False),
    )
    base.update(extra)
    return base


# ─────────────────────────────────────────────────────────────────────────────
# PRE-COMPUTE ALL DATASET PREDICTIONS (SCORING ON LOAD)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data
def get_dataset_predictions():
    """Applies pipeline to score predictions across the entire database."""
    df_raw = df.copy()
    df_raw.drop(columns=['customerID', 'Churn', 'Churn_Binary', 'Segment'], inplace=True, errors='ignore')
    
    # Preprocessor features engineering
    df_raw['Charges_to_Tenure_Ratio'] = df_raw['MonthlyCharges'] / (df_raw['tenure'] + 1)
    df_raw['Tenure_Cohort'] = pd.cut(df_raw['tenure'], bins=[-1, 12, 24, 48, 72], 
                                     labels=['0-12mo', '13-24mo', '25-48mo', '49-72mo']).astype(str)
    
    le_dict = arts['label_encoders']
    scaler  = arts['scaler']
    features = arts['feature_names']
    
    # Safe categorical translation
    for col in df_raw.select_dtypes(include='object').columns:
        if col in le_dict:
            classes = le_dict[col].classes_
            df_raw[col] = df_raw[col].apply(
                lambda x: le_dict[col].transform([x])[0] if x in classes else le_dict[col].transform([classes[0]])[0]
            )
            
    df_raw = df_raw.reindex(columns=features, fill_value=0)
    X_scaled = scaler.transform(df_raw)
    
    probs = arts['model'].predict_proba(X_scaled)[:, 1]
    
    df_scored = df.copy()
    df_scored['Churn_Probability'] = probs
    df_scored['Predicted_Churn'] = (probs >= 0.5).astype(int)
    df_scored['Risk_Level'] = df_scored['Churn_Probability'].apply(
        lambda p: 'High' if p >= 0.7 else ('Medium' if p >= 0.3 else 'Low')
    )
    return df_scored


# ─────────────────────────────────────────────────────────────────────────────
# PDF EXPORT GENERATOR
# ─────────────────────────────────────────────────────────────────────────────
def generate_pdf_report(customer_raw, prob, risk_level, recs):
    """Generates a warning-free FPDF report using modern enums."""
    from fpdf import FPDF
    from fpdf.enums import XPos, YPos
    
    class PDF(FPDF):
        def header(self):
            # Corporate blue gray background header
            self.set_fill_color(15, 23, 42)
            self.rect(0, 0, 210, 36, 'F')
            
            self.set_y(10)
            self.set_font("Helvetica", "B", 18)
            self.set_text_color(255, 255, 255)
            self.cell(0, 8, "CUSTOMER CHURN RISK PROFILE", align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            self.set_font("Helvetica", "I", 10)
            self.cell(0, 5, "Explainable AI (XAI) Business Analytics Tool", align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            self.ln(15)
            
        def footer(self):
            self.set_y(-15)
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(156, 163, 175)
            self.cell(0, 10, f"Page {self.page_no()} | Generated by Churn AI Platform", align="C")
            
    pdf = PDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_y(40)
    
    # Section 1: Executive Summary
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(79, 70, 229) # Indigo
    pdf.cell(0, 8, "1. Risk Summary", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_draw_color(79, 70, 229)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(4)
    
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(55, 65, 81)
    summary_text = (
        f"This profile presents a churn evaluation of the customer utilizing the benchmark model pipeline. "
        f"The prediction calculates a Churn Probability of {prob*100:.1f}%, classifying the account as {risk_level.upper()} RISK."
    )
    pdf.multi_cell(0, 5, summary_text)
    pdf.ln(4)
    
    # Risk alert block
    pdf.set_font("Helvetica", "B", 11)
    if risk_level == "High":
        pdf.set_fill_color(254, 226, 226) # light red
        pdf.set_text_color(220, 38, 38) # red text
        pdf.cell(0, 8, f"  STATUS: HIGH CHURN RISK ({prob*100:.1f}%)  ", fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C", border=1)
    elif risk_level == "Medium":
        pdf.set_fill_color(254, 243, 199) # light amber
        pdf.set_text_color(217, 119, 6) # amber text
        pdf.cell(0, 8, f"  STATUS: MEDIUM CHURN RISK ({prob*100:.1f}%)  ", fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C", border=1)
    else:
        pdf.set_fill_color(209, 250, 229) # light green
        pdf.set_text_color(5, 150, 105) # green text
        pdf.cell(0, 8, f"  STATUS: LOW CHURN RISK ({prob*100:.1f}%)  ", fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C", border=1)
    pdf.ln(6)
    
    # Section 2: Input parameters
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(79, 70, 229)
    pdf.cell(0, 8, "2. Customer Account Parameters", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(4)
    
    # Table headers
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_fill_color(243, 244, 246)
    pdf.set_text_color(31, 41, 55)
    pdf.cell(60, 6, "Customer Attribute", border=1, fill=True)
    pdf.cell(130, 6, "Input Value", border=1, fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(75, 85, 99)
    
    mapping_keys = {
        'gender': 'Gender',
        'SeniorCitizen': 'Senior Citizen (0/1)',
        'Partner': 'Partner Status',
        'Dependents': 'Dependents Status',
        'tenure': 'Tenure (months)',
        'PhoneService': 'Phone Service',
        'MultipleLines': 'Multiple Lines',
        'InternetService': 'Internet Service Type',
        'OnlineSecurity': 'Online Security Addon',
        'OnlineBackup': 'Online Backup Addon',
        'DeviceProtection': 'Device Protection Addon',
        'TechSupport': 'Tech Support Addon',
        'StreamingTV': 'Streaming TV Service',
        'StreamingMovies': 'Streaming Movies Service',
        'Contract': 'Contract Type',
        'PaperlessBilling': 'Paperless Billing',
        'PaymentMethod': 'Payment Method',
        'MonthlyCharges': 'Monthly Charges ($)',
        'TotalCharges': 'Total Charges ($)',
    }
    
    for key, val in customer_raw.items():
        if key in mapping_keys:
            pdf.cell(60, 5.5, mapping_keys[key], border=1)
            pdf.cell(130, 5.5, str(val), border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            
    pdf.ln(6)
    
    # Section 3: Recommendations
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(79, 70, 229)
    pdf.cell(0, 8, "3. Targeted Retention Tactics", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(4)
    
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(31, 41, 55)
    for r in recs:
        pdf.multi_cell(0, 5, f"- {r}")
        pdf.ln(2) # Coordinate reset and spacing
        
    return bytes(pdf.output())


# ─────────────────────────────────────────────────────────────────────────────
# LOAD RESOURCES
# ─────────────────────────────────────────────────────────────────────────────
df   = load_data()
arts = load_model_artifacts()
results_json = load_model_results()
df_scored = get_dataset_predictions()

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR FILTERS (AFFECTING ALL DOWNSTREAM PAGES)
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 10px 0 5px'>
        <div style='font-size:2.8rem; text-shadow: 0 4px 10px rgba(99,102,241,0.4)'>🔮</div>
        <div style='font-size:1.25rem; font-weight:800; color:#818cf8; letter-spacing: 0.05em'>Churn AI Platform</div>
        <div style='font-size:0.75rem; color:#9ca3af; margin-top:2px'>Explainable Machine Learning</div>
    </div>
    <hr style='border-color:rgba(99,102,241,0.25);margin:10px 0'/>
    """, unsafe_allow_html=True)

    page = st.selectbox(
        "Page Selector",
        [
            "🏠 Executive Summary",
            "👥 Customer Segmentation",
            "📊 Feature Importance",
            "💰 Revenue Risk Analysis",
            "📈 Cohort Retention",
            "🎯 Risk Distribution",
            "🧠 What-If Simulator",
            "📋 Predict Churn",
            "🧠 Explainable AI",
            "📉 Model Performance",
            "💡 Business Insights"
        ],
        index=0
    )

    st.markdown("<hr style='border-color:rgba(99,102,241,0.25);margin:10px 0'/>", unsafe_allow_html=True)
    st.markdown("### 🔧 Advanced Filters")
    
    contract_opts = ["All Contracts"] + list(df['Contract'].unique())
    contract_filter = st.selectbox("Contract Type", contract_opts, index=0)
    
    internet_opts = ["All Services"] + list(df['InternetService'].unique())
    internet_filter = st.selectbox("Internet Service Type", internet_opts, index=0)
    
    payment_opts = ["All Payments"] + list(df['PaymentMethod'].unique())
    payment_filter = st.selectbox("Payment Method", payment_opts, index=0)
    
    min_t, max_t = int(df['tenure'].min()), int(df['tenure'].max())
    tenure_range = st.slider("Tenure Range (Months)", min_t, max_t, (min_t, max_t))

# ─────────────────────────────────────────────────────────────────────────────
# APPLY SIDEBAR FILTERS DYNAMICALLY
# ─────────────────────────────────────────────────────────────────────────────
df_scored_filtered = df_scored.copy()
if contract_filter != "All Contracts":
    df_scored_filtered = df_scored_filtered[df_scored_filtered['Contract'] == contract_filter]
if internet_filter != "All Services":
    df_scored_filtered = df_scored_filtered[df_scored_filtered['InternetService'] == internet_filter]
if payment_filter != "All Payments":
    df_scored_filtered = df_scored_filtered[df_scored_filtered['PaymentMethod'] == payment_filter]
df_scored_filtered = df_scored_filtered[df_scored_filtered['tenure'].between(*tenure_range)]

# Sync non-scored dataframe matching indices
df_filtered = df[df['customerID'].isin(df_scored_filtered['customerID'])]


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 1 – EXECUTIVE SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
if page == "🏠 Executive Summary":
    st.markdown("""
    <h1 class="glow-title">Executive Churn Intelligence</h1>
    <p style='color:#9ca3af;margin-top:0'>Enterprise Portfolio Analytics Dashboard</p>
    """, unsafe_allow_html=True)
    
    o_col1, o_col2 = st.columns([3, 2])
    with o_col1:
        st.markdown("<div class='section-header'>Project Executive Overview</div>", unsafe_allow_html=True)
        st.write("""
        Customer attrition causes substantial recurring revenue losses. Keeping accounts active is up to **5x cheaper** than customer acquisition.
        This platform leverages Machine Learning classifiers to predict churn probabilities across customer accounts before cancellation occurs. 
        It integrates **SHAP (Explainable AI)** to deliver individual feature contributions, translating predictions into clear, rules-based business save strategies.
        """)
    with o_col2:
        st.markdown("<div class='section-header'>Strategic Objective</div>", unsafe_allow_html=True)
        st.markdown("""
        - **Goal:** Defend Monthly Recurring Revenue (MRR) by targeting high-risk churn cohorts.
        - **Tactic:** Deploy targeted contract conversions and account check-ins driven by predictive models.
        """)

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── KPI Cards ────────────────────────────────────────────────────────────
    total_acc   = len(df_scored_filtered)
    churn_hist  = df_scored_filtered['Churn_Binary'].sum()
    churn_rate  = (churn_hist / total_acc * 100) if total_acc > 0 else 0
    ret_rate    = 100 - churn_rate
    
    # Active predictive risk (MRR / ARR of predicted churners)
    predicted_churners = df_scored_filtered[df_scored_filtered['Predicted_Churn'] == 1]
    monthly_risk_mrr = predicted_churners['MonthlyCharges'].sum()
    annual_risk_arr = monthly_risk_mrr * 12

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    kpi_items = [
        (c1, f"{total_acc:,}", "Active Cohort Size", "👥", "Total customers matching active filters", "trend-none", ""),
        (c2, f"{churn_hist:,}", "Historical Churned", "⚠️", "Historical cancellations in filtered set", "trend-none", ""),
        (c3, f"{churn_rate:.1f}%", "Churn Rate (Hist)", "📉", "Percentage of historical customer cancellations", "trend-up", "🔺 26% Baseline"),
        (c4, f"{ret_rate:.1f}%", "Retention Rate", "✅", "Percentage of historical accounts retained", "trend-down", "🔻 74% Baseline"),
        (c5, f"${monthly_risk_mrr:,.0f}", "Monthly Revenue Risk", "💰", "MRR of predicted churners (probability >= 50%)", "trend-up", "🔺 Active MRR"),
        (c6, f"${annual_risk_arr:,.0f}", "Annualized Risk", "💵", "Annualized contract revenue at churn risk", "trend-up", "🔺 Active ARR"),
    ]
    for col, val, label, icon, tooltip, trend_class, trend_lbl in kpi_items:
        with col:
            st.markdown(f"""
            <div class="kpi-card" title="{tooltip}">
                <div style='font-size:1.3rem; margin-bottom: 2px'>{icon}</div>
                <div class="kpi-value">{val}</div>
                <div class="kpi-label">{label}</div>
                <div class="kpi-trend {trend_class}">{trend_lbl}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Charts Row
    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("<div class='section-header'>Churn Distribution by Contract Type</div>", unsafe_allow_html=True)
        ct = df_filtered.groupby(['Contract','Churn'])['customerID'].count().reset_index()
        ct.columns = ['Contract','Churn','Count']
        fig = px.bar(ct, x='Contract', y='Count', color='Churn',
                     barmode='group',
                     color_discrete_map={'Yes':'#f87171','No':'#34d399'},
                     template='plotly_dark')
        fig.update_layout(_plotly_dark(height=320, legend_title_text='Churned', margin=dict(l=10,r=10,t=10,b=10)))
        st.plotly_chart(fig, width='stretch')

    with col_r:
        st.markdown("<div class='section-header'>Monthly Billing Distribution by Churn</div>", unsafe_allow_html=True)
        fig = px.histogram(df_filtered, x='MonthlyCharges', color='Churn',
                           nbins=35, barmode='overlay', opacity=0.7,
                           color_discrete_map={'Yes':'#f87171','No':'#34d399'},
                           template='plotly_dark')
        fig.update_layout(_plotly_dark(height=320, margin=dict(l=10,r=10,t=10,b=10)))
        st.plotly_chart(fig, width='stretch')


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 2 – CUSTOMER SEGMENTATION
# ─────────────────────────────────────────────────────────────────────────────
elif page == "👥 Customer Segmentation":
    st.markdown("<h1 class='glow-title'>Customer Value Segmentation</h1>", unsafe_allow_html=True)
    st.write("Group customers based on lifetime metrics to target retention investments efficiently.")
    
    seg_summary = df_filtered.groupby('Segment').agg(
        Count=('customerID', 'count'),
        Churn_Rate=('Churn_Binary', lambda x: f"{x.mean()*100:.1f}%"),
        Avg_Monthly_Charges=('MonthlyCharges', 'mean'),
        Avg_Tenure=('tenure', 'mean')
    ).reset_index()
    
    sc1, sc2, sc3 = st.columns(3)
    for i, row in seg_summary.iterrows():
        col = [sc1, sc2, sc3][i]
        with col:
            st.markdown(f"""
            <div class='kpi-card'>
                <div style='font-size:1.1rem; font-weight:700; color:#c084fc'>{row['Segment']} Segment</div>
                <div style='font-size:1.8rem; font-weight:800; margin: 4px 0'>{row['Count']:,} Users</div>
                <div style='font-size:0.85rem; color:#9ca3af'>
                    <b>Churn:</b> {row['Churn_Rate']} | <b>Charges:</b> ${row['Avg_Monthly_Charges']:.1f}/mo <br>
                    <b>Tenure:</b> {row['Avg_Tenure']:.1f} months
                </div>
            </div>
            """, unsafe_allow_html=True)
            
    st.markdown("<hr>", unsafe_allow_html=True)
    
    col_plot1, col_plot2 = st.columns([3, 2])
    with col_plot1:
        st.markdown("<div class='section-header'>Segment Profile (Tenure vs Monthly Charges)</div>", unsafe_allow_html=True)
        fig_scatter = px.scatter(
            df_filtered, x='tenure', y='MonthlyCharges', color='Segment',
            color_discrete_map={'High Value': '#c084fc', 'Medium Value': '#6366f1', 'Low Value': '#f87171'},
            opacity=0.6, template='plotly_dark'
        )
        fig_scatter.update_layout(_plotly_dark(height=400, margin=dict(l=10,r=10,t=10,b=10)))
        st.plotly_chart(fig_scatter, width='stretch')
        
    with col_plot2:
        st.markdown("<div class='section-header'>Segment Mix</div>", unsafe_allow_html=True)
        fig_pie = px.pie(
            seg_summary, names='Segment', values='Count',
            color='Segment', color_discrete_map={'High Value': '#c084fc', 'Medium Value': '#6366f1', 'Low Value': '#f87171'},
            hole=0.45, template='plotly_dark'
        )
        fig_pie.update_layout(_plotly_dark(height=350, margin=dict(l=10,r=10,t=10,b=10)))
        st.plotly_chart(fig_pie, width='stretch')


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 3 – FEATURE IMPORTANCE
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📊 Feature Importance":
    st.markdown("<h1 class='glow-title'>Global Feature Importance</h1>", unsafe_allow_html=True)
    st.write("Understand which parameters play the largest role in overall model predictions.")
    
    xgb_model = arts['xgb_model']
    feature_names = arts['feature_names']
    
    if hasattr(xgb_model, 'feature_importances_'):
        importances = xgb_model.feature_importances_
        feat_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importances
        }).sort_values('Importance', ascending=True).tail(10)
        
        col_c, col_t = st.columns([3, 2])
        with col_c:
            st.markdown("<div class='section-header'>Top 10 Global Drivers (XGBoost)</div>", unsafe_allow_html=True)
            fig_fi = px.bar(
                feat_df, x='Importance', y='Feature', orientation='h',
                color='Importance', color_continuous_scale='Viridis',
                template='plotly_dark'
            )
            fig_fi.update_layout(_plotly_dark(height=400, coloraxis_showscale=False, margin=dict(l=10,r=10,t=10,b=10)))
            st.plotly_chart(fig_fi, width='stretch')
            
        with col_t:
            st.markdown("<div class='section-header'>Feature Interpretations</div>", unsafe_allow_html=True)
            st.markdown("""
            - **Contract (Month-to-month):** Highest predictor. Reflects zero cancellation switching costs.
            - **Tenure Length:** Captures customer lifecycle stage; short tenure accounts represent immediate risk.
            - **Monthly Charges:** Highlights pricing friction. Premium fees trigger customer value evaluation.
            - **Online Security / Tech Support:** Bundling these options increases customer satisfaction and raises stickiness.
            """)
    else:
        st.error("Model feature importances could not be evaluated.")


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 4 – REVENUE RISK ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
elif page == "💰 Revenue Risk Analysis":
    st.markdown("<h1 class='glow-title'>Financial Revenue at Risk</h1>", unsafe_allow_html=True)
    st.write("Measures the dollar-level exposure across active accounts predicted to churn.")
    
    predicted_churners = df_scored_filtered[df_scored_filtered['Predicted_Churn'] == 1]
    total_mrr = df_scored_filtered['MonthlyCharges'].sum()
    mrr_risk = predicted_churners['MonthlyCharges'].sum()
    arr_risk = mrr_risk * 12
    pct_risk = (mrr_risk / total_mrr * 100) if total_mrr > 0 else 0
    
    rc1, rc2, rc3, rc4 = st.columns(4)
    with rc1:
        st.markdown(f"""
        <div class='kpi-card'>
            <div style='font-size:1.3rem'>💼</div>
            <div class='kpi-value'>${total_mrr:,.0f}</div>
            <div class='kpi-label'>Total Active MRR</div>
        </div>""", unsafe_allow_html=True)
    with rc2:
        st.markdown(f"""
        <div class='kpi-card'>
            <div style='font-size:1.3rem'>⚠️</div>
            <div class='kpi-value' style='background:linear-gradient(90deg,#ef4444,#f87171);-webkit-background-clip:text;'>${mrr_risk:,.0f}</div>
            <div class='kpi-label'>Monthly MRR Risk</div>
        </div>""", unsafe_allow_html=True)
    with rc3:
        st.markdown(f"""
        <div class='kpi-card'>
            <div style='font-size:1.3rem'>📅</div>
            <div class='kpi-value' style='background:linear-gradient(90deg,#ef4444,#f87171);-webkit-background-clip:text;'>${arr_risk:,.0f}</div>
            <div class='kpi-label'>Annualized ARR Risk</div>
        </div>""", unsafe_allow_html=True)
    with rc4:
        st.markdown(f"""
        <div class='kpi-card'>
            <div style='font-size:1.3rem'>📊</div>
            <div class='kpi-value'>{pct_risk:.1f}%</div>
            <div class='kpi-label'>% MRR At Risk</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)
    
    c_pm, c_ct = st.columns(2)
    with c_pm:
        st.markdown("<div class='section-header'>MRR at Risk by Payment Method</div>", unsafe_allow_html=True)
        r_pay = predicted_churners.groupby('PaymentMethod')['MonthlyCharges'].sum().reset_index()
        fig_pay = px.bar(r_pay, x='PaymentMethod', y='MonthlyCharges', color='MonthlyCharges',
                         color_continuous_scale='Reds', text=r_pay['MonthlyCharges'].apply(lambda x: f"${x:,.0f}"),
                         template='plotly_dark')
        fig_pay.update_traces(textposition='outside')
        fig_pay.update_layout(_plotly_dark(height=300, coloraxis_showscale=False, yaxis_title='MRR Risk ($)', margin=dict(l=10,r=10,t=10,b=10)))
        st.plotly_chart(fig_pay, width='stretch')
        
    with c_ct:
        st.markdown("<div class='section-header'>MRR at Risk by Contract Type</div>", unsafe_allow_html=True)
        r_con = predicted_churners.groupby('Contract')['MonthlyCharges'].sum().reset_index()
        fig_con = px.bar(r_con, x='Contract', y='MonthlyCharges', color='MonthlyCharges',
                         color_continuous_scale='Reds', text=r_con['MonthlyCharges'].apply(lambda x: f"${x:,.0f}"),
                         template='plotly_dark')
        fig_con.update_traces(textposition='outside')
        fig_con.update_layout(_plotly_dark(height=300, coloraxis_showscale=False, yaxis_title='MRR Risk ($)', margin=dict(l=10,r=10,t=10,b=10)))
        st.plotly_chart(fig_con, width='stretch')

    st.markdown("<div class='section-header'>📋 Top 100 Churn Risk Accounts</div>", unsafe_allow_html=True)
    risk_list = df_scored_filtered[['customerID', 'tenure', 'Contract', 'MonthlyCharges', 'TotalCharges', 'Churn_Probability', 'Risk_Level']].sort_values('Churn_Probability', ascending=False).head(100)
    st.dataframe(
        risk_list.style.format({
            'Churn_Probability': '{:.2%}',
            'MonthlyCharges': '${:,.2f}',
            'TotalCharges': '${:,.2f}'
        }),
        width='stretch'
    )


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 5 – COHORT RETENTION ANALYSIS (NEW)
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📈 Cohort Retention":
    st.markdown("<h1 class='glow-title'>Cohort Retention Analysis</h1>", unsafe_allow_html=True)
    st.write("Survival curves visualizing customer retention probabilities grouped by contract type over time.")
    
    # Calculate Kaplan-Meier style survival curves
    retention_data = []
    for c_type in df_filtered['Contract'].unique():
        df_c = df_filtered[df_filtered['Contract'] == c_type]
        total_c = len(df_c)
        if total_c == 0:
            continue
        for t in range(0, 73):
            survived = (df_c['tenure'] >= t).sum()
            pct = (survived / total_c) * 100
            retention_data.append({
                'Contract Type': c_type,
                'Month': t,
                'Retention Probability (%)': pct
            })
            
    df_ret = pd.DataFrame(retention_data)
    
    col_curve, col_stats = st.columns([3, 2])
    
    with col_curve:
        st.markdown("<div class='section-header'>Customer Retention Curves (Tenure Month 0–72)</div>", unsafe_allow_html=True)
        fig_ret = px.line(
            df_ret, x='Month', y='Retention Probability (%)', color='Contract Type',
            color_discrete_map={'Month-to-month': '#ef4444', 'One year': '#f59e0b', 'Two year': '#10b981'},
            template='plotly_dark'
        )
        fig_ret.update_layout(_plotly_dark(height=400, yaxis_range=[0, 105], margin=dict(l=10,r=10,t=10,b=10)))
        st.plotly_chart(fig_ret, width='stretch')
        
    with col_stats:
        st.markdown("<div class='section-header'>Median Lifespan Summary</div>", unsafe_allow_html=True)
        
        # Compute median tenure (month where probability falls below 50%)
        medians = {}
        for c_type in df_filtered['Contract'].unique():
            df_slice = df_ret[df_ret['Contract Type'] == c_type]
            under_50 = df_slice[df_slice['Retention Probability (%)'] < 50]
            if not under_50.empty:
                medians[c_type] = f"{under_50.iloc[0]['Month']} Months"
            else:
                medians[c_type] = "> 72 Months (Stable)"
                
        st.write("The *Median Customer Lifespan* reflects the month at which 50% of the starting cohort has churned:")
        for contract_lbl, med_time in medians.items():
            color = '#34d399' if 'Stable' in med_time else ('#fbbf24' if 'One' in contract_lbl else '#f87171')
            st.markdown(f"- **{contract_lbl} Contracts:** <span style='color:{color};font-weight:700'>{med_time}</span>", unsafe_allow_html=True)
            
        st.markdown("""
        <div class='insight-box'>
            <b>Takeaway:</b> Month-to-month contracts have a steep retention decay. Converting month-to-month accounts 
            to annual contracts shifts customers from the red decay curve to the stable green curve, creating substantial business LTV.
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 6 – RISK DISTRIBUTION ANALYSIS (NEW)
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🎯 Risk Distribution":
    st.markdown("<h1 class='glow-title'>Risk Distribution Analysis</h1>", unsafe_allow_html=True)
    st.write("Understand the density of churn risk scores across the active population.")
    
    low_count = (df_scored_filtered['Risk_Level'] == 'Low').sum()
    med_count = (df_scored_filtered['Risk_Level'] == 'Medium').sum()
    high_count = (df_scored_filtered['Risk_Level'] == 'High').sum()
    total_risk = len(df_scored_filtered)
    
    rc1, rc2, rc3 = st.columns(3)
    with rc1:
        st.markdown(f"""
        <div class='kpi-card'>
            <div style='font-size:1.1rem;font-weight:700;color:#10b981'>Low Risk (< 30%)</div>
            <div style='font-size:1.8rem;font-weight:800'>{low_count:,} Accounts</div>
            <div style='font-size:0.8rem;color:#9ca3af'>{(low_count/total_risk*100) if total_risk>0 else 0:.1f}% share</div>
        </div>""", unsafe_allow_html=True)
    with rc2:
        st.markdown(f"""
        <div class='kpi-card'>
            <div style='font-size:1.1rem;font-weight:700;color:#f59e0b'>Medium Risk (30% - 70%)</div>
            <div style='font-size:1.8rem;font-weight:800'>{med_count:,} Accounts</div>
            <div style='font-size:0.8rem;color:#9ca3af'>{(med_count/total_risk*100) if total_risk>0 else 0:.1f}% share</div>
        </div>""", unsafe_allow_html=True)
    with rc3:
        st.markdown(f"""
        <div class='kpi-card'>
            <div style='font-size:1.1rem;font-weight:700;color:#ef4444'>High Risk (>= 70%)</div>
            <div style='font-size:1.8rem;font-weight:800'>{high_count:,} Accounts</div>
            <div style='font-size:0.8rem;color:#9ca3af'>{(high_count/total_risk*100) if total_risk>0 else 0:.1f}% share</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)
    
    st.markdown("<div class='section-header'>Churn Risk Probability Density Function (PDF)</div>", unsafe_allow_html=True)
    
    fig_dens = px.histogram(
        df_scored_filtered, x='Churn_Probability', nbins=50, 
        color_discrete_sequence=['#818cf8'], template='plotly_dark'
    )
    
    # Add vertical threshold line indicators
    fig_dens.add_vline(x=0.3, line_width=2, line_dash="dash", line_color="#34d399", 
                      annotation_text="Low Risk Boundary", annotation_position="top left")
    fig_dens.add_vline(x=0.7, line_width=2, line_dash="dash", line_color="#f87171",
                      annotation_text="High Risk Boundary", annotation_position="top right")
                      
    fig_dens.update_layout(_plotly_dark(height=400, xaxis_title='Predicted Churn Probability', yaxis_title='Account Count', margin=dict(l=10,r=10,t=10,b=10)))
    st.plotly_chart(fig_dens, width='stretch')


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 7 – WHAT-IF CHURN SIMULATOR (NEW)
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🧠 What-If Simulator":
    st.markdown("<h1 class='glow-title'>🧠 What-If Churn Simulator</h1>", unsafe_allow_html=True)
    st.write("Slide parameters dynamically to simulate predicted churn impacts in real-time.")
    
    model    = arts['model']
    scaler   = arts['scaler']
    le_dict  = arts['label_encoders']
    features = arts['feature_names']
    
    # Set up interactive inputs in two columns (Instant re-runs, no st.form!)
    inp_l, inp_r = st.columns(2)
    
    with inp_l:
        st.markdown("**👤 Demographics & Contract**")
        sim_contract = st.selectbox("Contract Type", ["Month-to-month","One year","Two year"])
        sim_tenure   = st.slider("Tenure (Months)", 0, 72, 12)
        sim_charges  = st.slider("Monthly Charges ($)", 18.0, 120.0, 65.0, step=0.5)
        sim_total    = st.number_input("Total Charges ($)", value=float(sim_charges * sim_tenure), step=10.0)
        sim_gender   = st.selectbox("Gender", ["Male", "Female"])
        sim_senior   = st.selectbox("Senior Citizen", ["No", "Yes"])
        sim_partner  = st.selectbox("Partner Status", ["Yes", "No"])
        sim_depend   = st.selectbox("Dependents Status", ["Yes", "No"])
        
    with inp_r:
        st.markdown("**📡 Services Add-ons**")
        sim_internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        sim_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
        sim_support  = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
        sim_backup   = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
        sim_protect  = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
        sim_payment  = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
        sim_bill     = st.selectbox("Paperless Billing", ["Yes", "No"])
        sim_phone    = st.selectbox("Phone Service", ["Yes", "No"])
        sim_multiple = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
        sim_tv       = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        sim_movies   = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

    # Build input query
    raw_sim = {
        'gender': sim_gender,
        'SeniorCitizen': 1 if sim_senior == "Yes" else 0,
        'Partner': sim_partner,
        'Dependents': sim_depend,
        'tenure': sim_tenure,
        'PhoneService': sim_phone,
        'MultipleLines': sim_multiple,
        'InternetService': sim_internet,
        'OnlineSecurity': sim_security,
        'OnlineBackup': sim_backup,
        'DeviceProtection': sim_protect,
        'TechSupport': sim_support,
        'StreamingTV': sim_tv,
        'StreamingMovies': sim_movies,
        'Contract': sim_contract,
        'PaperlessBilling': sim_bill,
        'PaymentMethod': sim_payment,
        'MonthlyCharges': sim_charges,
        'TotalCharges': sim_total,
        # Preprocessor engineered features
        'Charges_to_Tenure_Ratio': sim_charges / (sim_tenure + 1),
        'Tenure_Cohort': pd.cut([sim_tenure], bins=[-1, 12, 24, 48, 72], labels=['0-12mo', '13-24mo', '25-48mo', '49-72mo']).astype(str)[0]
    }
    
    # Process inputs
    inp_df = pd.DataFrame([raw_sim])
    for col in inp_df.select_dtypes(include='object').columns:
        if col in le_dict:
            classes = le_dict[col].classes_
            inp_df[col] = le_dict[col].transform(inp_df[col].astype(str)) if raw_sim[col] in classes else le_dict[col].transform([classes[0]])
            
    inp_df = inp_df.reindex(columns=features, fill_value=0)
    inp_scaled = scaler.transform(inp_df)
    
    # Predict Churn probability
    prob = model.predict_proba(inp_scaled)[0][1]
    
    # Risk Level Alert
    if prob >= 0.7:
        risk = "High"
        alert_class = "alert-high"
    elif prob >= 0.3:
        risk = "Medium"
        alert_class = "alert-medium"
    else:
        risk = "Low"
        alert_class = "alert-low"

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("### 📊 Simulated Predictions Analysis")
    
    c_gauge, c_alert = st.columns([1, 2])
    
    with c_gauge:
        fig_g = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            number={'suffix':'%','font':{'size':32,'color':'white'}},
            gauge={
                'axis': {'range': [0, 100], 'tickcolor': '#9ca3af'},
                'bar': {'color': '#ef4444' if risk == "High" else ('#f59e0b' if risk == "Medium" else '#10b981')},
                'bgcolor': 'rgba(0,0,0,0)',
                'borderwidth': 0,
                'steps': [
                    {'range': [0, 30], 'color': 'rgba(16, 185, 129, 0.15)'},
                    {'range': [30, 70], 'color': 'rgba(245, 158, 11, 0.15)'},
                    {'range': [70, 100], 'color': 'rgba(239, 68, 68, 0.15)'},
                ]
            },
            title={'text': 'Simulated Churn Score', 'font': {'color': '#cbd5e1', 'size': 14}}
        ))
        fig_g.update_layout(paper_bgcolor='rgba(0,0,0,0)', font_color='white', height=200, margin=dict(l=10,r=10,t=20,b=0))
        st.plotly_chart(fig_g, width='stretch')
        
    with c_alert:
        st.markdown(f"""
        <div class='{alert_class}'>
            <div style='font-size:1.2rem;font-weight:800'>💻 SIMULATED {risk.upper()} RISK STATUS</div>
            <div style='font-size:2.4rem;font-weight:800'>{prob*100:.1f}% Churn Probability</div>
            <div>Adjust the sliders above to dynamically preview the impact on churn predictions.</div>
        </div>""", unsafe_allow_html=True)
        
    # Churn Reduction Action Simulator
    if risk in ["High", "Medium"]:
        st.markdown("#### 💰 Churn Mitigation Engine")
        st.write("Compare the baseline simulated probability against targeted retention credits or conversions:")
        
        # Simulating changes
        recs_list = []
        if sim_contract == "Month-to-month":
            # 1. Simulate Year contract conversion
            raw_1y = raw_sim.copy()
            raw_1y['Contract'] = "One year"
            inp_1y = pd.DataFrame([raw_1y])
            for col in inp_1y.select_dtypes(include='object').columns:
                if col in le_dict:
                    inp_1y[col] = le_dict[col].transform(inp_1y[col].astype(str)) if raw_1y[col] in le_dict[col].classes_ else le_dict[col].transform([le_dict[col].classes_[0]])
            inp_1y = inp_1y.reindex(columns=features, fill_value=0)
            prob_1y = model.predict_proba(scaler.transform(inp_1y))[0][1]
            recs_list.append((f"Convert Month-to-Month to 1-Year Contract", prob_1y))
            
        if sim_security == "No":
            # 2. Simulate Security Add-on addition
            raw_sec = raw_sim.copy()
            raw_sec['OnlineSecurity'] = "Yes"
            inp_sec = pd.DataFrame([raw_sec])
            for col in inp_sec.select_dtypes(include='object').columns:
                if col in le_dict:
                    inp_sec[col] = le_dict[col].transform(inp_sec[col].astype(str)) if raw_sec[col] in le_dict[col].classes_ else le_dict[col].transform([le_dict[col].classes_[0]])
            inp_sec = inp_sec.reindex(columns=features, fill_value=0)
            prob_sec = model.predict_proba(scaler.transform(inp_sec))[0][1]
            recs_list.append(("Activate Online Security Bundle", prob_sec))
            
        if sim_payment == "Electronic check":
            # 3. Simulate automatic payment option
            raw_pay = raw_sim.copy()
            raw_pay['PaymentMethod'] = "Credit card (automatic)"
            inp_pay = pd.DataFrame([raw_pay])
            for col in inp_pay.select_dtypes(include='object').columns:
                if col in le_dict:
                    inp_pay[col] = le_dict[col].transform(inp_pay[col].astype(str)) if raw_pay[col] in le_dict[col].classes_ else le_dict[col].transform([le_dict[col].classes_[0]])
            inp_pay = inp_pay.reindex(columns=features, fill_value=0)
            prob_pay = model.predict_proba(scaler.transform(inp_pay))[0][1]
            recs_list.append(("Switch Payment from Electronic Check to Auto-Pay Credit Card", prob_pay))

        if recs_list:
            cols = st.columns(len(recs_list))
            for col, (label, action_prob) in zip(cols, recs_list):
                with col:
                    st.markdown(f"""
                    <div style='background:rgba(99,102,241,0.06);border:1px solid rgba(99,102,241,0.25);border-radius:10px;padding:12px;text-align:center'>
                        <div style='font-size:0.78rem;font-weight:700;color:#cbd5e1;height:35px'>{label}</div>
                        <div style='font-size:1.6rem;font-weight:800;color:#34d399;margin-top:5px'>{action_prob*100:.1f}%</div>
                        <div style='font-size:0.75rem;color:#9ca3af'>Simulated Probability</div>
                        <div style='font-size:0.78rem;font-weight:600;color:#10b981;margin-top:4px'>-{(prob-action_prob)*100:.1f}% Churn Drop</div>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.info("Profile shows low churn characteristics. No save actions needed.")


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 8 – PREDICT CHURN
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📋 Predict Churn":
    st.markdown("<h1 class='glow-title'>🎯 Predict Customer Churn</h1>", unsafe_allow_html=True)
    
    if not arts['trained']:
        st.warning("⚠️ Training pipeline models not loaded.")
        st.stop()
        
    model    = arts['model']
    scaler   = arts['scaler']
    le_dict  = arts['label_encoders']
    features = arts['feature_names']

    st.markdown("""
    <div style='background:rgba(99,102,241,0.06);border-radius:12px;padding:14px;
                border:1px solid rgba(99,102,241,0.25);margin-bottom:20px;color:#cbd5e1'>
        Enter account values below to compute individual churn probabilities and download PDF cards.
    </div>
    """, unsafe_allow_html=True)

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**👤 Demographics**")
            gender          = st.selectbox("Gender", ["Male","Female"])
            senior_citizen  = st.selectbox("Senior Citizen", ["No","Yes"])
            partner         = st.selectbox("Partner", ["Yes","No"])
            dependents      = st.selectbox("Dependents", ["Yes","No"])

        with col2:
            st.markdown("**📡 Services**")
            phone_service   = st.selectbox("Phone Service", ["Yes","No"])
            multiple_lines  = st.selectbox("Multiple Lines", ["No","Yes","No phone service"])
            internet_svc    = st.selectbox("Internet Service Type", ["DSL","Fiber optic","No"])
            online_sec      = st.selectbox("Online Security Addon", ["Yes","No","No internet service"])
            online_backup   = st.selectbox("Online Backup Addon", ["Yes","No","No internet service"])
            device_prot     = st.selectbox("Device Protection Addon", ["Yes","No","No internet service"])
            tech_support    = st.selectbox("Tech Support Addon", ["Yes","No","No internet service"])
            streaming_tv    = st.selectbox("Streaming TV Service", ["Yes","No","No internet service"])
            streaming_movies= st.selectbox("Streaming Movies Service", ["Yes","No","No internet service"])

        with col3:
            st.markdown("**💳 Account & Billing**")
            tenure          = st.slider("Tenure (months)", 0, 72, 12)
            contract        = st.selectbox("Contract Type", ["Month-to-month","One year","Two year"])
            paperless       = st.selectbox("Paperless Billing", ["Yes","No"])
            payment_method  = st.selectbox("Payment Method",
                                           ["Electronic check","Mailed check",
                                            "Bank transfer (automatic)","Credit card (automatic)"])
            monthly_charges = st.number_input("Monthly Charges ($)", 18.0, 120.0, 65.0, step=0.5)
            total_charges   = st.number_input("Total Charges ($)", 0.0, 9000.0,
                                              float(monthly_charges * tenure), step=1.0)

        submitted = st.form_submit_button("🔮 Predict Churn Score", width='stretch')

    if submitted:
        validated_total_charges = total_charges
        limit_high = monthly_charges * (tenure + 2)
        limit_low = monthly_charges * max(0, tenure - 2)
        if total_charges == 0 or total_charges < limit_low or total_charges > limit_high:
            validated_total_charges = float(monthly_charges * tenure)
            st.warning(f"⚠️ **Form Auto-Correction:** Total charges input (${total_charges}) was corrected to **${validated_total_charges:.2f}** to match Monthly Charges.")
            
        raw = {
            'gender': gender,
            'SeniorCitizen': 1 if senior_citizen == "Yes" else 0,
            'Partner': partner,
            'Dependents': dependents,
            'tenure': tenure,
            'PhoneService': phone_service,
            'MultipleLines': multiple_lines,
            'InternetService': internet_svc,
            'OnlineSecurity': online_sec,
            'OnlineBackup': online_backup,
            'DeviceProtection': device_prot,
            'TechSupport': tech_support,
            'StreamingTV': streaming_tv,
            'StreamingMovies': streaming_movies,
            'Contract': contract,
            'PaperlessBilling': paperless,
            'PaymentMethod': payment_method,
            'MonthlyCharges': monthly_charges,
            'TotalCharges': validated_total_charges,
            'Charges_to_Tenure_Ratio': monthly_charges / (tenure + 1),
            'Tenure_Cohort': pd.cut([tenure], bins=[-1, 12, 24, 48, 72], labels=['0-12mo', '13-24mo', '25-48mo', '49-72mo']).astype(str)[0]
        }

        inp = pd.DataFrame([raw])

        for col in inp.select_dtypes(include='object').columns:
            if col in le_dict:
                try:
                    inp[col] = le_dict[col].transform(inp[col].astype(str))
                except ValueError:
                    inp[col] = le_dict[col].transform([le_dict[col].classes_[0]])

        inp = inp.reindex(columns=features, fill_value=0)
        inp_scaled = pd.DataFrame(scaler.transform(inp), columns=features)

        prob = model.predict_proba(inp_scaled)[0][1]
        
        if prob >= 0.70:
            risk_level = "High"
        elif prob >= 0.30:
            risk_level = "Medium"
        else:
            risk_level = "Low"
            
        confidence = prob if prob >= 0.5 else (1.0 - prob)

        logger.info(f"Churn Prediction Request: Probability={prob:.4f} | Risk={risk_level} | Input={raw}")

        st.markdown("<hr>", unsafe_allow_html=True)
        res_col, gauge_col = st.columns([2, 1])
        
        with gauge_col:
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                number={'suffix':'%','font':{'size':32,'color':'white'}},
                gauge={
                    'axis': {'range':[0,100], 'tickcolor':'#9ca3af'},
                    'bar': {'color': '#ef4444' if risk_level == "High" else ('#f59e0b' if risk_level == "Medium" else '#10b981')},
                    'bgcolor': 'rgba(0,0,0,0)',
                    'borderwidth': 0,
                    'steps': [
                        {'range':[0,30], 'color':'rgba(16,185,129,0.15)'},
                        {'range':[30,70],'color':'rgba(245,158,11,0.15)'},
                        {'range':[70,100],'color':'rgba(239,68,68,0.15)'},
                    ],
                },
                title={'text':'Churn Score','font':{'color':'#9ca3af','size':14}}
            ))
            fig_gauge.update_layout(paper_bgcolor='rgba(0,0,0,0)', font_color='white', height=230, margin=dict(l=15,r=15,t=30,b=0))
            st.plotly_chart(fig_gauge, width='stretch')

        with res_col:
            if risk_level == "High":
                st.markdown(f"""
                <div class='alert-high'>
                    <div style='font-size:1.2rem;font-weight:800'>⚠️ HIGH CHURN RISK</div>
                    <div style='font-size:2.4rem;font-weight:800;color:#f87171'>{prob*100:.1f}% Churn Probability</div>
                    <div>Confidence score: <b>{confidence*100:.1f}%</b>. High likelihood of cancellation. Proactive support outreach required.</div>
                </div>""", unsafe_allow_html=True)
            elif risk_level == "Medium":
                st.markdown(f"""
                <div class='alert-medium'>
                    <div style='font-size:1.2rem;font-weight:800'>⚖️ MODERATE CHURN RISK</div>
                    <div style='font-size:2.4rem;font-weight:800;color:#fbbf24'>{prob*100:.1f}% Churn Probability</div>
                    <div>Confidence score: <b>{confidence*100:.1f}%</b>. Moderate risk markers. Continuous tracking recommended.</div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class='alert-low'>
                    <div style='font-size:1.2rem;font-weight:800'>✅ LOW CHURN RISK</div>
                    <div style='font-size:2.4rem;font-weight:800;color:#34d399'>{prob*100:.1f}% Churn Probability</div>
                    <div>Confidence score: <b>{confidence*100:.1f}%</b>. Account shows low churn risk. Maintain engagement.</div>
                </div>""", unsafe_allow_html=True)

            st.markdown("<br>**🔍 Recommendations & Primary Risk Factors:**", unsafe_allow_html=True)
            risk_factors = []
            if contract == "Month-to-month":
                risk_factors.append("Propose contract conversion: month-to-month contract type adds +32% churn probability. Propose converting to annual contract with a 15% discount credit.")
            if monthly_charges > 70:
                risk_factors.append("Address price sensitivity: Billing charges are over $70 threshold. Bundle premium support free for 6 months to raise value perception.")
            if tenure < 12:
                risk_factors.append("Onboarding care: short tenure (first year active). Assign onboarding specialist support.")
            if tech_support == "No":
                risk_factors.append("Cross-sell Tech Support: Support addon is missing. Offer a free 3-month trial bundle.")
            if online_sec == "No":
                risk_factors.append("Cross-sell Online Security: Offer security bundle trial.")
            if payment_method == "Electronic check":
                risk_factors.append("Promote auto-pay automatic invoicing: Electronic check payments show elevated attrition. Propose a small statement credit to switch to automatic payments.")
            if internet_svc == "Fiber optic":
                risk_factors.append("Network review check: Inspect line stability for fiber optic subscribers.")
            if not risk_factors:
                risk_factors.append("Account metrics are stable. Invite user to join brand loyalty rewards program.")

            for rf in risk_factors:
                st.markdown(f"<div class='insight-box'>{rf}</div>", unsafe_allow_html=True)

        st.session_state['last_input_scaled'] = inp_scaled
        st.session_state['last_prob'] = prob
        st.session_state['last_raw'] = raw
        st.session_state['last_risk_level'] = risk_level
        st.session_state['last_recommendations'] = risk_factors
        
        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown("### 📥 Export Client Report Summary")
        
        c_csv, c_pdf = st.columns(2)
        with c_csv:
            csv_df = pd.DataFrame([raw])
            csv_df['Churn_Probability'] = prob
            csv_df['Risk_Level'] = risk_level
            csv_data = csv_df.to_csv(index=False).encode('utf-8')
            st.download_button("📥 Download CSV Summary", data=csv_data, file_name="churn_prediction_summary.csv", mime="text/csv", key="down_csv")
            
        with c_pdf:
            try:
                pdf_bytes = generate_pdf_report(raw, prob, risk_level, risk_factors)
                st.download_button("📥 Download PDF Report", data=pdf_bytes, file_name="customer_churn_report.pdf", mime="application/pdf", key="down_pdf")
            except Exception as pdf_ex:
                st.error(f"Failed to generate PDF download: {pdf_ex}")
                logger.error("PDF generation failed", exc_info=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 9 – EXPLAINABLE AI
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🧠 Explainable AI":
    st.markdown("<h1 class='glow-title'>🧠 Explainable AI (SHAP)</h1>", unsafe_allow_html=True)

    if not arts['trained']:
        st.warning("⚠️ Training pipeline models not loaded.")
        st.stop()

    model    = arts['model']
    xgb_model = arts.get('xgb_model', model)
    features = arts['feature_names']

    @st.cache_data
    def get_X_sample():
        df_raw = pd.read_csv(DATA_PATH)
        df_raw['TotalCharges'] = pd.to_numeric(df_raw['TotalCharges'], errors='coerce')
        df_raw['TotalCharges'] = df_raw['TotalCharges'].fillna(df_raw['TotalCharges'].median())
        df_raw.drop(columns=['customerID','Churn'], inplace=True, errors='ignore')
        
        df_raw['Charges_to_Tenure_Ratio'] = df_raw['MonthlyCharges'] / (df_raw['tenure'] + 1)
        df_raw['Tenure_Cohort'] = pd.cut(df_raw['tenure'], bins=[-1, 12, 24, 48, 72], 
                                         labels=['0-12mo', '13-24mo', '25-48mo', '49-72mo']).astype(str)
        
        le_dict = arts['label_encoders']
        scaler  = arts['scaler']
        
        for col in df_raw.select_dtypes(include='object').columns:
            if col in le_dict:
                try:
                    df_raw[col] = le_dict[col].transform(df_raw[col].astype(str))
                except Exception:
                    df_raw[col] = 0
                    
        df_raw = df_raw.reindex(columns=features, fill_value=0)
        X_scaled = pd.DataFrame(scaler.transform(df_raw), columns=features)
        return X_scaled.sample(min(500, len(X_scaled)), random_state=42)

    tab1, tab2, tab3 = st.tabs(["📊 Global Feature Impact", "💧 Local Waterfall Explainer", "📝 Feature Contribution Table"])

    with tab1:
        st.markdown("""
        <div class='insight-box'>
            The global SHAP plots represent key variables driving cancellations across the population sample.
        </div>
        """, unsafe_allow_html=True)

        summary_bar_path = os.path.join(REPORT_DIR, "10_shap_summary_bar.png")
        summary_bee_path = os.path.join(REPORT_DIR, "11_shap_summary_beeswarm.png")

        if os.path.exists(summary_bar_path) and os.path.exists(summary_bee_path):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("<div class='section-header'>SHAP Mean Feature Importance</div>", unsafe_allow_html=True)
                st.image(summary_bar_path, width='stretch')
            with c2:
                st.markdown("<div class='section-header'>SHAP Beeswarm Summary Plot</div>", unsafe_allow_html=True)
                st.image(summary_bee_path, width='stretch')
        else:
            with st.spinner("Calculating SHAP summary plots..."):
                try:
                    X_sample = get_X_sample()
                    explainer = shap.TreeExplainer(xgb_model)
                    shap_vals = explainer.shap_values(X_sample)
                    shap.summary_plot(shap_vals, X_sample, plot_type="bar", show=False, max_display=12)
                    fig1 = plt.gcf()
                    st.pyplot(fig1, width='stretch')
                    plt.close('all')
                except Exception as ex:
                    st.error(f"SHAP calculations failed: {ex}")

    with tab2:
        st.markdown("""
        <div class='insight-box'>
            Waterfall charts visualize feature contributions pushing this individual's prediction score away from the dataset average baseline.
        </div>
        """, unsafe_allow_html=True)

        if 'last_input_scaled' not in st.session_state:
            st.info("👈 Please make a prediction first on the **📋 Predict Churn** page.")
        else:
            inp_scaled = st.session_state['last_input_scaled']
            prob       = st.session_state['last_prob']

            st.markdown(f"""
            <div style='background:rgba(99,102,241,0.08);border-radius:12px;
                        padding:12px;margin-bottom:12px;
                        border:1px solid rgba(99,102,241,0.25);color:#cbd5e1'>
                🔮 Calculated Churn Score: <b style='color:#ef4444;font-size:1.15rem'>{prob*100:.1f}%</b>
            </div>
            """, unsafe_allow_html=True)

            with st.spinner("Calculating SHAP waterfall details..."):
                try:
                    explainer = shap.TreeExplainer(xgb_model)
                    shap_vals = explainer.shap_values(inp_scaled)

                    if isinstance(shap_vals, list):
                        shap_array = shap_vals[1] if len(shap_vals) > 1 else shap_vals[0]
                        base_val = explainer.expected_value[1] if len(explainer.expected_value) > 1 else explainer.expected_value[0]
                    else:
                        shap_array = shap_vals
                        base_val = explainer.expected_value

                    fig_wf, ax_wf = plt.subplots(figsize=(10, 6.5))
                    explanation = shap.Explanation(
                        values=shap_array[0],
                        base_values=base_val,
                        data=inp_scaled.iloc[0].values,
                        feature_names=features
                    )
                    try:
                        shap.plots.waterfall(explanation, show=False, max_display=12)
                    except Exception:
                        shap.waterfall_plot(explanation, show=False, max_display=12)
                    plt.title("SHAP Waterfall - Individual Score Drivers", fontsize=12, fontweight='bold')
                    st.pyplot(fig_wf, width='stretch')
                    plt.close()
                except Exception as shap_wf_ex:
                    st.error(f"SHAP waterfall plotting failed: {shap_wf_ex}")
                    logger.error("SHAP waterfall plotting failed", exc_info=True)

    with tab3:
        st.markdown("""
        <div class='insight-box'>
            Interpreted contribution table showing specific direction and details for every factor.
        </div>
        """, unsafe_allow_html=True)

        if 'last_input_scaled' not in st.session_state:
            st.info("👈 Please make a prediction first on the **📋 Predict Churn** page.")
        else:
            inp_scaled = st.session_state['last_input_scaled']
            last_raw = st.session_state.get('last_raw', {})

            with st.spinner("Tabulating contributions..."):
                try:
                    explainer = shap.TreeExplainer(xgb_model)
                    shap_vals = explainer.shap_values(inp_scaled)

                    if isinstance(shap_vals, list):
                        sv = shap_vals[1][0] if len(shap_vals) > 1 else shap_vals[0][0]
                    else:
                        sv = shap_vals[0]

                    if hasattr(sv, 'values'):
                        sv = sv.values
                    sv = np.asarray(sv, dtype=float)

                    contrib_df = pd.DataFrame({
                        'Feature': features,
                        'SHAP Value (Contribution)': sv,
                    })

                    def interpret_row(row):
                        feat = row['Feature']
                        val = row['SHAP Value (Contribution)']
                        orig_val = last_raw.get(feat, "N/A")
                        direction = "increases Churn probability" if val > 0 else "reduces Churn probability"
                        desc = f"{feat} (value: {orig_val}) {direction}."
                        if feat == 'Contract' and orig_val == 'Month-to-month':
                            desc += " month-to-month contract types have zero cancellation friction."
                        elif feat == 'tenure' and isinstance(orig_val, (int, float)) and orig_val < 12:
                            desc += " Early customer tenure is highly unstable."
                        elif feat == 'PaymentMethod' and orig_val == 'Electronic check':
                            desc += " Manual electronic check payments have high transaction churn."
                        elif feat == 'MonthlyCharges' and isinstance(orig_val, (int, float)) and orig_val > 70:
                            desc += " Elevated monthly pricing friction."
                        return desc

                    contrib_df['Business Interpretation'] = contrib_df.apply(interpret_row, axis=1)
                    contrib_df = contrib_df.sort_values('SHAP Value (Contribution)', ascending=False)
                    st.markdown("<div class='section-header'>Features Sorted by Impact</div>", unsafe_allow_html=True)
                    st.dataframe(contrib_df.style.format({'SHAP Value (Contribution)': '{:,.5f}'}), width='stretch', height=400)
                except Exception as shap_tab_ex:
                    st.error(f"Tabular contribution calculation failed: {shap_tab_ex}")


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 10 – MODEL PERFORMANCE
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📉 Model Performance":
    st.markdown("<h1 class='glow-title'>Model Performance & Benchmarks</h1>", unsafe_allow_html=True)

    if results_json is None:
        st.warning("⚠️ Model training results file `model_results.json` is missing. Run `python train.py` to create it.")
    else:
        results  = results_json['results']
        best     = results_json['best']

        st.markdown(f"""
        <div style='background:linear-gradient(135deg,rgba(99,102,241,0.15),rgba(167,139,250,0.08));
                    border:1px solid rgba(99,102,241,0.35);
                    border-radius:12px;padding:14px 18px;margin-bottom:20px'>
            🏆 <b>Champion Model:</b> <span style='color:#a78bfa;font-weight:700'>{best}</span> &nbsp;|&nbsp;
            ROC-AUC Score: <span style='color:#34d399;font-weight:700'>{results[best]['ROC-AUC']*100:.2f}%</span>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<div class='section-header'>Classifier Performance Benchmarks</div>", unsafe_allow_html=True)
        rows = []
        for m, r in results.items():
            rows.append({
                'Model': '🏆 ' + m if m == best else m,
                'Accuracy': f"{r['Accuracy']*100:.2f}%",
                'Precision': f"{r['Precision']*100:.2f}%",
                'Recall': f"{r['Recall']*100:.2f}%",
                'F1 Score': f"{r['F1 Score']*100:.2f}%",
                'ROC-AUC': f"{r['ROC-AUC']*100:.2f}%",
            })
        st.dataframe(pd.DataFrame(rows).set_index('Model'), width='stretch')

        col_roc, col_pr = st.columns(2)
        
        with col_roc:
            st.markdown("<div class='section-header'>ROC Curves (All Models)</div>", unsafe_allow_html=True)
            fig_roc = go.Figure()
            colors = ['#818cf8','#34d399','#fbbf24','#f87171']
            for (m, r), col in zip(results.items(), colors):
                if 'ROC Curve' in r:
                    fpr = r['ROC Curve']['fpr']
                    tpr = r['ROC Curve']['tpr']
                    fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines',
                                                 name=f"{m} (AUC={r['ROC-AUC']:.3f})",
                                                 line=dict(color=col, width=2)))
            fig_roc.add_trace(go.Scatter(x=[0,1], y=[0,1], mode='lines', name='Random (AUC=0.5)', line=dict(color='gray', dash='dash')))
            fig_roc.update_layout(_plotly_dark(height=380, xaxis_title='False Positive Rate', yaxis_title='True Positive Rate',
                                  legend=dict(x=0.5, y=0.05, bgcolor='rgba(0,0,0,0.3)'), margin=dict(l=10,r=10,t=10,b=10)))
            st.plotly_chart(fig_roc, width='stretch')
            
        with col_pr:
            st.markdown("<div class='section-header'>Precision-Recall Curves (All Models)</div>", unsafe_allow_html=True)
            fig_pr = go.Figure()
            for (m, r), col in zip(results.items(), colors):
                if 'PR Curve' in r:
                    precision = r['PR Curve']['precision']
                    recall = r['PR Curve']['recall']
                    fig_pr.add_trace(go.Scatter(x=recall, y=precision, mode='lines', name=m, line=dict(color=col, width=2)))
            fig_pr.update_layout(_plotly_dark(height=380, xaxis_title='Recall', yaxis_title='Precision',
                                  legend=dict(x=0.05, y=0.05, bgcolor='rgba(0,0,0,0.3)'), margin=dict(l=10,r=10,t=10,b=10)))
            st.plotly_chart(fig_pr, width='stretch')

        st.markdown("<div class='section-header'>Confusion Matrix & Classification Report</div>", unsafe_allow_html=True)
        col_cm, col_rep = st.columns([2, 3])
        
        with col_cm:
            cm = np.array(results[best]['Confusion Matrix'])
            fig_cm = px.imshow(cm, text_auto=True, aspect='equal', color_continuous_scale='Blues',
                               labels=dict(x='Predicted', y='Actual'), x=['No Churn','Churn'], y=['No Churn','Churn'], template='plotly_dark')
            fig_cm.update_layout(_plotly_dark(height=320, width=320, coloraxis_showscale=False, margin=dict(l=10,r=10,t=10,b=10)))
            st.plotly_chart(fig_cm, width='stretch')
            
        with col_rep:
            if 'Classification Report' in results[best]:
                rep = results[best]['Classification Report']
                rep_df = pd.DataFrame(rep).transpose()
                st.dataframe(rep_df.style.format("{:.4f}"), width='stretch')


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 11 – BUSINESS INSIGHTS
# ─────────────────────────────────────────────────────────────────────────────
elif page == "💡 Business Insights":
    st.markdown("<h1 class='glow-title'>💡 Strategic Business Insights</h1>", unsafe_allow_html=True)
    st.write("Summary analysis and targeted retention frameworks based on model insights.")

    st.markdown("""
    <div style='background:rgba(99,102,241,0.08);border-left:4px solid #6366f1;padding:16px;border-radius:0 8px 8px 0;margin-bottom:20px'>
        <h3>Executive Summary</h3>
        Our analytical platform shows that <b>Contract Type (Month-to-month)</b>, <b>Tenure</b>, and <b>Monthly Charges</b> are the primary drivers of customer attrition. 
        Targeting month-to-month contracts and high billing cohorts for contract migration could recover substantial revenue.
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("<div class='section-header'>Primary Churn Drivers Analysis</div>", unsafe_allow_html=True)
        st.markdown("""
        - **Month-to-month Contracts:** Customers on month-to-month contracts churn at **~42%**, compared to only **~11%** for annual contract types. These represent high transactional risk.
        - **Tenure Friction:** Accounts in their first 12 months show the highest cancel rate, demonstrating a major onboarding gap.
        - **Monthly Billing Premium:** Accounts paying monthly charges **over $70** are highly sensitive to fee changes and prone to competitor poaching.
        """)
        
    with col2:
        st.markdown("<div class='section-header'>Recommended Retention Actions</div>", unsafe_allow_html=True)
        st.markdown("""
        - **🎯 Contract Migration Campaign:** Offer a one-off billing credit (e.g., $15 or a free month) to Month-to-Month customers who convert to a 1-year annual agreement.
        - **🛡️ New Member Welcome Outreach:** Deploy proactive customer support calls during months 1, 3, and 6 to resolve operational issues early.
        - **💳 Auto-Pay Billing Conversion:** Promote automated billing (credit card or bank transfer) by offering a $2 monthly discount.
        - **📡 Fiber Optic Service Audit:** Investigate why fiber optic customers have high churn. Ensure support teams are trained on resolving technical fiber queries.
        """)

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("### Projected Retention Value Model")
    st.write("Assessing potential MRR savings if targeted retention campaigns successfully convert risk cohorts:")
    
    # Simple projection slider
    target_reduction = st.slider("Target Churn Reduction (%)", 5, 50, 15, step=5)
    
    # Calculate MRR savings based on globally filtered risk set
    predicted_ch = df_scored_filtered[df_scored_filtered['Predicted_Churn'] == 1]
    mrr_risk = predicted_ch['MonthlyCharges'].sum()
    monthly_savings = mrr_risk * (target_reduction / 100)
    annual_savings = monthly_savings * 12
    
    col_v1, col_v2 = st.columns(2)
    with col_v1:
        st.metric("Projected Monthly Revenue Restored", f"${monthly_savings:,.2f}")
    with col_v2:
        st.metric("Projected Annualized Revenue Restored", f"${annual_savings:,.2f}")

# Footer
st.markdown("""
<div style='text-align:center;color:#4b5563;font-size:0.75rem;padding:35px 0 15px'>
    Customer Churn Prediction & Explainable AI Dashboard · Built with Streamlit, Scikit-learn, XGBoost & SHAP
</div>
""", unsafe_allow_html=True)
