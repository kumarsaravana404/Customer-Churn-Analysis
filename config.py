"""
config.py — Central configuration for the AI Customer Analytics Platform.
All constants, paths, thresholds, and keyword lists are defined here.
"""

import os
from pathlib import Path

# ─── Base Directories ──────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent
MODEL_DIR   = BASE_DIR / "models"
UPLOADS_DIR = BASE_DIR / "uploads"
REPORTS_DIR = BASE_DIR / "reports"
LEGACY_MODEL_DIR = BASE_DIR / "models"          # Original models/ folder

# Company / session-scoped model storage
COMPANY_MODELS_DIR = MODEL_DIR / "company_models"
TELCO_MODEL_DIR    = MODEL_DIR / "telco"

# Auto-create all required directories
for _dir in [MODEL_DIR, UPLOADS_DIR, REPORTS_DIR, COMPANY_MODELS_DIR, TELCO_MODEL_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)

# ─── Wizard Step Definitions ────────────────────────────────────────────────────
WIZARD_STEPS = [
    {"id": "upload",          "label": "Upload Dataset",        "icon": "📂", "step": 1},
    {"id": "analysis",        "label": "AI Dataset Analysis",   "icon": "🤖", "step": 2},
    {"id": "model_studio",    "label": "Model Studio",          "icon": "🧪", "step": 3},
    {"id": "prediction",      "label": "Prediction",            "icon": "🔮", "step": 4},
    {"id": "explainability",  "label": "Explainable AI",        "icon": "🧠", "step": 5},
    {"id": "insights",        "label": "Business Insights",     "icon": "💡", "step": 6},
    {"id": "history",         "label": "Training History",      "icon": "📊", "step": 7},
    {"id": "reports",         "label": "Reports",               "icon": "📄", "step": 8},
]

# ─── Target Column Detection ────────────────────────────────────────────────────
TARGET_KEYWORDS = [
    'churn', 'churned', 'exited', 'cancelled', 'cancel',
    'left', 'renewed', 'status', 'retention', 'attrition',
    'subscription_status', 'active', 'inactive', 'lapsed',
    'converted', 'dropout'
]

# ─── ID / PII Column Auto-Exclusion ─────────────────────────────────────────────
ID_PATTERNS = [
    'id', 'customerid', 'customer_id', 'email', 'e_mail',
    'phone', 'phonenumber', 'phone_number', 'mobile',
    'name', 'fullname', 'first_name', 'last_name', 'surname',
    'address', 'street', 'zipcode', 'zip_code', 'postcode',
    'uid', 'uuid', 'userid', 'user_id', 'account_id',
    'accountid', 'contact', 'ssn', 'passport', 'national_id',
    'ip', 'ip_address', 'device_id', 'session_id'
]

# ─── Risk Thresholds ─────────────────────────────────────────────────────────────
RISK_HIGH   = 0.70
RISK_MEDIUM = 0.30

RISK_COLORS = {
    "High":   "#ef4444",
    "Medium": "#f59e0b",
    "Low":    "#10b981",
}

# ─── Dataset Type Detection ─────────────────────────────────────────────────────
# Maps dataset type name → list of indicator column keywords (lowercase)
DATASET_TYPE_INDICATORS = {
    "Telecom Customer Dataset": [
        'tenure', 'contract', 'monthlycharges', 'totalcharges',
        'internetservice', 'phoneservice', 'streamingmovies',
        'streamingtv', 'techsupport', 'multiplelines'
    ],
    "Banking / Financial Dataset": [
        'balance', 'creditscore', 'credit_score', 'geography',
        'hascrcard', 'numofproducts', 'isactivemember', 'exited',
        'estimatedsalary', 'salary'
    ],
    "SaaS / Subscription Dataset": [
        'mrr', 'arr', 'subscription', 'plan', 'license', 'seats',
        'usage', 'logins', 'features_used', 'trial', 'upgrade',
        'downgrade', 'billing_cycle'
    ],
    "Retail Customer Dataset": [
        'purchase_frequency', 'last_purchase', 'clv', 'rfm',
        'loyalty_score', 'coupon_used', 'cart_abandonment',
        'returns', 'store_visits'
    ],
    "Membership Dataset": [
        'member_since', 'membership_type', 'points', 'tier',
        'membership_status', 'renewal_date', 'expiry_date'
    ],
    "HR / Employee Dataset": [
        'department', 'jobrole', 'job_role', 'attrition',
        'overtime', 'years_at_company', 'years_in_role',
        'job_satisfaction', 'work_life_balance'
    ],
}

# ─── Business Problem Types ──────────────────────────────────────────────────────
BUSINESS_PROBLEMS = [
    "Customer Churn",
    "Subscription Cancellation",
    "Customer Retention",
    "Employee Attrition",
    "Loan Default",
    "Custom",
]

# ─── AutoML Model Configurations ────────────────────────────────────────────────
AUTOML_MODELS_CONFIG = {
    "Logistic Regression": {
        "class": "sklearn.linear_model.LogisticRegression",
        "params": {"max_iter": 1000, "random_state": 42},
    },
    "Decision Tree": {
        "class": "sklearn.tree.DecisionTreeClassifier",
        "params": {"max_depth": 6, "random_state": 42},
    },
    "Random Forest": {
        "class": "sklearn.ensemble.RandomForestClassifier",
        "params": {"n_estimators": 150, "random_state": 42, "n_jobs": -1},
    },
    "Gradient Boosting": {
        "class": "sklearn.ensemble.GradientBoostingClassifier",
        "params": {"n_estimators": 100, "random_state": 42, "learning_rate": 0.1},
    },
    "XGBoost": {
        "class": "xgboost.XGBClassifier",
        "params": {
            "n_estimators": 100, "random_state": 42,
            "eval_metric": "logloss", "verbosity": 0,
            "use_label_encoder": False,
        },
    },
}

# ─── Legacy Model Metadata ────────────────────────────────────────────────────────
LEGACY_MODEL_META = {
    "id": "telco-v1",
    "name": "Telco Customer Churn Model",
    "version": "v1.0",
    "algorithm": "Logistic Regression",
    "dataset": "IBM Telco (7,043 rows)",
    "status": "Production",
    "training_date": "2026-07-15",
    "accuracy": "80.6%",
    "roc_auc": "84.3%",
    "description": (
        "Pre-trained on the IBM Telco Customer Churn dataset. "
        "Best suited for telecom industry datasets with contract, "
        "tenure, and billing features."
    ),
    "files": {
        "model":          "models/best_model.pkl",
        "xgb_model":      "models/xgb_model.pkl",
        "scaler":         "models/scaler.pkl",
        "label_encoders": "models/label_encoders.pkl",
        "feature_names":  "models/feature_names.pkl",
        "shap_explainer": "models/shap_explainer.pkl",
    },
}

# ─── Correlation Threshold ────────────────────────────────────────────────────────
HIGH_CORR_THRESHOLD = 0.92

# ─── Data Quality Scoring Weights ────────────────────────────────────────────────
DQ_WEIGHTS = {
    "completeness":  0.35,   # % non-missing values
    "uniqueness":    0.20,   # % non-duplicate rows
    "consistency":   0.20,   # % columns with valid dtypes
    "cardinality":   0.15,   # categorical cardinality reasonableness
    "balance":       0.10,   # target class balance (0=imbalanced, 1=balanced)
}

# ─── Platform Metadata ────────────────────────────────────────────────────────────
PLATFORM_NAME    = "ChurnIQ"
PLATFORM_TAGLINE = "AI-Powered Customer Analytics Platform"
PLATFORM_VERSION = "2.0.0"
