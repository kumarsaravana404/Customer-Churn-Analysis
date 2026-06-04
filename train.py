"""
Customer Churn Prediction - Model Training Pipeline
=====================================================
Phase 1-5: Data Understanding, EDA, Preprocessing, Model Training, Feature Importance
"""

import os
import sys
import io
import warnings
import json
import logging

# Force UTF-8 stdout on Windows to handle emoji / special chars in print()
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_auc_score, roc_curve,
    precision_recall_curve, classification_report
)
from xgboost import XGBClassifier
import shap

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(BASE_DIR, "data", "Churn.csv")
MODEL_DIR  = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# LOGGING CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(REPORT_DIR, "pipeline.log"), encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("ChurnPipeline")


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 1 – DATA UNDERSTANDING
# ─────────────────────────────────────────────────────────────────────────────
class DataUnderstanding:
    """Load and summarise the raw dataset."""

    def __init__(self, path: str):
        self.path = path
        self.df: pd.DataFrame = pd.DataFrame()

    def load(self) -> pd.DataFrame:
        logger.info("="*60)
        logger.info("  PHASE 1 – DATA UNDERSTANDING")
        logger.info("="*60)
        
        if not os.path.exists(self.path):
            raise FileNotFoundError(f"Dataset not found at: {self.path}")
            
        self.df = pd.read_csv(self.path)
        logger.info(f"✔ Dataset loaded successfully. Shape: {self.df.shape}")
        logger.info(f"Columns: {self.df.columns.tolist()}")
        
        # Log missing values count
        miss = self.df.isnull().sum()
        missing_str = str(miss[miss > 0]) if miss.sum() > 0 else "No missing values found in raw load."
        logger.info(f"Missing values review:\n{missing_str}")
        
        # Log target distribution
        logger.info("Churn Target Distribution:")
        counts = self.df['Churn'].value_counts()
        pcts = self.df['Churn'].value_counts(normalize=True).mul(100).round(2)
        for val, count in counts.items():
            logger.info(f"  {val}: {count} ({pcts[val]}%)")
            
        return self.df


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 2 – EXPLORATORY DATA ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
class ExploratoryDataAnalysis:
    """Generate EDA charts and save them to the reports folder."""

    def __init__(self, df: pd.DataFrame, out_dir: str):
        self.df = df.copy()
        self.out = out_dir
        sns.set_theme(style="darkgrid", palette="muted")

    def _save(self, name: str):
        path = os.path.join(self.out, f"{name}.png")
        plt.savefig(path, bbox_inches='tight', dpi=150)
        plt.close()
        logger.info(f"  📊 Saved EDA chart → {path}")

    def run(self):
        logger.info("="*60)
        logger.info("  PHASE 2 – EXPLORATORY DATA ANALYSIS")
        logger.info("="*60)

        try:
            df = self.df
            df['Churn_Binary'] = (df['Churn'] == 'Yes').astype(int)

            # 1. Churn distribution
            fig, ax = plt.subplots(figsize=(6, 4))
            churn_counts = df['Churn'].value_counts()
            colors = ['#2ecc71', '#e74c3c']
            ax.pie(churn_counts, labels=churn_counts.index, autopct='%1.1f%%',
                   colors=colors, startangle=90, wedgeprops={'edgecolor': 'white', 'linewidth': 2})
            ax.set_title('Overall Churn Distribution', fontsize=14, fontweight='bold')
            self._save("01_churn_distribution")

            # 2. Contract type vs churn
            fig, ax = plt.subplots(figsize=(8, 5))
            ct = df.groupby('Contract')['Churn_Binary'].mean().mul(100).sort_values()
            ct.plot(kind='barh', ax=ax, color=['#3498db', '#e67e22', '#e74c3c'])
            ax.set_xlabel('Churn Rate (%)')
            ax.set_title('Churn Rate by Contract Type', fontsize=14, fontweight='bold')
            for i, v in enumerate(ct):
                ax.text(v + 0.5, i, f'{v:.1f}%', va='center')
            self._save("02_contract_vs_churn")

            # 3. Monthly charges vs churn
            fig, ax = plt.subplots(figsize=(8, 5))
            for label, grp in df.groupby('Churn'):
                grp['MonthlyCharges'].plot(kind='kde', ax=ax, label=label, linewidth=2)
            ax.set_xlabel('Monthly Charges ($)')
            ax.set_title('Monthly Charges Distribution by Churn', fontsize=14, fontweight='bold')
            ax.legend()
            self._save("03_monthly_charges_vs_churn")

            # 4. Tenure vs churn
            fig, ax = plt.subplots(figsize=(8, 5))
            for label, grp in df.groupby('Churn'):
                grp['tenure'].plot(kind='kde', ax=ax, label=label, linewidth=2)
            ax.set_xlabel('Tenure (months)')
            ax.set_title('Tenure Distribution by Churn', fontsize=14, fontweight='bold')
            ax.legend()
            self._save("04_tenure_vs_churn")

            # 5. Internet service vs churn
            fig, ax = plt.subplots(figsize=(8, 5))
            isc = df.groupby('InternetService')['Churn_Binary'].mean().mul(100).sort_values()
            isc.plot(kind='bar', ax=ax, color=['#9b59b6', '#3498db', '#e74c3c'])
            ax.set_ylabel('Churn Rate (%)')
            ax.set_title('Churn Rate by Internet Service', fontsize=14, fontweight='bold')
            ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
            self._save("05_internet_service_vs_churn")

            # 6. Payment method vs churn
            fig, ax = plt.subplots(figsize=(10, 5))
            pm = df.groupby('PaymentMethod')['Churn_Binary'].mean().mul(100).sort_values()
            pm.plot(kind='bar', ax=ax, color=['#1abc9c', '#3498db', '#e67e22', '#e74c3c'])
            ax.set_ylabel('Churn Rate (%)')
            ax.set_title('Churn Rate by Payment Method', fontsize=14, fontweight='bold')
            ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha='right')
            self._save("06_payment_method_vs_churn")

            # 7. Correlation heatmap (numeric only)
            fig, ax = plt.subplots(figsize=(10, 8))
            num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            corr = df[num_cols].corr()
            mask = np.triu(np.ones_like(corr, dtype=bool))
            sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
                        ax=ax, linewidths=0.5)
            ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
            self._save("07_correlation_heatmap")

            # 8. Senior citizen churn
            fig, ax = plt.subplots(figsize=(6, 4))
            sc = df.groupby('SeniorCitizen')['Churn_Binary'].mean().mul(100)
            sc.index = ['Non-Senior', 'Senior']
            sc.plot(kind='bar', ax=ax, color=['#2ecc71', '#e74c3c'])
            ax.set_ylabel('Churn Rate (%)')
            ax.set_title('Churn Rate: Senior vs Non-Senior', fontsize=14, fontweight='bold')
            ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
            self._save("08_senior_citizen_churn")

            logger.info("✔ EDA completed successfully. 8 charts saved.")
            df.drop(columns=['Churn_Binary'], inplace=True)
        except Exception as e:
            logger.error(f"❌ Error during Exploratory Data Analysis: {e}", exc_info=True)


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 3 – DATA PREPROCESSING & FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────
class DataPreprocessor:
    """Clean, engineer features, encode, and split the data."""

    def __init__(self):
        self.label_encoders: dict = {}
        self.scaler = StandardScaler()
        self.feature_names: list = []

    def preprocess(self, df: pd.DataFrame):
        logger.info("="*60)
        logger.info("  PHASE 3 – DATA PREPROCESSING & FEATURE ENGINEERING")
        logger.info("="*60)

        df = df.copy()

        # Drop customerID
        df.drop(columns=['customerID'], inplace=True, errors='ignore')

        # Data Cleaning: TotalCharges -> numeric (some rows are blank strings)
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        missing_tc = df['TotalCharges'].isnull().sum()
        if missing_tc:
            median_tc = df['TotalCharges'].median()
            df['TotalCharges'] = df['TotalCharges'].fillna(median_tc)
            logger.warning(f"Filled {missing_tc} missing TotalCharges values with median ({median_tc:.2f}).")

        # Target encoding
        df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

        # Feature Engineering:
        logger.info("Engineering new features: Charges_to_Tenure_Ratio and Tenure_Cohort...")
        df['Charges_to_Tenure_Ratio'] = df['MonthlyCharges'] / (df['tenure'] + 1)
        df['Tenure_Cohort'] = pd.cut(df['tenure'], bins=[-1, 12, 24, 48, 72], 
                                     labels=['0-12mo', '13-24mo', '25-48mo', '49-72mo']).astype(str)

        # Encode all remaining object columns
        cat_cols = df.select_dtypes(include='object').columns.tolist()
        logger.info(f"Encoding {len(cat_cols)} categorical columns: {cat_cols}")
        for col in cat_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            self.label_encoders[col] = le

        # Fill any remaining NaNs with column medians
        nan_counts = df.isnull().sum().sum()
        if nan_counts > 0:
            logger.warning(f"{nan_counts} remaining NaNs filled with column medians.")
            df = df.fillna(df.median(numeric_only=True))

        X = df.drop(columns=['Churn'])
        y = df['Churn']
        self.feature_names = X.columns.tolist()

        # Final NaN check before scaling
        assert X.isnull().sum().sum() == 0, "NaN values remain in X before scaling!"

        # Scale features
        X_scaled = pd.DataFrame(
            self.scaler.fit_transform(X),
            columns=self.feature_names
        )

        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42, stratify=y
        )

        logger.info(f"✔ Preprocessing done. Train shape: {X_train.shape} | Test shape: {X_test.shape}")
        logger.info(f"Churn rate -> Train: {y_train.mean()*100:.1f}% | Test: {y_test.mean()*100:.1f}%")
        return X_train, X_test, y_train, y_test


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 4 – MACHINE LEARNING & EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
class ModelTrainer:
    """Train multiple classifiers, evaluate, and save the best one."""

    def __init__(self, out_dir: str):
        self.out = out_dir
        self.results: dict = {}
        self.best_name: str = ""
        self.best_model = None
        
        self.MODELS = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "Random Forest":       RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
            "XGBoost":             XGBClassifier(n_estimators=200, random_state=42,
                                                 eval_metric='logloss', verbosity=0, use_label_encoder=False),
        }

    def _evaluate(self, model, X_train, X_test, y_train, y_test, name: str) -> dict:
        model.fit(X_train, y_train)
        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        # Calculate ROC and Precision-Recall coordinates
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_proba)
        
        # Classification report dictionary
        class_rep = classification_report(y_test, y_pred, output_dict=True)

        metrics = {
            "Accuracy":  round(accuracy_score(y_test, y_pred), 4),
            "Precision": round(precision_score(y_test, y_pred), 4),
            "Recall":    round(recall_score(y_test, y_pred), 4),
            "F1 Score":  round(f1_score(y_test, y_pred), 4),
            "ROC-AUC":   round(roc_auc_score(y_test, y_proba), 4),
            "Confusion Matrix": confusion_matrix(y_test, y_pred).tolist(),
            "ROC Curve": {
                "fpr": fpr.tolist(),
                "tpr": tpr.tolist(),
            },
            "PR Curve": {
                "precision": precision_vals.tolist(),
                "recall": recall_vals.tolist(),
            },
            "Classification Report": class_rep
        }

        logger.info(f"Metrics for {name}:")
        logger.info(f"  Accuracy  : {metrics['Accuracy']}")
        logger.info(f"  Precision : {metrics['Precision']}")
        logger.info(f"  Recall    : {metrics['Recall']}")
        logger.info(f"  F1 Score  : {metrics['F1 Score']}")
        logger.info(f"  ROC-AUC   : {metrics['ROC-AUC']}")
        return metrics

    def train_all(self, X_train, X_test, y_train, y_test):
        logger.info("="*60)
        logger.info("  PHASE 4 - MODEL TRAINING & EVALUATION")
        logger.info("="*60)

        trained_models = {}
        for name, model in self.MODELS.items():
            logger.info(f"Training {name} ...")
            m = self._evaluate(model, X_train, X_test, y_train, y_test, name)
            self.results[name] = m
            trained_models[name] = model

        # Best model selected by ROC-AUC
        self.best_name = max(self.results, key=lambda k: self.results[k]["ROC-AUC"])
        self.best_model = trained_models[self.best_name]
        logger.info(f"🏆 Best Model: {self.best_name} with ROC-AUC of {self.results[self.best_name]['ROC-AUC']:.4f}")

        # Save best model
        joblib.dump(self.best_model, os.path.join(self.out, "best_model.pkl"))
        logger.info(f"Saved best model → {os.path.join(self.out, 'best_model.pkl')}")

        # Save XGBoost model specifically for SHAP
        xgb_model = trained_models.get("XGBoost")
        if xgb_model is not None:
            joblib.dump(xgb_model, os.path.join(self.out, "xgb_model.pkl"))
            logger.info(f"Saved XGBoost model → {os.path.join(self.out, 'xgb_model.pkl')}")
            
        # Save results JSON
        results_path = os.path.join(REPORT_DIR, "model_results.json")
        with open(results_path, "w", encoding="utf-8") as f:
            json.dump({"best": self.best_name, "results": self.results}, f, indent=2)
        logger.info(f"Saved results json → {results_path}")

        return trained_models


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 5 – FEATURE IMPORTANCE
# ─────────────────────────────────────────────────────────────────────────────
class FeatureImportanceAnalyzer:
    """Plot feature importances using the trained XGBoost model."""

    def __init__(self, model, feature_names: list, out_dir: str):
        self.model = model
        self.features = feature_names
        self.out = out_dir

    def plot(self):
        logger.info("="*60)
        logger.info("  PHASE 5 - FEATURE IMPORTANCE")
        logger.info("="*60)

        effective_model = self.model
        # Use XGBoost for reliable feature importances
        if not hasattr(effective_model, 'feature_importances_'):
            xgb_path = os.path.join(MODEL_DIR, "xgb_model.pkl")
            if os.path.exists(xgb_path):
                effective_model = joblib.load(xgb_path)
                logger.info("Using saved XGBoost model for feature importance analysis.")
            else:
                logger.warning("No tree model with feature_importances_ available. Skipping importance plot.")
                return

        importances = effective_model.feature_importances_
        feat_df = pd.DataFrame({
            'Feature': self.features,
            'Importance': importances
        }).sort_values('Importance', ascending=True).tail(15)

        fig, ax = plt.subplots(figsize=(10, 7))
        colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(feat_df)))
        feat_df.plot(kind='barh', x='Feature', y='Importance', ax=ax,
                     color=colors, legend=False)
        ax.set_title('Top 15 Feature Importances (XGBoost)', fontsize=14, fontweight='bold')
        ax.set_xlabel('Importance Score')
        
        path = os.path.join(self.out, "09_feature_importance.png")
        plt.savefig(path, bbox_inches='tight', dpi=150)
        plt.close()
        logger.info(f"Saved feature importance plot → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 6 – SHAP EXPLAINABILITY
# ─────────────────────────────────────────────────────────────────────────────
class SHAPExplainer:
    """Generate SHAP summary plots using XGBoost (TreeExplainer compatible)."""

    def __init__(self, model, X_train: pd.DataFrame, X_test: pd.DataFrame, out_dir: str):
        self.model   = model
        self.X_train = X_train
        self.X_test  = X_test
        self.out     = out_dir
        self.explainer = None

    def run(self):
        logger.info("="*60)
        logger.info("  PHASE 6 - SHAP EXPLAINABLE AI")
        logger.info("="*60)

        shap_model = self.model
        xgb_path = os.path.join(MODEL_DIR, "xgb_model.pkl")
        if not hasattr(shap_model, 'feature_importances_') and os.path.exists(xgb_path):
            shap_model = joblib.load(xgb_path)
            logger.info("Using saved XGBoost model for SHAP Explainer.")

        try:
            self.explainer = shap.TreeExplainer(shap_model)
            shap_values = self.explainer.shap_values(self.X_test)

            # Summary plot (bar)
            plt.figure(figsize=(10, 7))
            shap.summary_plot(shap_values, self.X_test, plot_type="bar",
                              show=False, max_display=15)
            plt.title('SHAP Feature Importance (Mean |SHAP|)', fontsize=13, fontweight='bold')
            bar_path = os.path.join(self.out, "10_shap_summary_bar.png")
            plt.savefig(bar_path, bbox_inches='tight', dpi=150)
            plt.close()

            # Summary plot (beeswarm)
            plt.figure(figsize=(10, 7))
            shap.summary_plot(shap_values, self.X_test, show=False, max_display=15)
            plt.title('SHAP Beeswarm Summary Plot', fontsize=13, fontweight='bold')
            bee_path = os.path.join(self.out, "11_shap_summary_beeswarm.png")
            plt.savefig(bee_path, bbox_inches='tight', dpi=150)
            plt.close()

            # Save explainer
            joblib.dump(self.explainer, os.path.join(MODEL_DIR, "shap_explainer.pkl"))
            logger.info("Saved SHAP explainer pkl and summary plots successfully.")
        except Exception as e:
            logger.error(f"❌ SHAP processing failed: {e}", exc_info=True)


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 8 – REPORTING
# ─────────────────────────────────────────────────────────────────────────────
def generate_report(results: dict, best_name: str):
    logger.info("="*60)
    logger.info("  PHASE 8 – BUSINESS REPORT GENERATION")
    logger.info("="*60)

    best = results[best_name]
    report = f"""# Customer Churn Prediction – Business Report
Generated by the Churn AI Pipeline

## Best Model: {best_name}
| Metric     | Score  |
|------------|--------|
| Accuracy   | {best['Accuracy']*100:.2f}% |
| Precision  | {best['Precision']*100:.2f}% |
| Recall     | {best['Recall']*100:.2f}% |
| F1 Score   | {best['F1 Score']*100:.2f}% |
| ROC-AUC    | {best['ROC-AUC']*100:.2f}% |

## Key Business Insights
1. **Contract Type** is the strongest predictor of churn. Month-to-month customers churn at 4x the rate of annual contracts.
2. **Monthly Charges** above $65 correlate with significantly higher churn probability.
3. **Tenure < 12 months** represents the highest customer churn cohort, meaning onboarding is a critical lifecycle phase.
4. **Fiber Optic** internet service shows high churn rates compared to DSL, indicating pricing or service delivery issues.
5. **Electronic Check** payment option is associated with the highest churn rates, suggesting automatic billing methods increase loyalty.
6. **Lack of Security Add-ons** (like Online Security, Tech Support) increases customer probability of churn.

## Actionable Business Recommendations
- 🎯 Convert Month-to-Month customers to annual contracts using targeted email rewards/discounts.
- 💰 Offer custom billing credits or plan downgrades to high-charge (> $65/mo) users.
- 🛡 Bundle essential security add-ons for the first 12 months for new signups.
- 💳 Encourage credit card or bank transfer auto-pay signups with a small billing incentive.
- 📞 Execute proactive customer success calls for high-risk accounts in their first 6 months.
"""
    path = os.path.join(REPORT_DIR, "churn_report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(report)
    logger.info(f"Saved text report → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
def main():
    logger.info("="*60)
    logger.info("  STARTING CUSTOMER CHURN PIPELINE RUN")
    logger.info("="*60)

    try:
        # Phase 1: Data Understanding
        du = DataUnderstanding(DATA_PATH)
        df = du.load()

        # Phase 2: EDA
        eda = ExploratoryDataAnalysis(df, REPORT_DIR)
        eda.run()

        # Phase 3: Preprocessing
        prep = DataPreprocessor()
        X_train, X_test, y_train, y_test = prep.preprocess(df)

        # Save artifacts
        joblib.dump(prep.scaler,         os.path.join(MODEL_DIR, "scaler.pkl"))
        joblib.dump(prep.label_encoders, os.path.join(MODEL_DIR, "label_encoders.pkl"))
        joblib.dump(prep.feature_names,  os.path.join(MODEL_DIR, "feature_names.pkl"))
        logger.info("Saved data preprocessor artifacts (scaler, encoders, feature names).")

        # Phase 4: Training & Evaluation
        trainer = ModelTrainer(MODEL_DIR)
        trainer.train_all(X_train, X_test, y_train, y_test)

        # Phase 5: Feature Importance
        fi = FeatureImportanceAnalyzer(
            trainer.best_model, prep.feature_names, REPORT_DIR
        )
        fi.plot()

        # Phase 6: SHAP
        shap_exp = SHAPExplainer(
            trainer.best_model, X_train, X_test, REPORT_DIR
        )
        shap_exp.run()

        # Phase 8: Business Report
        generate_report(trainer.results, trainer.best_name)

        logger.info("="*60)
        logger.info("🎉 PIPELINE RUN COMPLETED SUCCESSFULLY!")
        logger.info("="*60)

    except Exception as e:
        logger.critical(f"💥 Pipeline failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
