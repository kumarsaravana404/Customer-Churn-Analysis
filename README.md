# 🔮 Customer Churn Prediction & Explainable AI (XAI) Dashboard

A production-grade, end-to-end Machine Learning and Business Intelligence solution designed to identify high-risk customer churn, calculate revenue-at-risk, and explain predictions using SHAP (Explainable AI). 

---

## 📄 Project Resume Description (For Career Use)
**Customer Churn Prediction & Explainable AI (XAI) Platform**
- Designed and built a production-ready customer retention dashboard using **Streamlit, Scikit-learn, XGBoost, Plotly, and SHAP**.
- Created an end-to-end Python ML pipeline (`train.py`) that cleans raw customer profiles, engineers risk metrics (`Charges-to-Tenure Ratio`), trains multiple classifiers (Logistic Regression, Random Forest, XGBoost), and automatically exports the champion model.
- Integrated **SHAP TreeExplainer** to translate black-box model predictions into individual, human-readable waterfall charts and contribution tables, resolving regulatory explainability needs.
- Developed a **Revenue Risk module** that calculates Monthly Recurring Revenue (MRR) at risk ($139K active risk identified) and segments accounts into Low, Medium, and High-value cohorts.
- Implemented professional **PDF/CSV reporting** using `fpdf2` for instant executive-level downloads.

---

## 📈 System Architecture

```mermaid
graph TD
    A[Raw Data: data/Churn.csv] --> B(Pipeline: train.py)
    B --> C[Data Cleaning & Feature Engineering]
    C --> D[Model Selection & Multi-Classifier Training]
    D --> E[Champion Model Export: models/best_model.pkl]
    D --> F[SHAP Explainer Export: models/shap_explainer.pkl]
    D --> G[Pipeline Logs & Metrics: reports/model_results.json]
    
    H[Streamlit Web App: app/streamlit_app.py] --> I[Load Models & Artifacts]
    I --> J[Page 1: Executive Dashboard - MRR KPI Cards]
    I --> K[Page 2: Customer Segmentation - Value Clusters]
    I --> L[Page 3: Feature Importance - Top Drivers]
    I --> M[Page 4: Revenue Risk Analysis - MRR Impact]
    I --> N[Page 5: Predict Churn - Dynamic Input Form]
    N --> N1[Validate Inputs & Correct TotalCharges]
    N --> N2[Generate PDF/CSV Client Report Cards]
    I --> O[Page 6: Explainable AI - SHAP Waterfall plots]
    I --> P[Page 7: Model Performance - ROC & PR Curves]
    I --> Q[Page 8: Business Insights - Retention Framework]
```

---

## 📊 Core Features

### 1. Machine Learning Pipeline (`train.py`)
- **Robust Preprocessing & Cleaning:** Auto-resolves missing numeric values (e.g., empty string values in `TotalCharges`), scales numeric variables, and encodes categoricals.
- **Feature Engineering:** Creates `Charges_to_Tenure_Ratio` and `Tenure_Cohort` bins to capture early-stage customer friction.
- **Multi-Model Benchmark:** Trains Logistic Regression, Random Forest, and XGBoost. Evaluates using ROC-AUC, Accuracy, Precision, Recall, and F1 Score.
- **Artifact Export:** Saves the optimal model, XGBoost classifier, Standard Scaler, Label Encoders, Feature list, SHAP Explainer, and a JSON reports database.

### 2. Streamlit Business Dashboard (`app/streamlit_app.py`)
- **Executive Intelligence Dashboard:** Real-time KPI counts (Total customers, churn rate, monthly and annual revenue at risk) with tooltips.
- **Customer Value Segmentation:** Clusters accounts into Low, Medium, and High-value segments based on Tenure and Monthly Charges, mapping retention strategies to lifetime value.
- **Revenue Risk Module:** Tabulates the top 100 high-risk accounts and details MRR exposure by Payment Method and Contract Type.
- **Real-Time Predictor with Risk Level Alerts:** Color-coded risk alerts (High, Medium, Low) and confidence scores. Auto-corrects inconsistent Total Charges entries.
- **Explainable AI (SHAP):** Combines population-level beeswarm charts with individual waterfall plots showing exactly how customer attributes push prediction scores. Includes human-readable translations.
- **Champion Performance Analysis:** Compares classifiers using interactive Plotly ROC and Precision-Recall curves, confusion matrices, and detailed classification reports.
- **PDF & CSV Download Cards:** Generates corporate-ready PDF reports with profile details and actionable retention recommendations.

---

## 🚀 Installation & Setup

### 1. Clone the Workspace
Make sure your terminal is inside the root directory `Customer_Churn/`.

### 2. Install Dependencies
Initialize a virtual environment and install the required modules:
```bash
pip install -r requirements.txt
```

### 3. Run the Training Pipeline
Run the preprocessing and training sequence to generate all models and report files:
```bash
python train.py
```
*Note: This creates the `models/` and `reports/` folder containing the saved classifiers, scaler, encodings, and performance JSON.*

### 4. Start the Streamlit Dashboard
Launch the web interface locally:
```bash
streamlit run app/streamlit_app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 📁 Project Structure

```
Customer_Churn/
├── data/
│   └── Churn.csv                  # Raw IBM Telco customer dataset (7,043 rows)
│
├── app/
│   └── streamlit_app.py           # Multi-page Streamlit dashboard app
│
├── models/
│   ├── best_model.pkl             # Best benchmark classifier (Logistic Regression)
│   ├── xgb_model.pkl              # XGBoost model saved for SHAP/Feature Importance
│   ├── scaler.pkl                 # StandardScaler object
│   ├── label_encoders.pkl         # Fitted label encoders dictionary
│   ├── feature_names.pkl          # Ordered list of pipeline features
│   └── shap_explainer.pkl         # Saved TreeExplainer object
│
├── reports/
│   ├── model_results.json         # Performance metrics and curve coordinates
│   ├── churn_report.md            # Textual business report
│   ├── pipeline.log               # Model training run log details
│   ├── predictions.log            # Logs predicting individual transactions
│   └── *.png                      # Pre-compiled global SHAP and EDA figures
│
├── train.py                       # Modular data science training pipeline
├── requirements.txt               # Library dependencies
└── README.md                      # Professional project documentation
```

---

## 🖼️ Dashboard Walkthrough & Screenshots

### 1. Executive Dashboard
Displays project overview, objectives, key KPI cards (MRR at risk, churn rates), and contract type histograms. Hover over the KPI cards to view descriptive tooltips.

### 2. Customer Segmentation
Visualizes the customer base clustered into High, Medium, and Low-value groups. Includes a 2D interactive scatter plot of tenure vs charges.

### 3. Revenue Risk Analysis
Includes charts showing revenue at risk sorted by payment type and contract type, alongside a searchable tabular list of the top 100 high-risk accounts.

### 4. Predict Churn Page
A dynamic form to input client parameters. Displays a colored gauge representing prediction score, a status alert, and tailored recommendations. Includes buttons to download a CSV summary or a corporate-branded PDF report.

### 5. Explainable AI Page
Shows global SHAP beeswarm importance plots alongside per-customer waterfall charts, explaining how month-to-month contracts or charges push prediction scores.

---

## 🔮 Future Enhancements
1. **Dynamic Re-training:** Build a webhook to trigger model updates when new batches of churned records are added.
2. **SMOTE Resampling:** Test synthetic oversampling techniques on the minority churn class to further improve XGBoost recall scores.
3. **Hyperparameter Tuning:** Add GridSearch/Optuna steps to `train.py` for automated parameter optimization.
