"""
prediction/predictor.py
Universal prediction pipeline for the ChurnIQ platform.
Supports both session-trained models and the legacy Telco model.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, cast

import joblib  # type: ignore[import-untyped]
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

RISK_HIGH   = 0.70
RISK_MEDIUM = 0.30


class ChurnPredictor:
    """
    Loads model artifacts from a given directory and runs churn predictions.
    """

    model_dir:      Path
    model:          Any
    preprocessor:   Any
    scaler:         Any
    label_encoders: dict[str, Any]
    feature_names:  list[str]
    _loaded:        bool

    def __init__(self, model_dir: str) -> None:
        self.model_dir      = Path(model_dir)
        self.model          = None
        self.preprocessor   = None
        self.scaler         = None
        self.label_encoders = {}
        self.feature_names  = []
        self._loaded        = False

    # ─── Load Artifacts ───────────────────────────────────────────────────────
    def load(self) -> bool:
        """Load all model artifacts. Returns True on success."""
        try:
            prep_path = self.model_dir / "preprocessor.pkl"
            if prep_path.exists():
                prep_data: Any = joblib.load(str(prep_path))
                if isinstance(prep_data, dict):
                    from preprocessing.preprocessor import UniversalPreprocessor
                    self.preprocessor = UniversalPreprocessor()
                    self.preprocessor.scaler = cast(Any, prep_data.get("scaler"))
                    self.preprocessor.label_encoders = cast(dict[str, Any], prep_data.get("label_encoders", {}))
                    self.preprocessor.feature_names = cast(list[str], prep_data.get("feature_names", []))
                    self.preprocessor.excluded_cols = cast(list[str], prep_data.get("excluded_cols", []))
                    self.preprocessor.target_col = cast(str, prep_data.get("target_col", ""))
                    self.preprocessor._fitted = cast(bool, prep_data.get("_fitted", True))
                else:
                    self.preprocessor = prep_data
                
                self.feature_names  = list(self.preprocessor.feature_names)
                self.scaler         = self.preprocessor.scaler
                self.label_encoders = dict(self.preprocessor.label_encoders)
            else:
                # Fallback: load individual legacy artifacts
                scaler_path = self.model_dir / "scaler.pkl"
                le_path     = self.model_dir / "label_encoders.pkl"
                fn_path     = self.model_dir / "feature_names.pkl"
                if scaler_path.exists():
                    self.scaler = joblib.load(str(scaler_path))
                if le_path.exists():
                    self.label_encoders = cast(dict[str, Any], joblib.load(str(le_path)))
                if fn_path.exists():
                    self.feature_names = cast(list[str], joblib.load(str(fn_path)))

            # Load best model
            model_path = self.model_dir / "best_model.pkl"
            if not model_path.exists():
                return False
            self.model   = joblib.load(str(model_path))
            self._loaded = True
            return True

        except Exception as e:
            print(f"[ChurnPredictor] Load error: {e}")
            return False

    # ─── Predict on DataFrame ─────────────────────────────────────────────────
    def predict(
        self,
        df: pd.DataFrame,
        exclude_cols: list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Run churn prediction on a DataFrame (without target column).

        Returns the original DataFrame enriched with:
          - Churn_Prediction (0 / 1)
          - Churn_Probability (float 0–1)
          - Risk_Level (High / Medium / Low)
        """
        if not self._loaded or self.model is None:
            raise RuntimeError("Artifacts not loaded. Call .load() first.")

        exclude_cols_list = list(exclude_cols or [])
        result_df         = df.copy()

        # Preprocess
        if self.preprocessor is not None:
            X_scaled = self.preprocessor.transform_for_prediction(df)
        else:
            X_scaled = self._legacy_transform(df, exclude_cols_list)

        # Predict
        probs       = cast(Any, self.model).predict_proba(X_scaled)[:, 1]
        predictions = (probs >= 0.5).astype(int)
        risk_levels = [
            "High"   if p >= RISK_HIGH   else
            ("Medium" if p >= RISK_MEDIUM else "Low")
            for p in probs
        ]

        result_df["Churn_Prediction"]  = predictions
        result_df["Churn_Probability"] = np.round(probs, 4)
        result_df["Risk_Level"]        = risk_levels

        return result_df

    # ─── Predict Single Row ───────────────────────────────────────────────────
    def predict_single(self, row_dict: dict[str, Any]) -> dict[str, Any]:
        """
        Predict for a single customer row dict.
        Returns {prediction, probability, risk_level}.
        """
        df      = pd.DataFrame([row_dict])
        result  = self.predict(df)
        prob    = float(result["Churn_Probability"].iloc[0])
        pred    = int(result["Churn_Prediction"].iloc[0])
        risk    = str(result["Risk_Level"].iloc[0])
        return {"prediction": pred, "probability": prob, "risk_level": risk}

    # ─── Batch Summary Stats ──────────────────────────────────────────────────
    @staticmethod
    def summarise_predictions(pred_df: pd.DataFrame) -> dict[str, Any]:
        """Return a summary dict from a predictions DataFrame."""
        total = len(pred_df)
        if total == 0:
            return {}

        high   = int(cast(Any, (pred_df["Risk_Level"] == "High").sum()))
        medium = int(cast(Any, (pred_df["Risk_Level"] == "Medium").sum()))
        low    = int(cast(Any, (pred_df["Risk_Level"] == "Low").sum()))
        churn_rate = float(cast(Any, (pred_df["Churn_Prediction"] == 1).mean())) * 100

        return {
            "total_customers":  total,
            "high_risk":        high,
            "medium_risk":      medium,
            "low_risk":         low,
            "predicted_churn_rate": round(float(churn_rate), 2),
            "avg_churn_probability": round(float(cast(Any, pred_df["Churn_Probability"].mean())), 4),
        }

    # ─── Legacy Telco Transform ───────────────────────────────────────────────
    def _legacy_transform(self, df: pd.DataFrame, exclude_cols: list[str]) -> pd.DataFrame:
        """
        Transform for the original Telco model artifacts (no full preprocessor saved).
        Replicates the logic from the original streamlit_app.py.
        """
        def get_tenure_cohort(t: Any) -> str:
            val = float(t)
            if val <= 12:
                return '0-12mo'
            elif val <= 24:
                return '13-24mo'
            elif val <= 48:
                return '25-48mo'
            else:
                return '49-72mo'

        df2 = df.copy()
        # Drop excluded columns
        drop_cols = [c for c in exclude_cols if c in df2.columns]
        df2.drop(columns=drop_cols, inplace=True, errors="ignore")

        # Telco-specific feature engineering
        if "tenure" in df2.columns:
            if "MonthlyCharges" in df2.columns:
                df2["Charges_to_Tenure_Ratio"] = df2["MonthlyCharges"] / (df2["tenure"] + 1)
            df2["Tenure_Cohort"] = df2["tenure"].apply(get_tenure_cohort)

        # Encode using fitted LabelEncoders
        for col in df2.select_dtypes(include="object").columns:
            if col in self.label_encoders:
                le      = self.label_encoders[col]
                classes = le.classes_
                df2[col] = df2[col].astype(str).apply(
                    lambda x: le.transform([x])[0] if x in classes
                    else le.transform([classes[0]])[0]
                )

        # Align & scale
        df2 = df2.reindex(columns=self.feature_names, fill_value=0)
        
        if self.scaler is not None:
            X_scaled = pd.DataFrame(
                cast(Any, self.scaler).transform(df2),
                columns=self.feature_names,
            )
        else:
            X_scaled = df2
        return X_scaled
