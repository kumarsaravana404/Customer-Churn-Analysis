"""
preprocessing/preprocessor.py
Universal preprocessing pipeline for the ChurnIQ platform.
Works with ANY customer dataset — not tied to Telco-specific columns.
"""

import warnings
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")


class UniversalPreprocessor:
    """
    Handles end-to-end preprocessing for any binary classification dataset.

    Pipeline:
      1. Drop ID / excluded columns
      2. Remove exact duplicate rows
      3. Coerce numeric columns
      4. Handle missing values (median for numeric, mode for categorical)
      5. Detect & cap outliers (IQR method)
      6. Encode target column → binary integer
      7. Encode categorical columns → LabelEncoder
      8. Scale numeric features → StandardScaler
      9. Train / test split (stratified)
    """

    def __init__(self):
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.scaler:         StandardScaler = StandardScaler()
        self.feature_names:  List[str]      = []
        self.target_col:     str            = ""
        self.excluded_cols:  List[str]      = []
        self._fitted:        bool           = False

    # ─── Main Pipeline ────────────────────────────────────────────────────────
    def preprocess(
        self,
        df:            pd.DataFrame,
        target_col:    str,
        exclude_cols:  Optional[List[str]] = None,
        test_size:     float = 0.20,
        random_state:  int   = 42,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, dict]:
        """
        Run the full preprocessing pipeline.

        Returns:
            X_train, X_test, y_train, y_test, stats_dict
        """
        self.target_col    = target_col
        self.excluded_cols = list(exclude_cols or [])
        stats: dict        = {}

        df = df.copy()

        # ── Step 1: Drop excluded & ID columns ──────────────────────────────
        drop_cols = [c for c in self.excluded_cols if c in df.columns and c != target_col]
        df.drop(columns=drop_cols, inplace=True, errors="ignore")
        stats["dropped_columns"] = drop_cols

        # ── Step 2: Remove duplicate rows ───────────────────────────────────
        n_before = len(df)
        df.drop_duplicates(inplace=True)
        df.reset_index(drop=True, inplace=True)
        stats["duplicates_removed"] = n_before - len(df)

        # ── Step 3: Coerce numeric-looking object columns ────────────────────
        for col in df.select_dtypes(include="object").columns:
            if col == target_col:
                continue
            coerced = pd.to_numeric(df[col], errors="coerce")
            # If >70% successfully converted, treat as numeric
            if coerced.notna().mean() > 0.70:
                df[col] = coerced

        # ── Step 4: Handle missing values ────────────────────────────────────
        missing_filled: dict = {}
        for col in df.columns:
            n_null = df[col].isnull().sum()
            if n_null == 0:
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                fill_val = df[col].median()
                df[col].fillna(fill_val, inplace=True)
                missing_filled[col] = f"median ({fill_val:.2f})"
            else:
                mode_vals = df[col].mode()
                fill_val  = mode_vals.iloc[0] if len(mode_vals) > 0 else "Unknown"
                df[col].fillna(fill_val, inplace=True)
                missing_filled[col] = f"mode ({fill_val})"
        stats["missing_filled"] = missing_filled

        # ── Step 5: Outlier capping (IQR, numeric features only) ─────────────
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        num_cols = [c for c in num_cols if c != target_col]
        outlier_cols: list = []
        for col in num_cols:
            q1 = df[col].quantile(0.01)
            q3 = df[col].quantile(0.99)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            out_mask = (df[col] < lower) | (df[col] > upper)
            if out_mask.sum() > 0:
                df[col] = df[col].clip(lower, upper)
                outlier_cols.append(col)
        stats["outlier_capped_columns"] = outlier_cols

        # ── Step 6: Encode target column ─────────────────────────────────────
        y_raw = df[target_col].copy()
        y = self._encode_target(y_raw)
        stats["target_distribution"] = y.value_counts().to_dict()
        stats["churn_rate"]          = round(float(y.mean()) * 100, 2)
        df[target_col]               = y

        # ── Step 7: Encode categorical features ──────────────────────────────
        cat_cols = df.select_dtypes(include="object").columns.tolist()
        cat_cols = [c for c in cat_cols if c != target_col]
        for col in cat_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            self.label_encoders[col] = le
        stats["encoded_categorical_columns"] = cat_cols

        # ── Step 8: Separate X / y ────────────────────────────────────────────
        X = df.drop(columns=[target_col])
        y = df[target_col]

        # Final NaN fill safety net
        X = X.fillna(X.median(numeric_only=True))
        assert X.isnull().sum().sum() == 0, "NaN values remain in X before scaling!"
        self.feature_names = X.columns.tolist()

        # ── Step 9: Scale features ────────────────────────────────────────────
        X_scaled = pd.DataFrame(
            self.scaler.fit_transform(X),
            columns=self.feature_names,
        )
        stats["n_features"]  = len(self.feature_names)
        stats["n_rows_used"] = len(X_scaled)

        # ── Step 10: Train / test split ───────────────────────────────────────
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y,
            test_size=test_size,
            random_state=random_state,
            stratify=y,
        )
        stats["train_rows"] = len(X_train)
        stats["test_rows"]  = len(X_test)
        stats["train_churn_rate"] = round(float(y_train.mean()) * 100, 2)
        stats["test_churn_rate"]  = round(float(y_test.mean()) * 100, 2)

        self._fitted = True
        return X_train, X_test, y_train, y_test, stats

    # ─── Inference-Time Transform ─────────────────────────────────────────────
    def transform_for_prediction(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply the fitted preprocessing pipeline to a new prediction DataFrame
        (no target column required).
        """
        if not self._fitted:
            raise RuntimeError("Preprocessor has not been fitted yet. Call preprocess() first.")

        df = df.copy()

        # Drop excluded columns (if present)
        drop_cols = [c for c in self.excluded_cols if c in df.columns]
        df.drop(columns=drop_cols, inplace=True, errors="ignore")

        # Coerce numeric-looking object columns
        for col in df.select_dtypes(include="object").columns:
            coerced = pd.to_numeric(df[col], errors="coerce")
            if coerced.notna().mean() > 0.70:
                df[col] = coerced

        # Fill missing values
        for col in df.columns:
            if df[col].isnull().any():
                if pd.api.types.is_numeric_dtype(df[col]):
                    df[col].fillna(df[col].median(), inplace=True)
                else:
                    mode_v = df[col].mode()
                    df[col].fillna(mode_v.iloc[0] if len(mode_v) else "Unknown", inplace=True)

        # Encode categoricals using fitted LabelEncoders
        for col in df.select_dtypes(include="object").columns:
            if col in self.label_encoders:
                le      = self.label_encoders[col]
                classes = le.classes_
                # Handle unseen labels safely
                df[col] = df[col].astype(str).apply(
                    lambda x: le.transform([x])[0] if x in classes
                    else le.transform([classes[0]])[0]
                )
            else:
                # Unknown categorical column — drop it
                df.drop(columns=[col], inplace=True, errors="ignore")

        # Align to training feature set
        df = df.reindex(columns=self.feature_names, fill_value=0)
        df = df.fillna(0)

        # Scale
        X_scaled = pd.DataFrame(
            self.scaler.transform(df),
            columns=self.feature_names,
        )
        return X_scaled

    # ─── Dataset Validation ───────────────────────────────────────────────────
    def validate_for_training(
        self,
        df:           pd.DataFrame,
        target_col:   str,
        exclude_cols: Optional[List[str]] = None,
    ) -> Tuple[bool, List[str]]:
        """
        Validate the dataset before training.
        Returns (is_ready: bool, issues: list[str])
        """
        issues: List[str] = []
        exclude_cols = exclude_cols or []

        # Minimum rows
        if len(df) < 100:
            issues.append(f"Too few rows: {len(df):,}. Minimum 100 required.")

        # Target column exists
        if target_col not in df.columns:
            issues.append(f"Target column '{target_col}' not found in dataset.")
            return False, issues

        # Target binary check
        target_series = df[target_col].dropna()
        n_target_uniq = target_series.nunique()
        if n_target_uniq < 2:
            issues.append("Target column has fewer than 2 unique values. Cannot train.")
        if n_target_uniq > 20:
            issues.append(f"Target column has {n_target_uniq} unique values. Ensure it's a binary classification target.")

        # Missing values > 50%
        high_miss = [
            col for col in df.columns
            if df[col].isnull().mean() > 0.50 and col not in exclude_cols
        ]
        if high_miss:
            issues.append(f"Columns with > 50% missing: {high_miss}. Consider excluding them.")

        # Feature columns check (after exclusions)
        feature_cols = [
            c for c in df.columns
            if c != target_col and c not in exclude_cols
        ]
        if len(feature_cols) < 2:
            issues.append("Fewer than 2 feature columns remain after exclusions.")

        # Class balance
        try:
            y_encoded = self._encode_target(target_series)
            minority_pct = float(y_encoded.value_counts(normalize=True).min()) * 100
            if minority_pct < 3:
                issues.append(
                    f"Severe class imbalance: minority class is only {minority_pct:.1f}%. "
                    "Model performance may be affected."
                )
        except Exception:
            pass

        is_ready = len(issues) == 0
        return is_ready, issues

    # ─── Internal Helpers ─────────────────────────────────────────────────────
    def _encode_target(self, series: pd.Series) -> pd.Series:
        """Encode target to 0/1 integers."""
        s = series.copy()

        # Already numeric
        if pd.api.types.is_numeric_dtype(s):
            unique_vals = set(s.dropna().unique())
            if unique_vals <= {0, 1}:
                return s.astype(int)
            # Multi-value numeric → use LabelEncoder
            le = LabelEncoder()
            return pd.Series(le.fit_transform(s.astype(str)), index=s.index)

        # String mapping
        str_s   = s.astype(str).str.strip().str.lower()
        mapping = {
            "yes": 1, "no": 0,
            "true": 1, "false": 0,
            "1": 1, "0": 0,
            "churn": 1, "no churn": 0,
            "churned": 1, "not churned": 0,
            "exited": 1, "retained": 0,
            "left": 1, "stayed": 0,
            "cancelled": 1, "active": 0,
            "inactive": 1,
        }

        mapped = str_s.map(mapping)
        if mapped.notna().mean() >= 0.90:
            # Fill remaining NaN from known mapping
            mapped = mapped.fillna(0).astype(int)
            return pd.Series(mapped.values, index=s.index)

        # Fallback: LabelEncoder
        le = LabelEncoder()
        encoded = le.fit_transform(str_s.fillna("unknown"))
        return pd.Series(encoded, index=s.index, dtype=int)
