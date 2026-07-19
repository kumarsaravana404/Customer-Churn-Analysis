"""
preprocessing/data_analyzer.py
Intelligent dataset analyzer for the ChurnIQ platform.
Detects column types, computes a Data Quality Score, identifies the dataset type,
auto-detects the target column, and suggests feature exclusions.
"""

import re
import warnings
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


class DatasetAnalyzer:
    """
    Performs comprehensive AI-driven analysis on any uploaded customer dataset.
    """

    # Target column keyword patterns
    TARGET_KEYWORDS = [
        'churn', 'churned', 'exited', 'exit', 'cancelled', 'cancel',
        'left', 'renewed', 'status', 'retention', 'attrition',
        'subscription_status', 'active', 'inactive', 'lapsed',
        'converted', 'dropout', 'terminated', 'defected'
    ]

    # PII / ID columns to auto-exclude
    ID_KEYWORDS = [
        'id', 'customerid', 'customer_id', 'email', 'e_mail', 'phone',
        'phonenumber', 'phone_number', 'mobile', 'name', 'fullname',
        'first_name', 'last_name', 'surname', 'address', 'street',
        'zipcode', 'zip', 'postcode', 'uid', 'uuid', 'userid', 'user_id',
        'account_id', 'accountid', 'contact', 'ssn', 'ip', 'device_id',
        'session_id', 'transaction_id', 'order_id'
    ]

    # Dataset type indicator keywords (column name signals)
    DATASET_TYPE_SIGNALS: Dict[str, List[str]] = {
        "Telecom Customer Dataset": [
            'tenure', 'contract', 'monthlycharges', 'totalcharges',
            'internetservice', 'phoneservice', 'streamingmovies', 'streamingtv'
        ],
        "Banking / Financial Dataset": [
            'balance', 'creditscore', 'credit_score', 'geography',
            'hascrcard', 'numofproducts', 'isactivemember', 'estimatedsalary'
        ],
        "SaaS / Subscription Dataset": [
            'mrr', 'arr', 'subscription', 'plan', 'seats', 'usage',
            'logins', 'features_used', 'trial', 'billing_cycle'
        ],
        "Retail Customer Dataset": [
            'purchase_frequency', 'last_purchase', 'clv', 'rfm',
            'loyalty_score', 'coupon_used', 'cart_abandonment', 'returns'
        ],
        "Membership Dataset": [
            'member_since', 'membership_type', 'points', 'tier',
            'membership_status', 'renewal_date', 'expiry_date'
        ],
        "HR / Employee Dataset": [
            'department', 'jobrole', 'job_role', 'attrition',
            'overtime', 'years_at_company', 'job_satisfaction'
        ],
    }

    HIGH_CORR_THRESHOLD = 0.92
    MAX_CARDINALITY     = 50   # categorical columns with > this unique % are treated as high cardinality

    def __init__(self, df: pd.DataFrame):
        self.df       = df.copy()
        self.n_rows   = len(df)
        self.n_cols   = len(df.columns)
        self.report: dict = {}

    # ─── Public API ──────────────────────────────────────────────────────────────
    def run(self) -> dict:
        """Run the full analysis pipeline. Returns a comprehensive report dict."""
        self.report = {
            "shape":              (self.n_rows, self.n_cols),
            "columns":            self._column_analysis(),
            "missing":            self._missing_analysis(),
            "duplicates":         self._duplicate_analysis(),
            "correlation":        self._correlation_analysis(),
            "target_suggestions": self._detect_target(),
            "id_columns":         self._detect_id_columns(),
            "dataset_type":       self._detect_dataset_type(),
            "dq_score":           0.0,   # computed last
        }
        self.report["dq_score"] = self._compute_dq_score()
        return self.report

    # ─── Column Type Analysis ─────────────────────────────────────────────────
    def _column_analysis(self) -> Dict[str, dict]:
        """Classify each column by type and compute per-column stats."""
        col_info = {}
        for col in self.df.columns:
            series  = self.df[col]
            dtype   = series.dtype
            n_null  = int(series.isnull().sum())
            n_uniq  = int(series.nunique(dropna=True))
            pct_null = round(n_null / self.n_rows * 100, 2) if self.n_rows else 0

            col_type = self._classify_column(series, col)

            info: dict = {
                "dtype":     str(dtype),
                "col_type":  col_type,
                "n_missing": n_null,
                "pct_missing": pct_null,
                "n_unique":  n_uniq,
            }

            if col_type == "numerical":
                info.update({
                    "mean":   round(float(series.mean(skipna=True)), 4)  if pd.api.types.is_numeric_dtype(series) else None,
                    "std":    round(float(series.std(skipna=True)),  4)  if pd.api.types.is_numeric_dtype(series) else None,
                    "min":    round(float(series.min(skipna=True)),  4)  if pd.api.types.is_numeric_dtype(series) else None,
                    "max":    round(float(series.max(skipna=True)),  4)  if pd.api.types.is_numeric_dtype(series) else None,
                })
            elif col_type == "categorical":
                vc = series.value_counts(dropna=True)
                info["top_values"] = vc.head(5).to_dict()

            col_info[col] = info
        return col_info

    def _classify_column(self, series: pd.Series, col: str) -> str:
        """Classify a single column into: numerical, categorical, date, boolean, id, constant."""
        col_lower = col.lower().replace(" ", "_")

        # Constant
        if series.nunique(dropna=True) <= 1:
            return "constant"

        # Boolean
        if pd.api.types.is_bool_dtype(series):
            return "boolean"

        # Numeric types
        if pd.api.types.is_numeric_dtype(series):
            n_uniq = series.nunique(dropna=True)
            # If only 0/1 values → boolean-ish
            vals = set(series.dropna().unique())
            if vals <= {0, 1}:
                return "boolean"
            # If very low cardinality int → treat as categorical
            if n_uniq <= 12 and pd.api.types.is_integer_dtype(series):
                return "categorical"
            return "numerical"

        # Date / datetime types
        if pd.api.types.is_datetime64_any_dtype(series):
            return "date"

        # Object type — try date parsing on sample
        if series.dtype == object:
            sample = series.dropna().head(20).astype(str)
            date_matches = sum(
                bool(re.search(r'\d{4}[-/]\d{1,2}[-/]\d{1,2}', s)) for s in sample
            )
            if date_matches >= 5:
                return "date"

            # High cardinality string → likely ID
            n_uniq = series.nunique(dropna=True)
            if n_uniq / max(self.n_rows, 1) > 0.90:
                return "id"

            return "categorical"

        return "unknown"

    # ─── Missing Value Analysis ───────────────────────────────────────────────
    def _missing_analysis(self) -> dict:
        null_counts   = self.df.isnull().sum()
        null_pct      = (null_counts / self.n_rows * 100).round(2)
        total_missing = int(null_counts.sum())
        cols_with_missing = {
            col: {"count": int(null_counts[col]), "pct": float(null_pct[col])}
            for col in self.df.columns if null_counts[col] > 0
        }
        return {
            "total_missing_cells": total_missing,
            "total_missing_pct":   round(total_missing / max(self.n_rows * self.n_cols, 1) * 100, 2),
            "columns_with_missing": cols_with_missing,
            "complete_columns": int((null_counts == 0).sum()),
        }

    # ─── Duplicate Analysis ───────────────────────────────────────────────────
    def _duplicate_analysis(self) -> dict:
        n_dup = int(self.df.duplicated().sum())
        return {
            "duplicate_rows":  n_dup,
            "duplicate_pct":   round(n_dup / max(self.n_rows, 1) * 100, 2),
        }

    # ─── Correlation Analysis ─────────────────────────────────────────────────
    def _correlation_analysis(self) -> dict:
        num_df = self.df.select_dtypes(include=[np.number])
        if num_df.shape[1] < 2:
            return {"high_corr_pairs": [], "n_numeric": num_df.shape[1]}

        corr = num_df.corr().abs()
        pairs = []
        cols  = corr.columns.tolist()
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                val = corr.iloc[i, j]
                if val >= self.HIGH_CORR_THRESHOLD:
                    pairs.append({
                        "col_a":       cols[i],
                        "col_b":       cols[j],
                        "correlation": round(float(val), 4),
                    })
        return {
            "high_corr_pairs": sorted(pairs, key=lambda x: -x["correlation"]),
            "n_numeric":       num_df.shape[1],
        }

    # ─── Target Column Detection ──────────────────────────────────────────────
    def _detect_target(self) -> List[dict]:
        """Return ranked list of candidate target columns with confidence."""
        candidates = []
        for col in self.df.columns:
            col_lower = col.lower().replace(" ", "_").replace("-", "_")
            score = 0
            reason = []

            # Keyword match
            for kw in self.TARGET_KEYWORDS:
                if kw in col_lower:
                    score += 30
                    reason.append(f"keyword '{kw}'")
                    break

            # Binary values (0/1 or Yes/No)
            series = self.df[col].dropna()
            uniq = set(series.astype(str).str.strip().str.lower().unique())
            if uniq <= {"0", "1"}:
                score += 35
                reason.append("binary 0/1 values")
            elif uniq <= {"yes", "no"}:
                score += 35
                reason.append("binary Yes/No values")
            elif uniq <= {"true", "false"}:
                score += 30
                reason.append("boolean True/False")
            elif len(uniq) == 2:
                score += 15
                reason.append("exactly 2 unique values")

            if score >= 10:
                candidates.append({
                    "column":     col,
                    "score":      score,
                    "reason":     ", ".join(reason),
                    "unique_vals": sorted(list(uniq))[:5],
                })

        return sorted(candidates, key=lambda x: -x["score"])

    # ─── ID Column Detection ──────────────────────────────────────────────────
    def _detect_id_columns(self) -> List[str]:
        """Detect PII / ID columns that should be excluded from training."""
        id_cols = []
        for col in self.df.columns:
            col_lower = col.lower().replace(" ", "").replace("_", "")
            for kw in self.ID_KEYWORDS:
                if kw.replace("_", "") in col_lower:
                    id_cols.append(col)
                    break
            else:
                # High uniqueness heuristic
                n_uniq = self.df[col].nunique(dropna=True)
                if n_uniq / max(self.n_rows, 1) > 0.92 and n_uniq > 50:
                    id_cols.append(col)
        return list(dict.fromkeys(id_cols))   # deduplicate, preserve order

    # ─── Dataset Type Detection ───────────────────────────────────────────────
    def _detect_dataset_type(self) -> dict:
        """Classify the dataset type and compute a confidence score."""
        col_lower_set = {
            c.lower().replace(" ", "").replace("_", "").replace("-", "")
            for c in self.df.columns
        }
        scores: Dict[str, int] = {}

        for dtype_name, keywords in self.DATASET_TYPE_SIGNALS.items():
            match_count = sum(
                1 for kw in keywords
                if kw.replace("_", "").replace("-", "") in col_lower_set
            )
            scores[dtype_name] = match_count

        if not scores or max(scores.values()) == 0:
            return {
                "detected_type": "Generic Customer Dataset",
                "confidence":    "Low",
                "confidence_pct": 20,
                "scores":        scores,
            }

        best_type  = max(scores, key=scores.__getitem__)
        best_score = scores[best_type]
        total_kws  = len(self.DATASET_TYPE_SIGNALS[best_type])
        pct        = min(int(best_score / max(total_kws, 1) * 100), 98)

        confidence = "High" if pct >= 60 else ("Medium" if pct >= 30 else "Low")
        return {
            "detected_type":  best_type,
            "confidence":     confidence,
            "confidence_pct": pct,
            "scores":         scores,
        }

    # ─── Data Quality Score ───────────────────────────────────────────────────
    def _compute_dq_score(self) -> float:
        """
        Weighted DQ score 0–100.
        Weights: completeness=35, uniqueness=20, consistency=20, cardinality=15, balance=10
        """
        miss_info = self.report["missing"]
        dup_info  = self.report["duplicates"]
        col_info  = self.report["columns"]

        # Completeness: fraction of non-missing cells
        completeness = max(0, 100 - miss_info["total_missing_pct"]) / 100

        # Uniqueness: fraction of non-duplicate rows
        uniqueness = max(0, 100 - dup_info["duplicate_pct"]) / 100

        # Consistency: fraction of columns with known (non-unknown) types
        total_cols   = max(len(col_info), 1)
        known_types  = sum(1 for v in col_info.values() if v["col_type"] != "unknown")
        consistency  = known_types / total_cols

        # Cardinality: penalise high-cardinality categoricals
        cat_cols = [c for c, v in col_info.items() if v["col_type"] == "categorical"]
        if cat_cols:
            bad_card = sum(
                1 for c in cat_cols
                if col_info[c]["n_unique"] > self.MAX_CARDINALITY
            )
            cardinality = 1 - (bad_card / len(cat_cols))
        else:
            cardinality = 1.0

        # Balance: check if any target candidate is reasonably balanced
        target_candidates = self.report.get("target_suggestions", [])
        balance = 0.7   # default neutral
        if target_candidates:
            top_target = target_candidates[0]["column"]
            vc = self.df[top_target].value_counts(normalize=True)
            if len(vc) == 2:
                minority = float(vc.min())
                balance  = min(minority * 5, 1.0)   # 0.2 = perfectly balanced → 1.0

        weights  = dict(completeness=0.35, uniqueness=0.20,
                        consistency=0.20, cardinality=0.15, balance=0.10)
        scores   = dict(completeness=completeness, uniqueness=uniqueness,
                        consistency=consistency, cardinality=cardinality, balance=balance)
        dq_score = sum(weights[k] * scores[k] * 100 for k in weights)
        return round(dq_score, 1)

    # ─── Helper: Get Typed Column Lists ──────────────────────────────────────
    def get_columns_by_type(self, col_type: str) -> List[str]:
        """Return columns of a specific type from the analysis report."""
        return [
            col for col, info in self.report.get("columns", {}).items()
            if info.get("col_type") == col_type
        ]

    # ─── Helper: Describe for UI ──────────────────────────────────────────────
    def get_column_summary_df(self) -> pd.DataFrame:
        """Return a DataFrame summarising all column analysis for display."""
        rows = []
        for col, info in self.report.get("columns", {}).items():
            rows.append({
                "Column":      col,
                "Type":        info.get("col_type", "unknown"),
                "Data Type":   info.get("dtype", ""),
                "Unique":      info.get("n_unique", 0),
                "Missing":     info.get("n_missing", 0),
                "Missing %":   info.get("pct_missing", 0),
            })
        return pd.DataFrame(rows)
