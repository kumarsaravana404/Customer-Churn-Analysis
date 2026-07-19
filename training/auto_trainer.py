"""
training/auto_trainer.py
AutoML training engine for the ChurnIQ platform.
Trains 5 algorithms, evaluates all, selects the champion by ROC-AUC,
and saves all artifacts with versioned metadata.
"""

from __future__ import annotations

import time
import json
import warnings
import importlib
from datetime import datetime
from pathlib import Path
from typing import Callable, Any, cast

import joblib  # type: ignore[import-untyped]
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve,
    confusion_matrix, precision_recall_curve,
)

warnings.filterwarnings("ignore")


class AutoMLTrainer:
    """
    Automated training system. Fits 5 algorithms on input data,
    evaluates using multiple metrics, selects champion, and persists results.
    """

    MODELS_CONFIG: dict[str, dict[str, Any]] = {
        "Logistic Regression": {
            "module": "sklearn.linear_model",
            "class": "LogisticRegression",
            "params": {"max_iter": 1000, "random_state": 42},
        },
        "Decision Tree": {
            "module": "sklearn.tree",
            "class": "DecisionTreeClassifier",
            "params": {"max_depth": 6, "random_state": 42},
        },
        "Random Forest": {
            "module": "sklearn.ensemble",
            "class": "RandomForestClassifier",
            "params": {"n_estimators": 100, "max_depth": 8, "random_state": 42},
        },
        "Gradient Boosting": {
            "module": "sklearn.ensemble",
            "class": "GradientBoostingClassifier",
            "params": {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 4, "random_state": 42},
        },
        "XGBoost": {
            "module": "xgboost",
            "class": "XGBClassifier",
            "params": {"n_estimators": 100, "max_depth": 4, "learning_rate": 0.1, "random_state": 42, "eval_metric": "logloss"},
        },
    }

    session_dir:    Path
    model_dir:      Path
    report_dir:     Path
    trained_models: dict[str, Any]
    results:        dict[str, dict[str, Any]]
    champion_name:  str
    champion_model: Any
    xgb_model:      Any

    def __init__(self, session_dir: str) -> None:
        self.session_dir  = Path(session_dir)
        self.model_dir    = self.session_dir / "models"
        self.report_dir   = self.session_dir / "reports"
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.report_dir.mkdir(parents=True, exist_ok=True)

        self.trained_models = {}
        self.results        = {}
        self.champion_name  = ""
        self.champion_model = None
        self.xgb_model      = None

    # ─── Main Train Method ────────────────────────────────────────────────────
    def train(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series,
        progress_callback: Callable[[str, float], None] | None = None,
    ) -> tuple[dict[str, dict[str, Any]], str]:
        """
        Train all models and evaluate them.
        Returns: (results dict, champion_model_name)
        """
        total     = len(self.MODELS_CONFIG)
        completed = 0

        for model_name, cfg in self.MODELS_CONFIG.items():
            # Load model class dynamically
            model = self._instantiate_model(cfg)
            if model is None:
                completed += 1
                continue

            if progress_callback:
                progress_callback(f"Training {model_name}…", float(completed) / total)

            # Fit and record training time
            t0 = time.time()
            model.fit(X_train, y_train)
            t_diff = time.time() - t0

            # Evaluate
            metrics = self._evaluate(model, X_test, y_test, model_name)
            metrics["training_time_sec"] = t_diff

            self.trained_models[model_name] = model
            self.results[model_name]        = metrics

            # Cache XGBoost model reference specifically for SHAP Explainer
            if model_name == "XGBoost":
                self.xgb_model = model

            completed += 1

        # Select champion by ROC-AUC
        valid = {k: v for k, v in self.results.items() if "error" not in v}
        if valid:
            self.champion_name  = max(valid, key=lambda k: cast(float, valid[k].get("ROC-AUC", 0.0)))
            self.champion_model = self.trained_models[self.champion_name]
        else:
            self.champion_name  = "None"
            self.champion_model = None

        if progress_callback:
            progress_callback(f"AutoML search finished. Champion: {self.champion_name}", 1.0)

        return self.results, self.champion_name

    # ─── Persist Artifacts ────────────────────────────────────────────────────
    def save_artifacts(
        self,
        preprocessor: Any,
        dataset_name: str,
        training_rows: int,
        n_features: int,
    ) -> dict[str, str]:
        """Save model binaries, parameters, metadata, and update run history."""
        paths: dict[str, str] = {}

        # Best Model
        if self.champion_model is not None:
            p = str(self.model_dir / "best_model.pkl")
            joblib.dump(self.champion_model, p)
            paths["best_model"] = p

        if self.xgb_model is not None:
            p = str(self.model_dir / "xgb_model.pkl")
            joblib.dump(self.xgb_model, p)
            paths["xgb_model"] = p
        elif self.champion_model is not None:
            p = str(self.model_dir / "xgb_model.pkl")
            joblib.dump(self.champion_model, p)
            paths["xgb_model"] = p

        # Preprocessor artifacts
        if preprocessor is not None:
            p = str(self.model_dir / "scaler.pkl");          joblib.dump(preprocessor.scaler,         p); paths["scaler"]         = p
            p = str(self.model_dir / "label_encoders.pkl");  joblib.dump(preprocessor.label_encoders, p); paths["label_encoders"] = p
            p = str(self.model_dir / "feature_names.pkl");   joblib.dump(preprocessor.feature_names,  p); paths["feature_names"]  = p
            prep_state = {
                "scaler":         preprocessor.scaler,
                "label_encoders": preprocessor.label_encoders,
                "feature_names":  preprocessor.feature_names,
                "excluded_cols":  preprocessor.excluded_cols,
                "target_col":     preprocessor.target_col,
                "_fitted":        preprocessor._fitted,
            }
            p = str(self.model_dir / "preprocessor.pkl")
            joblib.dump(prep_state, p)
            paths["preprocessor"] = p

        # Results JSON
        results_for_json: dict[str, Any] = {}
        for name, res in self.results.items():
            results_for_json[name] = {
                k: (v.tolist() if hasattr(v, "tolist") else v)
                for k, v in res.items()
            }

        # Metadata
        version  = f"v{len(list(Path('models').glob('**/best_model.pkl'))) + 1}.0"
        metadata = {
            "version":       version,
            "champion":      self.champion_name,
            "dataset_name":  dataset_name,
            "training_rows": training_rows,
            "n_features":    n_features,
            "training_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "results":       results_for_json,
        }

        # Write metadata
        meta_p = str(self.model_dir / "metadata.json")
        with open(meta_p, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        paths["metadata"] = meta_p

        # Update run history
        self._update_training_history(metadata)

        return paths

    # ─── Return DataFrame ─────────────────────────────────────────────────────
    def get_results_dataframe(self) -> pd.DataFrame:
        """Helper to build comparison table."""
        rows = []
        for name, metrics in self.results.items():
            rows.append({
                "Algorithm":      name,
                "Accuracy":       metrics.get("Accuracy", 0.0),
                "Precision":      metrics.get("Precision", 0.0),
                "Recall":         metrics.get("Recall", 0.0),
                "F1 Score":       metrics.get("F1 Score", 0.0),
                "ROC-AUC":        metrics.get("ROC-AUC", 0.0),
                "Train Time (s)": metrics.get("training_time_sec", 0.0),
            })
        df = pd.DataFrame(rows)
        return df.set_index("Algorithm")

    # ─── Internal: Instantiate Model ──────────────────────────────────────────
    def _instantiate_model(self, cfg: dict[str, Any]) -> Any:
        """Import and construct a model dynamically."""
        try:
            mod = importlib.import_module(cfg["module"])
            cls = getattr(mod, cfg["class"])
            return cls(**cfg["params"])
        except Exception as e:
            print(f"[AutoMLTrainer] Failed to instantiate {cfg['class']}: {e}")
            return None

    # ─── Internal: Evaluation ─────────────────────────────────────────────────
    def _evaluate(self, model: Any, X_test: pd.DataFrame, y_test: pd.Series, name: str) -> dict[str, Any]:
        """Evaluate a fitted model and return all metrics."""
        _ = name
        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        fpr, tpr, _              = roc_curve(y_test, y_proba)
        prec_vals, rec_vals, _   = precision_recall_curve(y_test, y_proba)
        cm                       = confusion_matrix(y_test, y_pred)

        return {
            "Accuracy":          round(float(accuracy_score(y_test, y_pred)),  4),
            "Precision":         round(float(precision_score(y_test, y_pred, zero_division=cast(Any, 0))), 4),
            "Recall":            round(float(recall_score(y_test, y_pred,     zero_division=cast(Any, 0))), 4),
            "F1 Score":          round(float(f1_score(y_test, y_pred,         zero_division=cast(Any, 0))), 4),
            "ROC-AUC":           round(float(roc_auc_score(y_test, y_proba)), 4),
            "Confusion Matrix":  cm.tolist(),
            "ROC Curve": {
                "fpr": fpr.tolist(),
                "tpr": tpr.tolist(),
            },
            "PR Curve": {
                "precision": prec_vals.tolist(),
                "recall":    rec_vals.tolist(),
            },
        }

    # ─── Internal: Training History ───────────────────────────────────────────
    def _update_training_history(self, metadata: dict[str, Any]) -> None:
        """Append this training run to a global training_history.json file."""
        history_path = Path("models") / "training_history.json"
        history_path.parent.mkdir(parents=True, exist_ok=True)

        history: list[dict[str, Any]] = []
        if history_path.exists():
            try:
                with open(history_path, "r", encoding="utf-8") as f:
                    history = json.load(f)
            except Exception:
                history = []

        entry = {
            "version":       metadata["version"],
            "champion":      metadata["champion"],
            "training_date": metadata["training_date"],
            "dataset_name":  metadata["dataset_name"],
            "training_rows": metadata["training_rows"],
            "n_features":    metadata["n_features"],
            "accuracy":      metadata["results"].get(metadata["champion"], {}).get("Accuracy",  "N/A"),
            "roc_auc":       metadata["results"].get(metadata["champion"], {}).get("ROC-AUC",   "N/A"),
            "f1_score":      metadata["results"].get(metadata["champion"], {}).get("F1 Score",  "N/A"),
            "session_dir":   str(self.session_dir),
            "status":        "Production",
        }
        # Archive previous production runs
        for old in history:
            old["status"] = "Archived"

        history.insert(0, entry)
        history = history[:20]  # keep last 20

        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
