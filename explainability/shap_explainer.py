"""
explainability/shap_explainer.py
SHAP-based explainability engine for the ChurnIQ platform.
Generates global and per-customer explanations.
"""

from __future__ import annotations

import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure as MplFigure
import numpy as np
import numpy.typing as npt
import pandas as pd
from typing import Any, TYPE_CHECKING

warnings.filterwarnings("ignore")

# Avoid importing shap at module level — it is heavy and optional
if TYPE_CHECKING:
    import shap as shap_module  # noqa: F401 – for type hints only


class SHAPExplainer:
    """
    Wraps SHAP TreeExplainer (for tree models) or KernelExplainer (for others).
    Provides global beeswarm/bar plots and per-customer waterfall charts.
    """

    model:         Any
    X_train:       pd.DataFrame
    feature_names: list[str]
    explainer:     Any | None
    shap_values:   npt.NDArray[np.floating[Any]] | None
    _fitted:       bool

    def __init__(
        self,
        model: Any,
        X_train: pd.DataFrame,
        feature_names: list[str] | None = None,
    ) -> None:
        self.model         = model
        self.X_train       = X_train
        self.feature_names = feature_names if feature_names is not None else list(X_train.columns)
        self.explainer     = None
        self.shap_values   = None
        self._fitted       = False

    # ─── Fit Explainer ────────────────────────────────────────────────────────
    def fit(self) -> bool:
        """Create and cache the SHAP explainer. Returns True on success."""
        try:
            import shap  # type: ignore[import-untyped]

            # Prefer TreeExplainer (faster) for tree-based models
            if hasattr(self.model, "feature_importances_"):
                self.explainer = shap.TreeExplainer(self.model)
            else:
                # Try LinearExplainer for logistic/linear regression
                try:
                    import sklearn.linear_model as lm  # type: ignore[import-untyped]
                    if isinstance(self.model, lm.LogisticRegression):
                        self.explainer = shap.LinearExplainer(
                            self.model,
                            self.X_train,
                            feature_perturbation="interventional",
                        )
                    else:
                        raise ValueError("Not a supported linear model")
                except Exception:
                    # Universal fallback: KernelExplainer — requires predict_proba
                    if hasattr(self.model, "predict_proba"):
                        bg = shap.sample(self.X_train, min(100, len(self.X_train)))
                        self.explainer = shap.KernelExplainer(
                            self.model.predict_proba, bg  # type: ignore[arg-type]
                        )
                    else:
                        # Last resort: use predict for regression-style models
                        bg = shap.sample(self.X_train, min(100, len(self.X_train)))
                        self.explainer = shap.KernelExplainer(
                            self.model.predict, bg  # type: ignore[arg-type]
                        )

            if self.explainer is None:
                return False

            # Pre-compute SHAP values on a sample for global plots
            sample: pd.DataFrame = self.X_train.iloc[: min(300, len(self.X_train))]
            raw: Any = self.explainer.shap_values(sample)

            # Normalise: binary classifiers return a list [class0, class1]
            if isinstance(raw, list):
                self.shap_values = np.array(raw[1])
            else:
                self.shap_values = np.array(raw)

            self._fitted = True
            return True

        except Exception as e:
            print(f"[SHAPExplainer] fit failed: {e}")
            return False

    # ─── Global Feature Importance ────────────────────────────────────────────
    def get_mean_abs_shap(self) -> tuple[list[str], list[float]]:
        """Return (feature_names, mean_abs_shap_values) sorted descending."""
        if not self._fitted or self.shap_values is None:
            return [], []
        mean_abs: npt.NDArray[np.floating[Any]] = np.abs(self.shap_values).mean(axis=0)
        idx      = np.argsort(mean_abs)[::-1]
        features = [self.feature_names[int(i)] for i in idx]
        values   = [float(mean_abs[int(i)])    for i in idx]
        return features, values

    # ─── Per-Row SHAP Values ──────────────────────────────────────────────────
    def explain_single_row(self, X_row: pd.DataFrame) -> dict[str, Any]:
        """
        Compute SHAP values for a single row.
        Returns a dict suitable for building a contribution table.
        """
        if not self._fitted or self.explainer is None:
            raise RuntimeError("Explainer not fitted. Call fit() first.")

        raw: Any = self.explainer.shap_values(X_row)
        if isinstance(raw, list):
            values: Any = raw[1][0]
        else:
            values = raw[0]

        contributions: list[dict[str, Any]] = []
        for feat, val, shap_v in zip(self.feature_names, X_row.iloc[0].values, values):
            contributions.append({
                "Feature":    feat,
                "Value":      round(float(val),    4),
                "SHAP Value": round(float(shap_v), 4),
                "Direction":  "↑ Increases Churn" if float(shap_v) > 0 else "↓ Decreases Churn",
                "abs_shap":   abs(float(shap_v)),
            })
        contributions.sort(key=lambda x: -x["abs_shap"])
        return {"contributions": contributions, "shap_values": values}

    # ─── Matplotlib Beeswarm (global) ─────────────────────────────────────────
    def plot_beeswarm(self, save_path: str | None = None, max_display: int = 15) -> MplFigure | None:
        """Generate and optionally save a SHAP beeswarm summary plot."""
        if not self._fitted or self.shap_values is None:
            return None
        try:
            import shap  # type: ignore[import-untyped]
            sample: pd.DataFrame = self.X_train.iloc[: min(300, len(self.X_train))]
            _ = plt.figure(figsize=(10, 7))
            plt.style.use("dark_background")
            shap.summary_plot(
                self.shap_values,
                sample,
                feature_names=self.feature_names,
                max_display=max_display,
                show=False,
            )
            plt.title("SHAP Beeswarm — Global Feature Impact", color="#c7d2fe", fontsize=13)
            plt.tight_layout()
            if save_path:
                plt.savefig(
                    save_path, dpi=150, bbox_inches="tight",
                    facecolor="#030712", edgecolor="none",
                )
            fig: MplFigure = plt.gcf()
            plt.close()
            return fig
        except Exception as e:
            print(f"[SHAPExplainer] beeswarm failed: {e}")
            return None

    # ─── Matplotlib Waterfall (single customer) ───────────────────────────────
    def plot_waterfall(self, X_row: pd.DataFrame, save_path: str | None = None) -> MplFigure | None:
        """Generate a SHAP waterfall chart for a single customer row."""
        if not self._fitted or self.explainer is None:
            return None
        try:
            import shap  # type: ignore[import-untyped]
            raw: Any = self.explainer.shap_values(X_row)
            if isinstance(raw, list):
                sv: Any = raw[1][0]
            else:
                sv = raw[0]

            # Safely extract expected_value (can be scalar, list, or ndarray)
            raw_ev: Any = self.explainer.expected_value
            if isinstance(raw_ev, (list, np.ndarray)):
                ev_arr: Any = raw_ev
                expected_value = float(ev_arr[1])
            else:
                expected_value = float(raw_ev)

            exp = shap.Explanation(
                values        = sv,
                base_values   = expected_value,
                data          = X_row.iloc[0].values,
                feature_names = self.feature_names,
            )
            _ = plt.figure(figsize=(10, 6))
            plt.style.use("dark_background")
            shap.waterfall_plot(exp, max_display=15, show=False)
            plt.tight_layout()
            if save_path:
                plt.savefig(
                    save_path, dpi=150, bbox_inches="tight",
                    facecolor="#030712", edgecolor="none",
                )
            fig: MplFigure = plt.gcf()
            plt.close()
            return fig
        except Exception as e:
            print(f"[SHAPExplainer] waterfall failed: {e}")
            return None

    # ─── Save to Disk ─────────────────────────────────────────────────────────
    def save(self, path: str) -> bool:
        """Persist the explainer object with joblib."""
        try:
            import joblib  # type: ignore[import-untyped]
            _ = joblib.dump(self, path)
            return True
        except Exception as e:
            print(f"[SHAPExplainer] save failed: {e}")
            return False

    @staticmethod
    def load(path: str) -> "SHAPExplainer | None":
        """Load a previously saved SHAPExplainer."""
        try:
            import joblib  # type: ignore[import-untyped]
            obj: SHAPExplainer = joblib.load(path)
            return obj
        except Exception:
            return None
