"""
pages/model_library.py — Step 3: Model Studio (Choice Page)
Presents two cards: Train New Model vs Model Library (existing models).
"""

import json
import os
from pathlib import Path
from typing import Any

import streamlit as st

from utils.styles import page_header, section_header
import config


def render() -> None:
    page_header(
        "🧪 Model Studio",
        "Choose how to power your churn predictions — train a fresh AutoML model or deploy an existing one.",
    )

    if not st.session_state.get("step_analysis"):
        st.warning("⚠️ Please complete the AI Dataset Analysis step first.")
        if st.button("← Back to Analysis"):
            st.session_state["current_step"] = "analysis"
            st.rerun()
        return

    # ── Two Choice Cards ──────────────────────────────────────────────────────
    _ = st.markdown("<br>", unsafe_allow_html=True)
    card_l, card_sep, card_r = st.columns([5, 1, 5])

    with card_l:
        _ = st.markdown("""
        <div class='choice-card'>
            <div class='choice-card-icon'>🏋️</div>
            <div class='choice-card-title'>Train New Model</div>
            <div class='choice-card-desc'>
                Use your uploaded historical dataset to automatically train, evaluate,
                and compare 5 ML algorithms. The best-performing model becomes the
                Champion and is saved for predictions.
            </div>
            <br>
            <div style='display:flex;flex-wrap:wrap;gap:6px;justify-content:center'>
                <span class='tag-chip'>Logistic Regression</span>
                <span class='tag-chip'>Decision Tree</span>
                <span class='tag-chip'>Random Forest</span>
                <span class='tag-chip'>Gradient Boosting</span>
                <span class='tag-chip'>XGBoost</span>
            </div>
        </div>""", unsafe_allow_html=True)
        _ = st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🏋️ Train New Model", type="primary", use_container_width=True, key="btn_train"):
            st.session_state["current_step"]   = "train"
            st.session_state["model_source"]   = "new"
            st.rerun()

    with card_sep:
        _ = st.markdown("""
        <div style='display:flex;align-items:center;justify-content:center;height:280px;
                    color:#4b5563;font-size:1.2rem;font-weight:700'>OR</div>
        """, unsafe_allow_html=True)

    with card_r:
        _ = st.markdown("""
        <div class='choice-card'>
            <div class='choice-card-icon'>📦</div>
            <div class='choice-card-title'>Model Library</div>
            <div class='choice-card-desc'>
                Deploy a previously trained model from your library. Instantly generate
                predictions without re-training. The pre-built Telco model is always
                available for Telco-format datasets.
            </div>
            <br>
            <div style='display:flex;flex-wrap:wrap;gap:6px;justify-content:center'>
                <span class='tag-chip tag-chip-green'>Production Ready</span>
                <span class='tag-chip'>Versioned Models</span>
                <span class='tag-chip'>Zero Training Time</span>
            </div>
        </div>""", unsafe_allow_html=True)
        _ = st.markdown("<br>", unsafe_allow_html=True)
        if st.button("📦 Browse Model Library", use_container_width=True, key="btn_library"):
            st.session_state["current_step"] = "model_library"
            st.rerun()

    # ── Model Library Preview ────────────────────────────────────────────────
    _ = st.markdown("<hr>", unsafe_allow_html=True)
    section_header("📚 Available Models", "")
    _render_model_cards()


def _render_model_cards() -> None:
    """Render all available model cards (legacy + custom trained)."""
    models = _get_all_models()
    if not models:
        st.info("No models available yet. Train your first model above.")
        return

    for m in models:
        _model_card_html(m)


def _model_card_html(m: dict[str, Any]) -> None:
    """Render a single model card."""
    status      = m.get("status", "Archived")
    badge_class = "badge-production" if status == "Production" else "badge-archived"
    acc_str     = f"{m.get('accuracy', 'N/A')}"
    auc_str     = f"{m.get('roc_auc', 'N/A')}"
    if isinstance(m.get("accuracy"), float):
        acc_str = f"{m['accuracy']*100:.1f}%" if m["accuracy"] <= 1 else f"{m['accuracy']:.1f}%"
    if isinstance(m.get("roc_auc"), float):
        auc_str = f"{m['roc_auc']*100:.1f}%" if m["roc_auc"] <= 1 else f"{m['roc_auc']:.1f}%"

    card_html = f"""
    <div class='model-card'>
        <div class='model-card-header'>
            <div class='model-card-name'>🤖 {m.get('name', 'Unknown Model')}</div>
            <span class='{badge_class}'>{status}</span>
        </div>
        <div class='model-meta-grid'>
            <div class='model-meta-item'>
                <div class='model-meta-key'>Version</div>
                <div class='model-meta-value'>{m.get('version', 'v1.0')}</div>
            </div>
            <div class='model-meta-item'>
                <div class='model-meta-key'>Algorithm</div>
                <div class='model-meta-value'>{m.get('algorithm', m.get('champion', 'N/A'))}</div>
            </div>
            <div class='model-meta-item'>
                <div class='model-meta-key'>Accuracy</div>
                <div class='model-meta-value'>{acc_str}</div>
            </div>
            <div class='model-meta-item'>
                <div class='model-meta-key'>ROC-AUC</div>
                <div class='model-meta-value'>{auc_str}</div>
            </div>
            <div class='model-meta-item'>
                <div class='model-meta-key'>Dataset</div>
                <div class='model-meta-value'>{m.get('dataset', m.get('dataset_name', 'N/A'))}</div>
            </div>
            <div class='model-meta-item'>
                <div class='model-meta-key'>Training Date</div>
                <div class='model-meta-value'>{m.get('training_date', 'N/A')}</div>
            </div>
        </div>
        <div style='font-size:0.82rem;color:#64748b;margin-bottom:12px'>
            {m.get('description', '')}
        </div>
    </div>"""
    _ = st.markdown(card_html, unsafe_allow_html=True)

    btn_col, _ = st.columns([1, 4])
    with btn_col:
        if st.button(f"Use This Model", key=f"use_{m.get('id','x')}", use_container_width=True):
            st.session_state["model_source"]    = "library"
            st.session_state["selected_model"]  = m
            st.session_state["model_dir"]       = m.get("model_dir", "models")
            st.session_state["step_model_done"] = True
            st.session_state["current_step"]    = "prediction"
            st.rerun()


def _get_all_models() -> list[dict[str, Any]]:
    """Gather all available models: legacy Telco + training history."""
    models: list[dict[str, Any]] = []

    # 1. Legacy Telco model (always present if .pkl files exist)
    required = ["models/best_model.pkl", "models/scaler.pkl", "models/feature_names.pkl"]
    if all(os.path.exists(p) for p in required):
        meta = config.LEGACY_MODEL_META.copy()
        meta["model_dir"]    = "models"
        meta["id"]           = "telco-v1"
        meta["name"]         = meta.get("name", "Telco Customer Churn Model")
        models.append(meta)

    # 2. Company-trained models from training history
    history_path = Path("models") / "training_history.json"
    if history_path.exists():
        try:
            with open(history_path, "r", encoding="utf-8") as f:
                history = json.load(f)
            for i, entry in enumerate(history[:10]):
                session_dir = entry.get("session_dir", "")
                model_path  = Path(session_dir) / "models" / "best_model.pkl"
                if session_dir and model_path.exists():
                    entry["id"]        = f"custom-{i}"
                    entry["model_dir"] = str(Path(session_dir) / "models")
                    entry["name"]      = f"Custom Model — {entry.get('dataset_name', 'Unknown')}"
                    entry["version"]   = entry.get("version", "v1.0")
                    models.append(entry)
        except Exception:
            pass

    return models
