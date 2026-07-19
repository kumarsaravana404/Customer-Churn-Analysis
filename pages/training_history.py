"""
pages/training_history.py — Step 7: Training History
Versioned model registry with ability to switch the active production model.
"""

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from utils.styles import page_header, section_header


def render() -> None:
    page_header(
        "📊 Training History",
        "Version history of all trained models. Switch the production model at any time.",
    )

    history_path = Path("models") / "training_history.json"

    if not history_path.exists():
        _ = st.markdown("""
        <div class='glass' style='text-align:center;padding:50px'>
            <div style='font-size:3rem;margin-bottom:12px'>📭</div>
            <div style='font-size:1.2rem;font-weight:700;color:#c7d2fe;margin-bottom:8px'>
                No Training History Yet
            </div>
            <div style='color:#64748b;font-size:0.9rem'>
                Train your first model to see version history here.
            </div>
        </div>""", unsafe_allow_html=True)
        _proceed_button()
        return

    try:
        with open(history_path, "r", encoding="utf-8") as f:
            history: list[dict[str, Any]] = json.load(f)
    except Exception as e:
        st.error(f"❌ Could not read training history: {e}")
        _proceed_button()
        return

    if not history:
        st.info("No training runs recorded yet.")
        _proceed_button()
        return

    # ── Summary Stats ──────────────────────────────────────────────────────────
    section_header("📈 Training Run Statistics", "")
    n_runs     = len(history)
    prod_model = next((h for h in history if h.get("status") == "Production"), history[0])

    prod_acc   = prod_model.get("accuracy", "N/A")
    prod_auc   = prod_model.get("roc_auc",  "N/A")
    if isinstance(prod_acc, float): prod_acc = f"{prod_acc*100:.1f}%" if prod_acc <= 1 else f"{prod_acc:.1f}%"
    if isinstance(prod_auc, float): prod_auc = f"{prod_auc*100:.1f}%" if prod_auc <= 1 else f"{prod_auc:.1f}%"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _ = st.markdown(f"""
        <div class='kpi-card'>
            <div class='kpi-icon'>🏃</div>
            <div class='kpi-value'>{n_runs}</div>
            <div class='kpi-label'>Total Training Runs</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        _ = st.markdown(f"""
        <div class='kpi-card'>
            <div class='kpi-icon'>🏆</div>
            <div class='kpi-value'>{prod_model.get("champion", "N/A")[:12]}</div>
            <div class='kpi-label'>Current Champion</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        _ = st.markdown(f"""
        <div class='kpi-card'>
            <div class='kpi-icon'>🎯</div>
            <div class='kpi-value'>{prod_acc}</div>
            <div class='kpi-label'>Production Accuracy</div>
        </div>""", unsafe_allow_html=True)
    with c4:
        _ = st.markdown(f"""
        <div class='kpi-card'>
            <div class='kpi-icon'>📊</div>
            <div class='kpi-value'>{prod_auc}</div>
            <div class='kpi-label'>Production ROC-AUC</div>
        </div>""", unsafe_allow_html=True)

    _ = st.markdown("<hr>", unsafe_allow_html=True)

    # ── Training History Table ─────────────────────────────────────────────────
    section_header("🗂️ All Training Runs", "")

    rows = []
    for h in history:
        acc = h.get("accuracy", "N/A")
        auc = h.get("roc_auc", "N/A")
        f1  = h.get("f1_score", "N/A")
        if isinstance(acc, float): acc = f"{acc*100:.2f}%" if acc <= 1 else f"{acc:.2f}%"
        if isinstance(auc, float): auc = f"{auc*100:.2f}%" if auc <= 1 else f"{auc:.2f}%"
        if isinstance(f1, float):  f1  = f"{f1*100:.2f}%"  if f1 <= 1 else f"{f1:.2f}%"

        rows.append({
            "Version":       h.get("version", "N/A"),
            "Champion":      h.get("champion", "N/A"),
            "Accuracy":      acc,
            "ROC-AUC":       auc,
            "F1 Score":      f1,
            "Dataset":       h.get("dataset_name", "N/A"),
            "Training Rows": f"{h.get('training_rows', 0):,}",
            "Training Date": h.get("training_date", "N/A"),
            "Status":        h.get("status", "Archived"),
        })

    hist_df = pd.DataFrame(rows)
    st.dataframe(hist_df, use_container_width=True, height=300)

    # ── Model Cards ────────────────────────────────────────────────────────────
    section_header("🃏 Model Version Cards", "")
    for i, h in enumerate(history):
        is_prod = h.get("status") == "Production"
        badge   = "<span class='badge-production'>Production</span>" if is_prod else "<span class='badge-archived'>Archived</span>"
        acc     = h.get("accuracy", "N/A")
        auc     = h.get("roc_auc",  "N/A")
        if isinstance(acc, float): acc = f"{acc*100:.2f}%" if acc <= 1 else f"{acc:.2f}%"
        if isinstance(auc, float): auc = f"{auc*100:.2f}%" if auc <= 1 else f"{auc:.2f}%"

        _ = st.markdown(f"""
        <div class='model-card'>
            <div class='model-card-header'>
                <div class='model-card-name'>
                    {'🏆 ' if is_prod else ''}{h.get('champion', 'Unknown')} — {h.get('version', 'N/A')}
                </div>
                {badge}
            </div>
            <div class='model-meta-grid'>
                <div class='model-meta-item'>
                    <div class='model-meta-key'>Dataset</div>
                    <div class='model-meta-value'>{h.get('dataset_name', 'N/A')}</div>
                </div>
                <div class='model-meta-item'>
                    <div class='model-meta-key'>Accuracy</div>
                    <div class='model-meta-value'>{acc}</div>
                </div>
                <div class='model-meta-item'>
                    <div class='model-meta-key'>ROC-AUC</div>
                    <div class='model-meta-value'>{auc}</div>
                </div>
                <div class='model-meta-item'>
                    <div class='model-meta-key'>Rows Used</div>
                    <div class='model-meta-value'>{h.get('training_rows', 0):,}</div>
                </div>
                <div class='model-meta-item'>
                    <div class='model-meta-key'>Features</div>
                    <div class='model-meta-value'>{h.get('n_features', 0)}</div>
                </div>
                <div class='model-meta-item'>
                    <div class='model-meta-key'>Trained On</div>
                    <div class='model-meta-value'>{h.get('training_date', 'N/A')}</div>
                </div>
            </div>
        </div>""", unsafe_allow_html=True)

        # Set as Production button (only for archived)
        if not is_prod:
            btn_col, _ = st.columns([1, 5])
            with btn_col:
                if st.button(f"🚀 Set as Production", key=f"prod_{i}", use_container_width=True):
                    # Update statuses
                    for entry in history:
                        entry["status"] = "Archived"
                    history[i]["status"] = "Production"
                    with open(history_path, "w", encoding="utf-8") as f:
                        json.dump(history, f, indent=2)
                    st.success(f"✅ Model version {h.get('version')} is now Production!")
                    st.rerun()

    _proceed_button()


def _proceed_button() -> None:
    _ = st.markdown("<br>", unsafe_allow_html=True)
    col_btn, col_tip = st.columns([1, 3])
    with col_btn:
        if st.button("📄 Proceed to Reports →", type="primary", use_container_width=True):
            st.session_state["current_step"] = "reports"
            st.rerun()
    with col_tip:
        _ = st.markdown("""
        <div class='insight-box' style='margin-top:8px'>
            Next: Download CSV, Excel, and PDF reports of your analysis.
        </div>""", unsafe_allow_html=True)
