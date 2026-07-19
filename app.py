"""
app.py — ChurnIQ AI Customer Analytics Platform
Root Streamlit entry-point. Provides the wizard shell, sidebar navigation,
and routes to individual page modules.

Launch: python -m streamlit run app.py
"""

import sys
import os
import streamlit as st

# ── Make project root importable ─────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── Page Config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title   = "ChurnIQ — AI Customer Analytics Platform",
    page_icon    = "🔮",
    layout       = "wide",
    initial_sidebar_state = "expanded",
)

# ── CSS Injection ─────────────────────────────────────────────────────────────
from utils.styles import inject_css
inject_css()

# ── Session State Defaults ─────────────────────────────────────────────────────
if "current_step" not in st.session_state:
    st.session_state["current_step"] = "upload"

# ── Completed Step Set ────────────────────────────────────────────────────────
def _is_step_done(step_id: str) -> bool:
    """Check if a wizard step has been completed."""
    step_flags = {
        "upload":       "step_upload",
        "analysis":     "step_analysis",
        "model_studio": "step_model_done",
        "train":        "step_model_done",
        "model_library":"step_model_done",
        "prediction":   "step_prediction",
        "explainability": "step_explainability",
        "insights":     "step_insights",
        "history":      "step_insights",
        "reports":      "step_insights",
    }
    flag = step_flags.get(step_id)
    return bool(flag and st.session_state.get(flag))

# ── Wizard Step Definitions ────────────────────────────────────────────────────
STEPS = [
    {"id": "upload",        "label": "Upload Dataset",      "icon": "📂", "num": 1},
    {"id": "analysis",      "label": "AI Dataset Analysis", "icon": "🤖", "num": 2},
    {"id": "model_studio",  "label": "Model Studio",        "icon": "🧪", "num": 3},
    {"id": "prediction",    "label": "Prediction",          "icon": "🔮", "num": 4},
    {"id": "explainability","label": "Explainable AI",      "icon": "🧠", "num": 5},
    {"id": "insights",      "label": "Business Insights",   "icon": "💡", "num": 6},
    {"id": "history",       "label": "Training History",    "icon": "📊", "num": 7},
    {"id": "reports",       "label": "Reports",             "icon": "📄", "num": 8},
]

# ── Current Step Resolution ───────────────────────────────────────────────────
# When model_studio branches to train or model_library, normalize display
def _display_step_id() -> str:
    s = st.session_state.get("current_step", "upload")
    if s in ("train", "model_library"):
        return "model_studio"
    return s

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    # Brand
    st.markdown("""
    <div style='text-align:center;padding:20px 0 16px'>
        <div style='font-size:2.6rem;text-shadow:0 4px 12px rgba(99,102,241,0.5)'>🔮</div>
        <div class='brand-logo'>ChurnIQ</div>
        <div class='brand-tagline'>AI Customer Analytics Platform</div>
    </div>
    <hr style='border-color:rgba(99,102,241,0.2);margin:0 0 12px'>
    """, unsafe_allow_html=True)

    # Step progress tracker
    current_sid   = st.session_state.get("current_step", "upload")
    display_sid   = _display_step_id()
    current_nums  = {s["id"]: s["num"] for s in STEPS}
    current_num   = current_nums.get(display_sid, 1)

    for step in STEPS:
        is_active = step["id"] == display_sid
        is_done   = _is_step_done(step["id"]) and not is_active
        is_locked = (step["num"] > current_num + 1) and not _is_step_done(step["id"])

        if is_active:
            icon_class  = "step-icon-active"
            item_class  = "step-item step-item-active"
            label_class = "step-label"
            status_icon = step["icon"]
        elif is_done:
            icon_class  = "step-icon-done"
            item_class  = "step-item step-item-done"
            label_class = "step-label"
            status_icon = "✅"
        else:
            icon_class  = "step-icon-locked"
            item_class  = "step-item step-item-locked"
            label_class = "step-label step-label-locked"
            status_icon = step["icon"]

        st.markdown(f"""
        <div class='{item_class}'>
            <div class='step-icon {icon_class}'>{status_icon}</div>
            <div>
                <div class='{label_class}'>{step["label"]}</div>
                <div class='step-num'>Step {step["num"]}</div>
            </div>
        </div>""", unsafe_allow_html=True)

        # Make completed and current steps clickable via buttons
        if not is_locked and not is_active and is_done:
            nav_key = f"nav_{step['id']}"
            if st.button(f"Go to {step['label']}", key=nav_key, use_container_width=True):
                st.session_state["current_step"] = step["id"]
                st.rerun()

    st.markdown("<hr style='border-color:rgba(99,102,241,0.15);margin:14px 0'>", unsafe_allow_html=True)

    # Legacy mode link
    st.markdown("""
    <div style='padding:8px 4px'>
        <div style='font-size:0.72rem;color:#6b7280;text-transform:uppercase;letter-spacing:0.05em;margin-bottom:8px'>
            Legacy Mode
        </div>
    </div>""", unsafe_allow_html=True)
    if st.button("🏛️ Open Legacy Dashboard", use_container_width=True, help="Launch the original Telco churn dashboard"):
        st.info("Run `python -m streamlit run app/streamlit_app.py --server.port 8502` in a terminal to open the legacy dashboard.")

    # Platform info footer
    from config import PLATFORM_VERSION
    st.markdown(f"""
    <div style='position:fixed;bottom:16px;left:0;width:100%;padding:0 16px;box-sizing:border-box'>
        <div style='font-size:0.7rem;color:#374151;text-align:center'>
            ChurnIQ v{PLATFORM_VERSION} &nbsp;•&nbsp; AI-Powered
        </div>
    </div>""", unsafe_allow_html=True)

# ── Top Progress Bar ───────────────────────────────────────────────────────────
pct = min(int((current_num - 1) / (len(STEPS) - 1) * 100), 100)
st.markdown(f"""
<div style='margin:-1rem -1rem 1.5rem -1rem;padding:0'>
    <div style='height:3px;background:rgba(255,255,255,0.05)'>
        <div style='height:3px;width:{pct}%;background:linear-gradient(90deg,#6366f1,#a855f7);
                    border-radius:0 2px 2px 0;transition:width 0.6s ease'></div>
    </div>
</div>""", unsafe_allow_html=True)

# ── Page Router ───────────────────────────────────────────────────────────────
current = st.session_state.get("current_step", "upload")

if current == "upload":
    from pages import upload
    upload.render()

elif current == "analysis":
    from pages import analysis
    analysis.render()

elif current in ("model_studio", "model_library"):
    from pages import model_library
    model_library.render()

elif current == "train":
    from pages import train
    train.render()

elif current == "prediction":
    from pages import prediction
    prediction.render()

elif current == "explainability":
    from pages import explainability
    explainability.render()

elif current == "insights":
    from pages import business_insights
    business_insights.render()

elif current == "history":
    from pages import training_history
    training_history.render()

elif current == "reports":
    from pages import reports
    reports.render()

else:
    st.error(f"Unknown page: {current}")
    if st.button("← Back to Start"):
        st.session_state["current_step"] = "upload"
        st.rerun()
