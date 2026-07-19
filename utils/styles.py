"""utils/styles.py — Premium CSS design system for the ChurnIQ platform."""

GLOBAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Reset & Base ──────────────────────────────────────────────────── */
html, body, [class*="css"] {
    font-family: 'Outfit', sans-serif !important;
    color: #e2e8f0;
}

.main {
    background-color: #030712;
    background-image:
        radial-gradient(ellipse at 0% 0%,   rgba(99,102,241,0.13) 0px, transparent 55%),
        radial-gradient(ellipse at 100% 0%,  rgba(168,85,247,0.08) 0px, transparent 50%),
        radial-gradient(ellipse at 100% 100%, rgba(59,130,246,0.06) 0px, transparent 50%);
    min-height: 100vh;
}

/* ── Sidebar Overrides ─────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: rgba(9, 14, 28, 0.97) !important;
    border-right: 1px solid rgba(99,102,241,0.18) !important;
}
section[data-testid="stSidebar"] > div { padding-top: 0 !important; }

/* ── Glassmorphism Containers ──────────────────────────────────────── */
.glass {
    background: rgba(17, 24, 39, 0.60);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 20px;
    padding: 28px;
    margin-bottom: 20px;
    box-shadow: 0 8px 40px 0 rgba(0,0,0,0.45), inset 0 1px 0 rgba(255,255,255,0.06);
    transition: box-shadow 0.3s ease, border-color 0.3s ease;
}
.glass:hover {
    border-color: rgba(99,102,241,0.22);
    box-shadow: 0 12px 50px 0 rgba(0,0,0,0.5), inset 0 1px 0 rgba(255,255,255,0.08);
}
.glass-sm {
    background: rgba(17,24,39,0.55);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 14px;
    padding: 18px 20px;
    margin-bottom: 14px;
}

/* ── Page Title ────────────────────────────────────────────────────── */
.page-title {
    font-size: 2.2rem;
    font-weight: 800;
    line-height: 1.15;
    background: linear-gradient(135deg, #c7d2fe 0%, #a5b4fc 40%, #c084fc 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 6px 0;
    letter-spacing: -0.02em;
}
.page-subtitle {
    font-size: 1rem;
    color: #64748b;
    margin-bottom: 28px;
    font-weight: 400;
}

/* ── Section Header ────────────────────────────────────────────────── */
.section-header {
    font-size: 1.1rem;
    font-weight: 700;
    color: #f1f5f9;
    border-left: 4px solid #6366f1;
    padding-left: 12px;
    margin: 24px 0 14px 0;
    display: flex;
    align-items: center;
    gap: 8px;
}

/* ── KPI Cards ─────────────────────────────────────────────────────── */
.kpi-card {
    background: rgba(17,24,39,0.70);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 18px;
    padding: 22px 18px 18px;
    text-align: center;
    transition: all 0.35s cubic-bezier(0.4,0,0.2,1);
    position: relative;
    overflow: hidden;
    margin-bottom: 8px;
}
.kpi-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #6366f1, #a855f7);
    border-radius: 18px 18px 0 0;
    opacity: 0;
    transition: opacity 0.3s ease;
}
.kpi-card:hover {
    transform: translateY(-5px);
    border-color: rgba(99,102,241,0.35);
    box-shadow: 0 14px 35px 0 rgba(99,102,241,0.2);
}
.kpi-card:hover::before { opacity: 1; }

.kpi-icon   { font-size: 1.6rem; margin-bottom: 6px; }
.kpi-value  {
    font-size: 2rem;
    font-weight: 800;
    background: linear-gradient(90deg, #818cf8, #c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1.1;
}
.kpi-value-red {
    font-size: 2rem; font-weight: 800;
    background: linear-gradient(90deg, #f87171, #ef4444);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.kpi-value-green {
    font-size: 2rem; font-weight: 800;
    background: linear-gradient(90deg, #34d399, #10b981);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.kpi-value-amber {
    font-size: 2rem; font-weight: 800;
    background: linear-gradient(90deg, #fbbf24, #f59e0b);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.kpi-label {
    font-size: 0.72rem;
    color: #9ca3af;
    margin-top: 5px;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    font-weight: 500;
}
.kpi-sub {
    font-size: 0.78rem;
    color: #6b7280;
    margin-top: 3px;
}

/* ── Gradient Cards (for Model Studio choice, etc.) ────────────────── */
.choice-card {
    background: linear-gradient(145deg, rgba(17,24,39,0.85) 0%, rgba(30,41,59,0.85) 100%);
    border: 2px solid rgba(255,255,255,0.07);
    border-radius: 24px;
    padding: 36px 30px;
    text-align: center;
    cursor: pointer;
    transition: all 0.4s cubic-bezier(0.4,0,0.2,1);
    position: relative;
    overflow: hidden;
}
.choice-card::after {
    content: '';
    position: absolute;
    inset: 0;
    background: linear-gradient(135deg, rgba(99,102,241,0.08) 0%, rgba(168,85,247,0.08) 100%);
    opacity: 0;
    transition: opacity 0.3s ease;
}
.choice-card:hover {
    border-color: #6366f1;
    transform: translateY(-6px);
    box-shadow: 0 20px 50px rgba(99,102,241,0.25);
}
.choice-card:hover::after { opacity: 1; }
.choice-card-icon { font-size: 3.5rem; margin-bottom: 14px; }
.choice-card-title {
    font-size: 1.4rem; font-weight: 700; color: #f1f5f9;
    margin-bottom: 8px;
}
.choice-card-desc { font-size: 0.88rem; color: #9ca3af; line-height: 1.5; }

/* ── Model Library Card ────────────────────────────────────────────── */
.model-card {
    background: rgba(17,24,39,0.75);
    border: 1px solid rgba(99,102,241,0.2);
    border-radius: 18px;
    padding: 24px;
    margin-bottom: 16px;
    transition: all 0.3s ease;
    position: relative;
}
.model-card:hover {
    border-color: rgba(99,102,241,0.5);
    box-shadow: 0 10px 30px rgba(99,102,241,0.15);
}
.model-card-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    margin-bottom: 14px;
}
.model-card-name { font-size: 1.15rem; font-weight: 700; color: #f1f5f9; }
.badge-production {
    background: linear-gradient(90deg, #059669, #10b981);
    color: white;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 4px 12px;
    border-radius: 20px;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}
.badge-archived {
    background: rgba(107,114,128,0.3);
    color: #9ca3af;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 4px 12px;
    border-radius: 20px;
    letter-spacing: 0.04em;
}
.model-meta-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin-bottom: 16px;
}
.model-meta-item { }
.model-meta-key   { font-size: 0.7rem; color: #6b7280; text-transform: uppercase; letter-spacing: 0.05em; }
.model-meta-value { font-size: 0.9rem; font-weight: 600; color: #c7d2fe; margin-top: 2px; }

/* ── Step Wizard Sidebar ───────────────────────────────────────────── */
.step-item {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 10px 14px;
    border-radius: 12px;
    margin-bottom: 4px;
    cursor: default;
    transition: all 0.25s ease;
}
.step-item-active {
    background: linear-gradient(135deg, rgba(99,102,241,0.2), rgba(168,85,247,0.15));
    border: 1px solid rgba(99,102,241,0.35);
}
.step-item-done {
    background: rgba(16,185,129,0.07);
    border: 1px solid rgba(16,185,129,0.15);
}
.step-item-locked {
    opacity: 0.4;
}
.step-icon {
    font-size: 1.1rem;
    width: 32px;
    height: 32px;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 8px;
    flex-shrink: 0;
}
.step-icon-active  { background: linear-gradient(135deg, #6366f1, #a855f7); }
.step-icon-done    { background: rgba(16,185,129,0.2); }
.step-icon-locked  { background: rgba(255,255,255,0.05); }
.step-label { font-size: 0.82rem; font-weight: 600; color: #e2e8f0; }
.step-label-locked { color: #6b7280; }
.step-num { font-size: 0.68rem; color: #6b7280; margin-top: 1px; }

/* ── Alert / Status Boxes ──────────────────────────────────────────── */
.alert-high {
    background: rgba(239,68,68,0.1);
    border: 1px solid rgba(239,68,68,0.3);
    border-radius: 14px;
    padding: 18px 20px;
    color: #fca5a5;
}
.alert-medium {
    background: rgba(245,158,11,0.1);
    border: 1px solid rgba(245,158,11,0.3);
    border-radius: 14px;
    padding: 18px 20px;
    color: #fde68a;
}
.alert-low {
    background: rgba(16,185,129,0.1);
    border: 1px solid rgba(16,185,129,0.3);
    border-radius: 14px;
    padding: 18px 20px;
    color: #6ee7b7;
}
.alert-info {
    background: rgba(99,102,241,0.1);
    border: 1px solid rgba(99,102,241,0.3);
    border-radius: 14px;
    padding: 18px 20px;
    color: #c7d2fe;
}

/* ── Insight / Rec Boxes ───────────────────────────────────────────── */
.insight-box {
    background: rgba(99,102,241,0.07);
    border-left: 4px solid #6366f1;
    padding: 12px 16px;
    border-radius: 0 12px 12px 0;
    margin: 6px 0;
    color: #c7d2fe;
    font-size: 0.88rem;
    line-height: 1.5;
}
.rec-box {
    background: rgba(16,185,129,0.07);
    border-left: 4px solid #10b981;
    padding: 12px 16px;
    border-radius: 0 12px 12px 0;
    margin: 6px 0;
    color: #a7f3d0;
    font-size: 0.88rem;
    line-height: 1.5;
}
.warning-box {
    background: rgba(245,158,11,0.07);
    border-left: 4px solid #f59e0b;
    padding: 12px 16px;
    border-radius: 0 12px 12px 0;
    margin: 6px 0;
    color: #fde68a;
    font-size: 0.88rem;
}

/* ── Data Quality Score ────────────────────────────────────────────── */
.dq-score-card {
    background: linear-gradient(135deg, rgba(17,24,39,0.9), rgba(30,41,59,0.9));
    border: 2px solid rgba(99,102,241,0.3);
    border-radius: 20px;
    padding: 28px;
    text-align: center;
}
.dq-score-value {
    font-size: 4rem;
    font-weight: 900;
    background: linear-gradient(90deg, #818cf8, #c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1;
}
.dq-score-label { font-size: 1rem; color: #9ca3af; margin-top: 6px; font-weight: 500; }

/* ── Champion Model Banner ─────────────────────────────────────────── */
.champion-banner {
    background: linear-gradient(135deg, rgba(99,102,241,0.15), rgba(168,85,247,0.15));
    border: 2px solid rgba(99,102,241,0.4);
    border-radius: 20px;
    padding: 24px 30px;
    display: flex;
    align-items: center;
    gap: 20px;
    margin-bottom: 20px;
}
.champion-trophy { font-size: 3rem; }
.champion-name   { font-size: 1.4rem; font-weight: 800; color: #c7d2fe; }
.champion-sub    { font-size: 0.85rem; color: #818cf8; margin-top: 4px; }

/* ── Upload Drop Zone ─────────────────────────────────────────────── */
.upload-zone {
    border: 2px dashed rgba(99,102,241,0.4);
    border-radius: 20px;
    padding: 50px 30px;
    text-align: center;
    background: rgba(99,102,241,0.04);
    transition: all 0.3s ease;
    cursor: pointer;
}
.upload-zone:hover {
    border-color: #6366f1;
    background: rgba(99,102,241,0.08);
}

/* ── Tag Chips ─────────────────────────────────────────────────────── */
.tag-chip {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    background: rgba(99,102,241,0.15);
    border: 1px solid rgba(99,102,241,0.3);
    color: #c7d2fe;
    font-size: 0.75rem;
    font-weight: 600;
    padding: 4px 12px;
    border-radius: 20px;
    margin: 3px;
}
.tag-chip-green {
    background: rgba(16,185,129,0.12);
    border-color: rgba(16,185,129,0.3);
    color: #6ee7b7;
}
.tag-chip-red {
    background: rgba(239,68,68,0.12);
    border-color: rgba(239,68,68,0.3);
    color: #fca5a5;
}
.tag-chip-amber {
    background: rgba(245,158,11,0.12);
    border-color: rgba(245,158,11,0.3);
    color: #fde68a;
}

/* ── Progress Bar ──────────────────────────────────────────────────── */
.progress-container {
    background: rgba(255,255,255,0.05);
    border-radius: 10px;
    height: 8px;
    overflow: hidden;
    margin: 8px 0;
}
.progress-fill {
    height: 100%;
    border-radius: 10px;
    background: linear-gradient(90deg, #6366f1, #a855f7);
    transition: width 0.6s cubic-bezier(0.4,0,0.2,1);
}

/* ── Table Styling ─────────────────────────────────────────────────── */
[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid rgba(255,255,255,0.05) !important;
}

/* ── Button Overrides ─────────────────────────────────────────────── */
.stButton > button {
    background: linear-gradient(135deg, #6366f1, #a855f7) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    font-family: 'Outfit', sans-serif !important;
    padding: 0.55rem 1.4rem !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 15px rgba(99,102,241,0.3) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(99,102,241,0.45) !important;
}
.stButton > button:active {
    transform: translateY(0) !important;
}

/* ── Selectbox / Input Overrides ──────────────────────────────────── */
.stSelectbox > div > div,
.stMultiSelect > div > div {
    background: rgba(17,24,39,0.8) !important;
    border: 1px solid rgba(99,102,241,0.2) !important;
    border-radius: 10px !important;
    color: #e2e8f0 !important;
}

/* ── Divider ──────────────────────────────────────────────────────── */
hr { border-color: rgba(99,102,241,0.12) !important; margin: 20px 0 !important; }

/* ── Metric Widget Overrides ──────────────────────────────────────── */
[data-testid="metric-container"] {
    background: rgba(17,24,39,0.6) !important;
    border: 1px solid rgba(255,255,255,0.06) !important;
    border-radius: 14px !important;
    padding: 16px !important;
}

/* ── Animated Gradient Title ─────────────────────────────────────── */
@keyframes gradientShift {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
.animated-title {
    background: linear-gradient(270deg, #c7d2fe, #818cf8, #c084fc, #a78bfa);
    background-size: 300% 300%;
    animation: gradientShift 6s ease infinite;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 2.4rem;
    font-weight: 900;
    letter-spacing: -0.03em;
}

/* ── Scrollbar ─────────────────────────────────────────────────────── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: rgba(255,255,255,0.02); }
::-webkit-scrollbar-thumb { background: rgba(99,102,241,0.4); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: rgba(99,102,241,0.6); }

/* ── Validation Status ─────────────────────────────────────────────── */
.validation-ready {
    background: rgba(16,185,129,0.1);
    border: 1px solid rgba(16,185,129,0.3);
    border-radius: 16px;
    padding: 20px 24px;
    text-align: center;
}
.validation-error {
    background: rgba(239,68,68,0.1);
    border: 1px solid rgba(239,68,68,0.3);
    border-radius: 16px;
    padding: 20px 24px;
    text-align: center;
}

/* ── Risk Badge ────────────────────────────────────────────────────── */
.risk-high   { color: #f87171; font-weight: 700; }
.risk-medium { color: #fbbf24; font-weight: 700; }
.risk-low    { color: #34d399; font-weight: 700; }

/* ── Logo / Branding ──────────────────────────────────────────────── */
.brand-logo {
    font-size: 1.6rem;
    font-weight: 900;
    background: linear-gradient(135deg, #818cf8, #c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -0.02em;
}
.brand-tagline {
    font-size: 0.72rem;
    color: #6b7280;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}
</style>
"""


def inject_css():
    """Inject the global CSS into the Streamlit app."""
    import streamlit as st
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str = ""):
    """Render a premium page title block."""
    import streamlit as st
    st.markdown(f"<div class='page-title'>{title}</div>", unsafe_allow_html=True)
    if subtitle:
        st.markdown(f"<div class='page-subtitle'>{subtitle}</div>", unsafe_allow_html=True)


def section_header(text: str, icon: str = ""):
    """Render a left-bordered section header."""
    import streamlit as st
    label = f"{icon} {text}" if icon else text
    st.markdown(f"<div class='section-header'>{label}</div>", unsafe_allow_html=True)


def kpi_card(value: str, label: str, icon: str = "", color: str = "default", sub: str = "") -> str:
    """Return HTML for a KPI card."""
    val_class = {
        "red":   "kpi-value-red",
        "green": "kpi-value-green",
        "amber": "kpi-value-amber",
    }.get(color, "kpi-value")

    sub_html = f"<div class='kpi-sub'>{sub}</div>" if sub else ""
    icon_html = f"<div class='kpi-icon'>{icon}</div>" if icon else ""
    return f"""
    <div class='kpi-card'>
        {icon_html}
        <div class='{val_class}'>{value}</div>
        <div class='kpi-label'>{label}</div>
        {sub_html}
    </div>"""


def alert_box(message: str, level: str = "info") -> str:
    """Return HTML for an alert box. level: high|medium|low|info"""
    css_class = f"alert-{level}"
    return f"<div class='{css_class}'>{message}</div>"


def tag_chip(text: str, color: str = "default") -> str:
    """Return HTML for a tag chip. color: green|red|amber|default"""
    css_class = {
        "green": "tag-chip-green",
        "red":   "tag-chip-red",
        "amber": "tag-chip-amber",
    }.get(color, "tag-chip")
    return f"<span class='{css_class}'>{text}</span>"
