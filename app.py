import streamlit as st
import pickle
import numpy as np
import pandas as pd
import datetime
from sklearn.preprocessing import LabelEncoder

st.set_page_config(
    page_title="CropSense — Yield Intelligence",
    page_icon="assets/icon.png" if False else None,
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── SVG Icons ────────────────────────────────────────────────────────────────
ICON_CROP = """<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22V12"/><path d="M5 12c0-3.87 3.13-7 7-7s7 3.13 7 7"/><path d="M2 17c0 2.76 4.48 5 10 5s10-2.24 10-5"/></svg>"""
ICON_SEASON = """<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="5"/><line x1="12" y1="1" x2="12" y2="3"/><line x1="12" y1="21" x2="12" y2="23"/><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/><line x1="1" y1="12" x2="3" y2="12"/><line x1="21" y1="12" x2="23" y2="12"/><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"/><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"/></svg>"""
ICON_STATE = """<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M21 10c0 7-9 13-9 13s-9-6-9-13a9 9 0 0 1 18 0z"/><circle cx="12" cy="10" r="3"/></svg>"""
ICON_AREA = """<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="2"/><path d="M3 9h18M9 21V9"/></svg>"""
ICON_RAIN = """<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><line x1="16" y1="13" x2="16" y2="21"/><line x1="8" y1="13" x2="8" y2="21"/><line x1="12" y1="15" x2="12" y2="23"/><path d="M20 16.58A5 5 0 0 0 18 7h-1.26A8 8 0 1 0 4 15.25"/></svg>"""
ICON_FERTILIZER = """<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M9 3H5a2 2 0 0 0-2 2v4m6-6h10a2 2 0 0 1 2 2v4M9 3v18m0 0h10a2 2 0 0 0 2-2v-4M9 21H5a2 2 0 0 1-2-2v-4m0 0h18"/></svg>"""
ICON_PESTICIDE = """<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>"""
ICON_YIELD = """<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>"""
ICON_PRODUCTION = """<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="20" x2="12" y2="10"/><line x1="18" y1="20" x2="18" y2="4"/><line x1="6" y1="20" x2="6" y2="16"/></svg>"""
ICON_INFO = """<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>"""
ICON_SEARCH = """<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>"""
ICON_TREND_UP = """<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="23 6 13.5 15.5 8.5 10.5 1 18"/><polyline points="17 6 23 6 23 12"/></svg>"""
ICON_TREND_DOWN = """<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="23 18 13.5 8.5 8.5 13.5 1 6"/><polyline points="17 18 23 18 23 12"/></svg>"""

# ─── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=DM+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Hide Streamlit branding */
#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }

/* Background */
.stApp {
    background: #0a0f0d;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #0d1410 !important;
    border-right: 1px solid #1e2d24;
}
[data-testid="stSidebar"] * { color: #8a9e90 !important; }

.sidebar-header {
    padding: 8px 0 24px 0;
    border-bottom: 1px solid #1e2d24;
    margin-bottom: 24px;
}
.sidebar-logo {
    font-size: 22px;
    font-weight: 600;
    color: #4ade80 !important;
    letter-spacing: -0.5px;
}
.sidebar-tagline {
    font-size: 11px;
    color: #3d5244 !important;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-top: 4px;
}
.metric-card {
    background: #111a14;
    border: 1px solid #1e2d24;
    border-radius: 10px;
    padding: 14px 16px;
    margin-bottom: 10px;
}
.metric-label {
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    color: #3d5244 !important;
    margin-bottom: 4px;
}
.metric-value {
    font-family: 'DM Mono', monospace;
    font-size: 18px;
    font-weight: 500;
    color: #4ade80 !important;
}
.team-member {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 8px 0;
    border-bottom: 1px solid #1a2620;
}
.team-name { font-size: 13px; color: #6b8876 !important; }
.team-roll { font-family: 'DM Mono', monospace; font-size: 11px; color: #3d5244 !important; }

/* Main content */
.page-header {
    padding: 40px 0 32px 0;
    border-bottom: 1px solid #1e2d24;
    margin-bottom: 40px;
}
.page-title {
    font-size: 42px;
    font-weight: 600;
    color: #e8f5ec;
    letter-spacing: -1.5px;
    line-height: 1.1;
}
.page-subtitle {
    font-size: 14px;
    color: #3d5244;
    margin-top: 10px;
    letter-spacing: 0.5px;
}
.section-label {
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 2px;
    color: #3d5244;
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    gap: 8px;
}
.section-label::after {
    content: '';
    flex: 1;
    height: 1px;
    background: #1e2d24;
}

/* Input labels */
.input-label {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 12px;
    font-weight: 500;
    color: #6b8876;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    margin-bottom: 6px;
}
.input-label svg { opacity: 0.7; }

/* Streamlit widgets override */
.stSelectbox > div > div {
    background: #0d1410 !important;
    border: 1px solid #1e2d24 !important;
    border-radius: 8px !important;
    color: #c8dece !important;
}
.stSelectbox > div > div:hover {
    border-color: #4ade80 !important;
}
.stNumberInput > div > div > input {
    background: #0d1410 !important;
    border: 1px solid #1e2d24 !important;
    border-radius: 8px !important;
    color: #c8dece !important;
    font-family: 'DM Mono', monospace !important;
}
.stNumberInput > div > div > input:focus {
    border-color: #4ade80 !important;
    box-shadow: 0 0 0 2px rgba(74, 222, 128, 0.1) !important;
}

/* Button */
.stButton > button {
    background: #4ade80 !important;
    color: #0a0f0d !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 600 !important;
    font-size: 14px !important;
    letter-spacing: 0.3px !important;
    padding: 14px 32px !important;
    width: 100% !important;
    transition: all 0.2s ease !important;
    margin-top: 8px !important;
}
.stButton > button:hover {
    background: #86efac !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 24px rgba(74, 222, 128, 0.2) !important;
}

/* Result cards */
.result-wrapper {
    margin-top: 32px;
    animation: fadeUp 0.4s ease;
}
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(16px); }
    to { opacity: 1; transform: translateY(0); }
}
.result-header {
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 2px;
    color: #3d5244;
    margin-bottom: 16px;
}
.result-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
    margin-bottom: 16px;
}
.result-card {
    background: #0d1410;
    border: 1px solid #1e2d24;
    border-radius: 12px;
    padding: 24px;
    position: relative;
    overflow: hidden;
}
.result-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, #4ade80, transparent);
}
.result-card-icon {
    color: #4ade80;
    margin-bottom: 12px;
    opacity: 0.8;
}
.result-card-label {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    color: #3d5244;
    margin-bottom: 8px;
}
.result-card-value {
    font-family: 'DM Mono', monospace;
    font-size: 30px;
    font-weight: 500;
    color: #e8f5ec;
    letter-spacing: -1px;
}
.result-card-unit {
    font-size: 13px;
    color: #4ade80;
    margin-left: 4px;
}
.result-meta {
    background: #0d1410;
    border: 1px solid #1e2d24;
    border-radius: 10px;
    padding: 16px 20px;
    display: flex;
    gap: 24px;
    flex-wrap: wrap;
}
.result-meta-item { font-size: 12px; color: #6b8876; }
.result-meta-item span { color: #c8dece; font-weight: 500; margin-left: 6px; }

.status-bar {
    margin-top: 16px;
    padding: 14px 20px;
    border-radius: 8px;
    font-size: 13px;
    display: flex;
    align-items: center;
    gap: 10px;
}
.status-low {
    background: rgba(239, 68, 68, 0.08);
    border: 1px solid rgba(239, 68, 68, 0.2);
    color: #f87171;
}
.status-mid {
    background: rgba(251, 191, 36, 0.08);
    border: 1px solid rgba(251, 191, 36, 0.2);
    color: #fbbf24;
}
.status-high {
    background: rgba(74, 222, 128, 0.08);
    border: 1px solid rgba(74, 222, 128, 0.2);
    color: #4ade80;
}

/* Divider */
.divider { border: none; border-top: 1px solid #1e2d24; margin: 32px 0; }

/* Hide default streamlit elements */
div[data-testid="stVerticalBlock"] > div:has(> div.stAlert) { margin-top: 0; }
</style>
""", unsafe_allow_html=True)


# ─── Load Model ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_model_and_encoders():
    try:
        with open("crop_yield_model.pkl", "rb") as f:
            model = pickle.load(f)
    except FileNotFoundError:
        return None, None, None, None, None
    try:
        df = pd.read_csv("crop_yield.csv")
    except FileNotFoundError:
        return model, None, None, None, None

    le_crop   = LabelEncoder().fit(df["Crop"])
    le_season = LabelEncoder().fit(df["Season"].str.strip())
    le_state  = LabelEncoder().fit(df["State"])
    return model, le_crop, le_season, le_state, df

model, le_crop, le_season, le_state, df = load_model_and_encoders()


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sidebar-header">
        <div class="sidebar-logo">CropSense</div>
        <div class="sidebar-tagline">Yield Intelligence Platform</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="font-size:10px;text-transform:uppercase;letter-spacing:1.5px;color:#3d5244;margin-bottom:12px;">
        Model Performance
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">R² Score</div>
        <div class="metric-value">0.98</div>
    </div>
    <div class="metric-card">
        <div class="metric-label">Algorithm</div>
        <div class="metric-value" style="font-size:14px;letter-spacing:0;">Random Forest</div>
    </div>
    <div class="metric-card">
        <div class="metric-label">Training Samples</div>
        <div class="metric-value">15,751</div>
    </div>
    <div class="metric-card">
        <div class="metric-label">MAE</div>
        <div class="metric-value">10.43</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr class='divider'>", unsafe_allow_html=True)

    st.markdown("""
    <div style="font-size:10px;text-transform:uppercase;letter-spacing:1.5px;color:#3d5244;margin-bottom:14px;">
        Development Team
    </div>
    <div class="team-member">
        <span class="team-name">Bharvi Patoliya</span>
        <span class="team-roll">241198</span>
    </div>
    <div class="team-member">
        <span class="team-name">Urvashi Khatri</span>
        <span class="team-roll">241291</span>
    </div>
    <div class="team-member">
        <span class="team-name">Dhruvi Hadiya</span>
        <span class="team-roll">241170</span>
    </div>
    <div class="team-member">
        <span class="team-name">Mamta Hadiya</span>
        <span class="team-roll">241171</span>
    </div>
    <div class="team-member">
        <span class="team-name">Preksha Gajera</span>
        <span class="team-roll">241168</span>
    </div>
    <div class="team-member" style="border-bottom:none;">
        <span class="team-name">Dhyani Patel</span>
        <span class="team-roll">241189</span>
    </div>

    <div style="margin-top:20px;padding-top:16px;border-top:1px solid #1e2d24;">
        <div style="font-size:11px;color:#3d5244;">JG University</div>
        <div style="font-size:11px;color:#3d5244;">Machine Learning — 4th Semester</div>
    </div>
    """, unsafe_allow_html=True)


# ─── Main Content ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="page-header">
    <div class="page-title">Crop Yield<br>Prediction</div>
    <div class="page-subtitle">Machine learning model trained on 19,689 Indian agricultural records</div>
</div>
""", unsafe_allow_html=True)

# Input section label
st.markdown("""
<div class="section-label">Input Parameters</div>
""", unsafe_allow_html=True)

# Inputs
if df is not None:
    crops   = sorted(df["Crop"].unique().tolist())
    seasons = sorted(df["Season"].str.strip().unique().tolist())
    states  = sorted(df["State"].unique().tolist())
else:
    crops   = ["Rice", "Wheat", "Maize", "Sugarcane", "Cotton", "Jowar", "Bajra",
                "Groundnut", "Mustard", "Soyabean", "Sunflower", "Potato", "Onion",
                "Tomato", "Banana", "Mango", "Coconut", "Jute", "Tea", "Coffee"]
    seasons = ["Kharif", "Rabi", "Whole Year", "Summer", "Winter", "Autumn"]
    states  = ["Andhra Pradesh", "Assam", "Bihar", "Gujarat", "Haryana", "Karnataka",
                "Kerala", "Madhya Pradesh", "Maharashtra", "Odisha", "Punjab",
                "Rajasthan", "Tamil Nadu", "Telangana", "Uttar Pradesh", "West Bengal"]

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(f'<div class="input-label">{ICON_CROP} Crop Type</div>', unsafe_allow_html=True)
    crop = st.selectbox("crop", crops, label_visibility="collapsed")

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
    st.markdown(f'<div class="input-label">{ICON_AREA} Area (hectares)</div>', unsafe_allow_html=True)
    area = st.number_input("area", min_value=0.1, max_value=1000000.0, value=100.0, step=10.0, label_visibility="collapsed")

with col2:
    st.markdown(f'<div class="input-label">{ICON_SEASON} Season</div>', unsafe_allow_html=True)
    season = st.selectbox("season", seasons, label_visibility="collapsed")

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
    st.markdown(f'<div class="input-label">{ICON_RAIN} Annual Rainfall (mm)</div>', unsafe_allow_html=True)
    rainfall = st.number_input("rainfall", min_value=0.0, max_value=5000.0, value=1200.0, step=50.0, label_visibility="collapsed")

with col3:
    st.markdown(f'<div class="input-label">{ICON_STATE} State</div>', unsafe_allow_html=True)
    state = st.selectbox("state", states, label_visibility="collapsed")

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
    st.markdown(f'<div class="input-label">{ICON_FERTILIZER} Fertilizer Used (kg)</div>', unsafe_allow_html=True)
    fertilizer = st.number_input("fertilizer", min_value=0.0, max_value=500000.0, value=5000.0, step=100.0, label_visibility="collapsed")

col4, col5, col6 = st.columns(3)
with col4:
    st.markdown(f'<div class="input-label">{ICON_PESTICIDE} Pesticide Used (kg)</div>', unsafe_allow_html=True)
    pesticide = st.number_input("pesticide", min_value=0.0, max_value=100000.0, value=500.0, step=10.0, label_visibility="collapsed")

st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 2])
with col_btn1:
    predict_btn = st.button(f"Run Prediction")


# ─── Prediction ───────────────────────────────────────────────────────────────
if predict_btn:
    if model is None:
        st.error("Model file not found. Place crop_yield_model.pkl in the same directory.")
    elif le_crop is None:
        st.error("Dataset not found. Place crop_yield.csv in the same directory.")
    else:
        try:
            crop_enc   = le_crop.transform([crop])[0]
            season_enc = le_season.transform([season.strip()])[0]
            state_enc  = le_state.transform([state])[0]

            current_year = datetime.datetime.now().year
            sample = np.array([[crop_enc, current_year, season_enc, state_enc,
                                 area, rainfall, fertilizer, pesticide]])

            predicted_yield   = model.predict(sample)[0]
            total_production  = predicted_yield * area

            # Status
            if predicted_yield < 1000:
                status_class = "status-low"
                status_icon  = ICON_TREND_DOWN
                status_text  = "Low yield forecast. Consider improving soil nutrition or irrigation."
            elif predicted_yield < 3000:
                status_class = "status-mid"
                status_icon  = ICON_INFO
                status_text  = "Moderate yield forecast. Conditions appear stable for this crop."
            else:
                status_class = "status-high"
                status_icon  = ICON_TREND_UP
                status_text  = "High yield forecast. Excellent conditions detected for this crop."

            st.markdown(f"""
            <div class="result-wrapper">
                <div class="result-header">Prediction Output</div>
                <div class="result-grid">
                    <div class="result-card">
                        <div class="result-card-icon">{ICON_YIELD}</div>
                        <div class="result-card-label">Predicted Yield</div>
                        <div class="result-card-value">
                            {predicted_yield:,.2f}
                            <span class="result-card-unit">kg/ha</span>
                        </div>
                    </div>
                    <div class="result-card">
                        <div class="result-card-icon">{ICON_PRODUCTION}</div>
                        <div class="result-card-label">Total Production</div>
                        <div class="result-card-value">
                            {total_production:,.0f}
                            <span class="result-card-unit">kg</span>
                        </div>
                    </div>
                </div>
                <div class="result-meta">
                    <div class="result-meta-item">Crop <span>{crop}</span></div>
                    <div class="result-meta-item">Season <span>{season}</span></div>
                    <div class="result-meta-item">State <span>{state}</span></div>
                    <div class="result-meta-item">Area <span>{area:,.0f} ha</span></div>
                </div>
                <div class="status-bar {status_class}">
                    {status_icon}
                    {status_text}
                </div>
            </div>
            """, unsafe_allow_html=True)

        except ValueError as e:
            st.error(f"Encoding error: {e}")
        except Exception as e:
            st.error(f"Prediction error: {e}")

# ─── Footer ───────────────────────────────────────────────────────────────────
st.markdown("""
<hr class="divider" style="margin-top:60px;">
<div style="display:flex;justify-content:space-between;align-items:center;padding-bottom:24px;">
    <div style="font-size:11px;color:#3d5244;">
        CropSense — Crop Yield Intelligence
    </div>
    <div style="font-size:11px;color:#3d5244;">
        Predictions are estimates based on historical data. Not for commercial use.
    </div>
</div>
""", unsafe_allow_html=True)
