import sys
from pathlib import Path

# Resolve project directory dynamically whether run from root or EngineGuard-AI/
CURRENT_FILE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CURRENT_FILE_DIR if (CURRENT_FILE_DIR / "src").exists() else CURRENT_FILE_DIR / "EngineGuard-AI"
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import io
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from src.data_loader import (
    ROOT, FEATURES, COLUMNS, RUL_CAP, load_train, load_test, load_test_rul,
    add_train_rul, get_test_last_cycles
)
from src.predict import (
    load_model, load_metadata, predict_single, classify_health,
    process_csv_and_predict
)

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="EngineGuard AI | Predictive Maintenance",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------
# Premium Aerospace Dark Dashboard Styling
# ---------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Main Background */
    .stApp {
        background: radial-gradient(circle at 15% 15%, #0d1b3e 0%, #070d1a 60%, #030712 100%);
        color: #e2e8f0;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #091127 0%, #040817 100%);
        border-right: 1px solid rgba(56, 189, 248, 0.14);
    }

    /* Cards */
    .metric-card {
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid rgba(56, 189, 248, 0.16);
        border-radius: 12px;
        padding: 1.3rem;
        box-shadow: 0 4px 20px -2px rgba(0, 0, 0, 0.55);
        backdrop-filter: blur(12px);
        margin-bottom: 1rem;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .metric-card:hover {
        border-color: rgba(56, 189, 248, 0.4);
        transform: translateY(-2px);
    }

    /* Step Workflow Cards */
    .step-card {
        background: rgba(15, 23, 42, 0.5);
        border: 1px solid rgba(56, 189, 248, 0.12);
        border-radius: 10px;
        padding: 1rem;
        margin-bottom: 0.75rem;
    }

    /* Badges */
    .badge {
        display: inline-flex;
        align-items: center;
        padding: 0.3rem 0.85rem;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
    }
    .badge-critical {
        background: rgba(239, 68, 68, 0.16);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.45);
    }
    .badge-warning {
        background: rgba(245, 158, 11, 0.16);
        color: #fbbf24;
        border: 1px solid rgba(245, 158, 11, 0.45);
    }
    .badge-normal {
        background: rgba(16, 185, 129, 0.16);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.45);
    }

    /* Streamlit Metric Overrides */
    [data-testid="stMetric"] {
        background: rgba(15, 23, 42, 0.65);
        border: 1px solid rgba(56, 189, 248, 0.15);
        padding: 16px;
        border-radius: 12px;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.3);
    }
    [data-testid="stMetricLabel"] {
        color: #94a3b8 !important;
        font-weight: 500;
    }
    [data-testid="stMetricValue"] {
        color: #f0f6fc !important;
        font-weight: 700;
    }

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: rgba(15, 23, 42, 0.5);
        padding: 6px;
        border-radius: 10px;
        border: 1px solid rgba(56, 189, 248, 0.12);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 20px;
        color: #94a3b8;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: rgba(56, 189, 248, 0.15) !important;
        color: #38bdf8 !important;
        border: 1px solid rgba(56, 189, 248, 0.3) !important;
    }

    /* Dataframe tables */
    .stDataFrame {
        border-radius: 10px;
        overflow: hidden;
        border: 1px solid rgba(56, 189, 248, 0.12);
    }

    /* Banner */
    .hero-banner {
        background: linear-gradient(135deg, rgba(30, 58, 138, 0.35) 0%, rgba(15, 23, 42, 0.75) 100%);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 16px;
        padding: 1.75rem 2rem;
        margin-bottom: 1.5rem;
        backdrop-filter: blur(14px);
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Sensor Glossary & Technical Units
# ---------------------------------------------------------
SENSOR_DESCRIPTIONS = {
    "sensor_1": "Fan inlet temperature (T24) [°R]",
    "sensor_2": "LPC outlet temperature (T2) [°R]",
    "sensor_3": "HPC outlet temperature (T30) [°R]",
    "sensor_4": "LPT outlet temperature (T50) [°R]",
    "sensor_5": "Fan inlet pressure (P2) [psia]",
    "sensor_6": "Bypass-duct pressure (P15) [psia]",
    "sensor_7": "HPC outlet pressure (P30) [psia]",
    "sensor_8": "Physical fan speed (Nf) [rpm]",
    "sensor_9": "Physical core speed (Nc) [rpm]",
    "sensor_10": "Engine pressure ratio (P50/P2)",
    "sensor_11": "HPC static pressure (Ps30) [psia]",
    "sensor_12": "Ratio of fuel flow to Ps30 (phi) [pps/psia]",
    "sensor_13": "Corrected fan speed (NRf) [rpm]",
    "sensor_14": "Corrected core speed (NRc) [rpm]",
    "sensor_15": "Bypass ratio (BPR)",
    "sensor_16": "Burner fuel-air ratio (farB)",
    "sensor_17": "Bleed enthalpy (htBleed)",
    "sensor_18": "Required fan speed (Nf_dmd)",
    "sensor_19": "Required fan conversion speed (PCNfR_dmd)",
    "sensor_20": "HPT coolant bleed flow (W31) [lbm/s]",
    "sensor_21": "LPT coolant bleed flow (W32) [lbm/s]",
}

# ---------------------------------------------------------
# Cached Data & Model Loaders
# ---------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_cached_model():
    return load_model()

@st.cache_data(show_spinner=False)
def get_cached_metadata():
    return load_metadata()

@st.cache_data(max_entries=1, show_spinner=False)
def get_cached_test_data():
    test = load_test()
    rul = load_test_rul()
    last = get_test_last_cycles(test, rul)
    return test, last

@st.cache_data(max_entries=1, show_spinner=False)
def get_cached_train_data():
    train = load_train()
    return add_train_rul(train)

@st.cache_data(max_entries=2, show_spinner=False)
def get_cached_csv(file_path: str) -> pd.DataFrame:
    return pd.read_csv(file_path)

# ---------------------------------------------------------
# Safety Checks for Artifact Existence
# ---------------------------------------------------------
try:
    model = get_cached_model()
    metadata = get_cached_metadata()
except FileNotFoundError as e:
    st.error(
        f"### Model Artifacts Missing\n`{e}`\n\n"
        "**Resolution Steps:**\n"
        "1. Ensure `models/engineguard_model.joblib` and `models/metadata.json` are present.\n"
        "2. If running locally without trained artifacts, run: `python -m src.train`\n"
        "3. Restart the Streamlit application."
    )
    st.stop()
except Exception as e:
    st.error(f"### Startup Error\nFailed to initialize model artifacts: `{e}`")
    st.stop()

# Helper for Plotly Charts
def apply_dark_theme(fig, height=360):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.45)",
        font=dict(family="Inter, sans-serif", color="#cbd5e1"),
        height=height,
        margin=dict(l=30, r=20, t=40, b=30),
        xaxis=dict(gridcolor="rgba(255, 255, 255, 0.07)", zerolinecolor="rgba(255, 255, 255, 0.1)"),
        yaxis=dict(gridcolor="rgba(255, 255, 255, 0.07)", zerolinecolor="rgba(255, 255, 255, 0.1)"),
    )
    return fig

# ---------------------------------------------------------
# Sidebar Navigation & Operational Telemetry
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("## ✈️ EngineGuard AI")
    st.markdown("<p style='font-size:0.75rem; color:#38bdf8; font-weight:700; letter-spacing:0.08em;'>"
                "AEROSPACE PREDICTIVE MAINTENANCE</p>", unsafe_allow_html=True)
    st.markdown("---")

    page = st.radio(
        "Navigation",
        [
            "Overview Dashboard",
            "RUL Prediction",
            "Sensor Explorer",
            "Model Performance",
            "About",
        ],
        index=0,
    )

    st.markdown("---")
    st.markdown("#### Operational Telemetry")
    st.markdown(f"**ML Algorithm:** `{metadata.get('model_name', 'Hist Gradient Boosting')}`")
    st.markdown(f"**Feature Count:** `25 inputs (3 settings + 21 sensors)`")
    st.markdown(f"**RUL Cap Horizon:** `{RUL_CAP} cycles`")
    st.markdown(f"**Dataset Benchmark:** `NASA C-MAPSS FD001`")

    st.markdown("---")
    st.caption("EngineGuard AI • Research Prototype • Scikit-learn & Streamlit")


# =========================================================
# PAGE 1: OVERVIEW DASHBOARD
# =========================================================
if page == "Overview Dashboard":
    st.markdown("""
    <div class="hero-banner">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:1rem;">
            <div>
                <h1 style="color:#f8fafc; margin-bottom:0.35rem; font-size:2.1rem; font-weight:800; letter-spacing:-0.02em;">
                    EngineGuard AI Dashboard
                </h1>
                <p style="color:#94a3b8; font-size:1.025rem; margin-bottom:0; max-width:850px; line-height:1.5;">
                    Predictive Maintenance System Using Machine Learning for Aircraft Turbofan Engine Degradation & Remaining Useful Life (RUL) Estimation.
                </p>
            </div>
            <div>
                <span class="badge badge-normal">SYSTEM ONLINE</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Key Performance Metrics from metadata.json
    m = metadata.get("official_test_metrics", {})
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Test MAE", f"{m.get('MAE', 13.02):.2f} cycles", help="Mean Absolute Error on 100 official test engines")
    with c2:
        st.metric("Test RMSE", f"{m.get('RMSE', 17.52):.2f} cycles", help="Root Mean Squared Error on 100 official test engines")
    with c3:
        st.metric("Test R² Score", f"{m.get('R2', 0.809):.3f}", help="Coefficient of Determination (explained variance)")
    with c4:
        st.metric("Selected Algorithm", metadata.get("model_name", "Hist Gradient Boosting"), help="Selected by lowest validation RMSE")

    st.markdown("### Operational Framework & Telemetry")
    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.markdown("""
        <div class="metric-card">
            <h4 style="color:#38bdf8; margin-top:0;">Project Introduction</h4>
            <p style="color:#cbd5e1; font-size:0.925rem; line-height:1.6;">
                Unscheduled aircraft engine maintenance accounts for substantial operational disruption, passenger delays, 
                and astronomical maintenance expenses. <strong>EngineGuard AI</strong> addresses this through condition-based 
                predictive maintenance, estimating the <strong>Remaining Useful Life (RUL)</strong> of turbofan engines 
                using multi-sensor thermodynamic telemetry.
            </p>
            <p style="color:#cbd5e1; font-size:0.925rem; line-height:1.6; margin-bottom:0;">
                By tracking degradation indicators across compressor discharge temperatures, turbine pressures, and rotor spool speeds, 
                the system enables proactive line-replaceable unit (LRU) servicing well before critical mechanical failure occurs.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="metric-card">
            <h4 style="color:#38bdf8; margin-top:0;">End-to-End Project Workflow</h4>
            <div class="step-card">
                <strong style="color:#38bdf8;">1. Data Ingestion & Parsing:</strong> Parsing NASA C-MAPSS FD001 26-column records (engine ID, cycle, 3 operational settings, and 21 sensors).
            </div>
            <div class="step-card">
                <strong style="color:#38bdf8;">2. Target Formulation & Capping:</strong> Computing run-to-failure cycle deltas and applying a piecewise linear degradation cap at <strong>125 cycles</strong>.
            </div>
            <div class="step-card">
                <strong style="color:#38bdf8;">3. Grouped Validation Split:</strong> Engine-level GroupShuffleSplit (80/20) to eliminate cross-cycle data leakage across trajectories.
            </div>
            <div class="step-card">
                <strong style="color:#38bdf8;">4. Multi-Algorithm Benchmarking:</strong> Comparative evaluation of Linear Regression, Random Forest, and Hist Gradient Boosting.
            </div>
            <div class="step-card">
                <strong style="color:#38bdf8;">5. Real-Time Inference & Health Classification:</strong> Categorizing fleet units into Critical, Warning, and Normal health bands for maintenance scheduling.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_right:
        st.markdown("""
        <div class="metric-card">
            <h4 style="color:#38bdf8; margin-top:0;">Dataset Specifications (FD001)</h4>
            <table style="width:100%; color:#cbd5e1; font-size:0.875rem; border-collapse:collapse;">
                <tr style="border-bottom:1px solid rgba(255,255,255,0.08);"><td style="padding:7px 0;">Source</td><td style="text-align:right; color:#38bdf8;">NASA C-MAPSS / Kaggle</td></tr>
                <tr style="border-bottom:1px solid rgba(255,255,255,0.08);"><td style="padding:7px 0;">Operating Regime</td><td style="text-align:right;">Single (Sea Level)</td></tr>
                <tr style="border-bottom:1px solid rgba(255,255,255,0.08);"><td style="padding:7px 0;">Fault Mode</td><td style="text-align:right;">HPC Degradation</td></tr>
                <tr style="border-bottom:1px solid rgba(255,255,255,0.08);"><td style="padding:7px 0;">Training Engines</td><td style="text-align:right;">100 units (run to failure)</td></tr>
                <tr style="border-bottom:1px solid rgba(255,255,255,0.08);"><td style="padding:7px 0;">Training Records</td><td style="text-align:right;">20,631 cycles</td></tr>
                <tr style="border-bottom:1px solid rgba(255,255,255,0.08);"><td style="padding:7px 0;">Test Engines</td><td style="text-align:right;">100 units (truncated)</td></tr>
                <tr style="border-bottom:1px solid rgba(255,255,255,0.08);"><td style="padding:7px 0;">Test Records</td><td style="text-align:right;">13,096 cycles</td></tr>
                <tr><td style="padding:7px 0;">Evaluated Target</td><td style="text-align:right;">Final Cycle RUL</td></tr>
            </table>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="metric-card">
            <h4 style="color:#f59e0b; margin-top:0;">⚠️ Research Prototype Notice</h4>
            <p style="color:#cbd5e1; font-size:0.85rem; line-height:1.5; margin-bottom:0;">
                EngineGuard AI is an academic machine-learning research prototype developed with NASA C-MAPSS simulated data. 
                It is strictly not certified for aviation safety, real-time dispatch clearance, or regulatory airworthiness compliance.
            </p>
        </div>
        """, unsafe_allow_html=True)


# =========================================================
# PAGE 2: RUL PREDICTION (DUAL MODES)
# =========================================================
elif page == "RUL Prediction":
    st.markdown("""
    <div style="margin-bottom: 1.25rem;">
        <h2 style="color:#f8fafc; margin-bottom:0.25rem;">Remaining Useful Life (RUL) Prediction</h2>
        <p style="color:#94a3b8; margin-bottom:0;">
            Predict turbofan Remaining Useful Life (RUL) using the trained machine learning pipeline. 
            Choose between official benchmark test engines or custom fleet CSV telemetry uploads.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Prominent Academic & Safety Disclaimer
    st.markdown("""
    <div style="background: rgba(245, 158, 11, 0.08); border: 1px solid rgba(245, 158, 11, 0.3); border-radius: 10px; padding: 12px 18px; margin-bottom: 1.25rem;">
        <span style="color:#fbbf24; font-weight:700;">⚠️ Academic & Research Notice:</span>
        <span style="color:#cbd5e1; font-size:0.875rem;">
            All predicted RUL values and health bands are <strong>research estimates</strong> generated by an academic machine learning prototype 
            trained on simulated C-MAPSS data. They are <strong>not</strong> aviation safety recommendations, airworthiness approvals, or certified maintenance directives.
        </span>
    </div>
    """, unsafe_allow_html=True)

    tab_benchmark, tab_custom_csv = st.tabs([
        "MODE 1: BENCHMARK PREDICTION",
        "MODE 2: CUSTOM CSV PREDICTION"
    ])

    # -----------------------------------------------------
    # MODE 1: BENCHMARK PREDICTION
    # -----------------------------------------------------
    with tab_benchmark:
        st.markdown("""
        <div class="metric-card">
            <h4 style="color:#38bdf8; margin-top:0;">Mode 1: Official FD001 Benchmark Evaluation</h4>
            <p style="color:#cbd5e1; font-size:0.875rem; margin-bottom:0;">
                Select an engine from the official NASA C-MAPSS FD001 test set. 
                The system isolates its <strong>final observed sensor cycle</strong>, passes the exact 25 operational and sensor features 
                to the trained model (strictly excluding engine ID and benchmark labels), predicts Remaining Useful Life, 
                and evaluates absolute prediction error against the official ground truth.
            </p>
        </div>
        """, unsafe_allow_html=True)

        try:
            test_df, last_rows = get_cached_test_data()
        except Exception as exc:
            st.error(f"Failed to load test dataset: {exc}")
            st.stop()

        col_sel, col_info = st.columns([1, 2])
        with col_sel:
            engine_ids = sorted(last_rows["unit_id"].astype(int).tolist())
            selected_unit = st.selectbox("Select Engine ID (FD001 Test Set)", engine_ids, index=0)
            
        with col_info:
            unit_history = test_df[test_df["unit_id"] == selected_unit]
            latest_cycle = int(unit_history['cycle'].max())
            st.markdown(f"""
            <div style="background:rgba(15,23,42,0.45); padding:12px 18px; border-radius:8px; border:1px solid rgba(56,189,248,0.18); margin-top:10px;">
                <span style="color:#94a3b8; font-size:0.875rem;">Engine Operational History: </span>
                <strong style="color:#38bdf8;">{len(unit_history)} cycles logged</strong> in test trajectory. 
                Evaluating latest sensor snapshot at <strong>Cycle {latest_cycle}</strong>.
            </div>
            """, unsafe_allow_html=True)

        selected_row = last_rows[last_rows["unit_id"] == selected_unit].iloc[0]
        # Predict RUL using exact 25 features (unit_id and RUL are strictly excluded)
        pred_rul = predict_single(model, selected_row[FEATURES])
        actual_rul = float(selected_row["RUL"])
        abs_err = abs(pred_rul - actual_rul)
        health = classify_health(pred_rul)

        st.markdown("<br/>", unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Predicted RUL", f"{pred_rul:.1f} cycles", help="Estimated remaining cycles generated by the trained model")
        with m2:
            st.metric("Benchmark RUL", f"{actual_rul:.1f} cycles", help="Official ground-truth label from RUL_FD001.txt for comparison only")
        with m3:
            st.metric("Absolute Prediction Error", f"{abs_err:.1f} cycles", help="|Predicted RUL - Benchmark RUL|")
        with m4:
            st.markdown(f"""
            <div style="background:rgba(15, 23, 42, 0.65); border:1px solid rgba(56, 189, 248, 0.15); padding:12px 16px; border-radius:12px; height:100%;">
                <div style="color:#94a3b8; font-size:0.8rem; font-weight:500; text-transform:uppercase;">Health Status</div>
                <div style="margin-top:6px;"><span class="badge badge-{health['category'].lower()}">{health['badge']}</span></div>
            </div>
            """, unsafe_allow_html=True)

        col_gauge, col_rec = st.columns([1, 1])

        with col_gauge:
            gauge_fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=pred_rul,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': f"RUL Horizon Meter — Engine {selected_unit}", 'font': {'size': 16, 'color': '#f8fafc'}},
                number={'suffix': " cyc", 'font': {'size': 26, 'color': health['color']}},
                gauge={
                    'axis': {'range': [0, RUL_CAP], 'tickwidth': 1, 'tickcolor': "#94a3b8"},
                    'bar': {'color': health['color'], 'thickness': 0.3},
                    'bgcolor': "rgba(15, 23, 42, 0.6)",
                    'borderwidth': 1,
                    'bordercolor': "rgba(56, 189, 248, 0.2)",
                    'steps': [
                        {'range': [0, 30], 'color': "rgba(239, 68, 68, 0.25)"},
                        {'range': [30, 70], 'color': "rgba(245, 158, 11, 0.25)"},
                        {'range': [70, RUL_CAP], 'color': "rgba(16, 185, 129, 0.25)"},
                    ],
                    'threshold': {
                        'line': {'color': "#ffffff", 'width': 3},
                        'thickness': 0.8,
                        'value': actual_rul
                    }
                }
            ))
            gauge_fig.update_layout(
                height=260,
                margin=dict(l=25, r=25, t=40, b=10),
                paper_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(gauge_fig, width="stretch")
            st.caption("White indicator needle marks the official benchmark ground truth.")

        with col_rec:
            st.markdown(f"""
            <div class="metric-card" style="border-left: 4px solid {health['color']}; height: 90%;">
                <h4 style="color:{health['color']}; margin-top:0;">Maintenance Diagnostic</h4>
                <p style="color:#f1f5f9; font-size:0.95rem; font-weight:500;">
                    {health['action']}
                </p>
                <div style="margin-top:1.2rem; font-size:0.85rem; color:#94a3b8;">
                    <strong>Illustrative Status Rules:</strong>
                    <ul style="margin-top:0.35rem; padding-left:1.2rem; line-height:1.6;">
                        <li><strong>Critical (&le; 30 cycles):</strong> High degradation. Prioritize immediate borescope inspection.</li>
                        <li><strong>Warning (31–70 cycles):</strong> Moderate degradation. Increase monitoring and schedule inspection.</li>
                        <li><strong>Normal (&gt; 70 cycles):</strong> Nominal state. Continue standard cycle monitoring.</li>
                    </ul>
                </div>
            </div>
            """, unsafe_allow_html=True)

        with st.expander(f"🔍 Latest Sensor Snapshot (Cycle {latest_cycle} — 25 Input Features)", expanded=False):
            feature_display = []
            for feat in FEATURES:
                val = selected_row[feat]
                desc = SENSOR_DESCRIPTIONS.get(feat, "Operational Setting")
                feature_display.append({"Feature": feat, "Value": round(val, 4), "Description": desc})
            st.dataframe(pd.DataFrame(feature_display), width="stretch")

    # -----------------------------------------------------
    # MODE 2: CUSTOM CSV PREDICTION
    # -----------------------------------------------------
    with tab_custom_csv:
        st.markdown("""
        <div class="metric-card">
            <h4 style="color:#38bdf8; margin-top:0;">Mode 2: Custom CSV Batch Telemetry Prediction</h4>
            <p style="color:#cbd5e1; font-size:0.875rem; margin-bottom:0.75rem;">
                Upload engine sensor readings from a CSV or whitespace-delimited text file. 
                The system accepts:
            </p>
            <ul style="color:#cbd5e1; font-size:0.85rem; margin-bottom:0.75rem; line-height:1.6;">
                <li><strong>Original 26-column C-MAPSS format:</strong> <code>unit_id, cycle, setting_1..3, sensor_1..21</code> (with or without header).</li>
                <li><strong>Named column CSV:</strong> Any CSV containing the 25 required features (and optional <code>unit_id</code>).</li>
            </ul>
            <p style="color:#94a3b8; font-size:0.85rem; margin-bottom:0;">
                The pipeline validates the schema, identifies unique engines, isolates the latest observed cycle for each engine, 
                executes the saved ML model with strict feature ordering (excluding engine ID), and formats the results for export.
            </p>
        </div>
        """, unsafe_allow_html=True)

        col_up, col_samp = st.columns([3, 1])
        with col_up:
            uploaded_file = st.file_uploader(
                "Upload Engine Sensor Readings File (.csv, .txt)",
                type=["csv", "txt"],
                help="Upload a file matching the C-MAPSS 26-column schema or with matching feature column names"
            )
        with col_samp:
            try:
                _, sample_last = get_cached_test_data()
                sample_cols = ["unit_id", "cycle"] + [f"setting_{i}" for i in range(1, 4)] + [f"sensor_{i}" for i in range(1, 22)]
                sample_csv_data = sample_last.head(10)[sample_cols].to_csv(index=False)
                st.download_button(
                    label="📥 Download Sample CSV",
                    data=sample_csv_data,
                    file_name="engineguard_sample_fleet.csv",
                    mime="text/csv",
                    help="Download a 10-engine valid C-MAPSS telemetry sample to test the upload pipeline"
                )
            except Exception:
                pass

        if uploaded_file is not None:
            try:
                with st.spinner("Validating schema, selecting latest cycles, and predicting RUL..."):
                    result_df, summary = process_csv_and_predict(model, uploaded_file)

                st.success(
                    f"Validation successful! Processed {summary['total_rows_parsed']:,} records across "
                    f"{summary['unique_engines_evaluated']} engine units. Selected latest cycle per engine for inference."
                )

                # Batch KPI ribbon
                b1, b2, b3, b4 = st.columns(4)
                with b1:
                    st.metric("Total Engines Evaluated", summary["unique_engines_evaluated"])
                with b2:
                    st.metric("Mean Predicted RUL", f"{summary['mean_predicted_rul']:.1f} cycles")
                with b3:
                    st.metric("Critical Health", f"{summary['critical_count']} units")
                with b4:
                    st.metric("Nominal Fleet", f"{summary['normal_count']} units")

                # Distribution Chart
                hist_fig = px.histogram(
                    result_df,
                    x="predicted_RUL",
                    color="health_status",
                    color_discrete_map={"Critical": "#ef4444", "Warning": "#f59e0b", "Normal": "#10b981"},
                    nbins=20,
                    title="Fleet Remaining Useful Life Distribution (Latest Cycle Predictions)",
                    labels={"predicted_RUL": "Predicted RUL (cycles)", "count": "Engine Count"}
                )
                apply_dark_theme(hist_fig, height=300)
                st.plotly_chart(hist_fig, width="stretch")

                st.markdown("### Prediction Results Table")
                st.dataframe(result_df, width="stretch")

                # Download Results Button
                csv_buffer = io.StringIO()
                result_df.to_csv(csv_buffer, index=False)
                st.download_button(
                    label="📥 Download Prediction Results as CSV",
                    data=csv_buffer.getvalue(),
                    file_name="engineguard_custom_predictions.csv",
                    mime="text/csv",
                    help="Export the complete prediction results table with health classifications as a CSV file"
                )

            except Exception as e:
                st.error(f"Validation or Inference Error: {str(e)}")


# =========================================================
# PAGE 3: SENSOR EXPLORER
# =========================================================
elif page == "Sensor Explorer":
    st.markdown("""
    <div style="margin-bottom: 1.25rem;">
        <h2 style="color:#f8fafc; margin-bottom:0.25rem;">Engine Sensor Telemetry Explorer</h2>
        <p style="color:#94a3b8; margin-bottom:0;">
            Inspect sensor trends across operational cycles to observe degradation signatures across engine trajectories.
        </p>
    </div>
    """, unsafe_allow_html=True)

    data_source_opt = st.radio("Select Trajectory Dataset", ["Training Trajectories (Run to Failure)", "Test Trajectories (Truncated)"], horizontal=True)

    try:
        if "Training" in data_source_opt:
            df_traj = get_cached_train_data()
        else:
            df_traj, _ = get_cached_test_data()
    except FileNotFoundError as exc:
        st.error(
            f"### Dataset File Missing\n`{exc}`\n\n"
            "Ensure `train_FD001.txt`, `test_FD001.txt`, and `RUL_FD001.txt` are present in `data/raw/`."
        )
        st.stop()
    except Exception as exc:
        st.error(f"Failed to load sensor trajectory dataset: `{exc}`")
        st.stop()

    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        unit_choices = sorted(df_traj["unit_id"].unique().astype(int))
        chosen_unit = st.selectbox("Select Engine ID", unit_choices, index=0)
    with col2:
        sensor_list = [f"sensor_{i}" for i in range(1, 22)]
        chosen_sensor = st.selectbox("Select Sensor", sensor_list, index=1)
    with col3:
        st.markdown(f"""
        <div style="background:rgba(15,23,42,0.45); padding:10px 16px; border-radius:8px; border:1px solid rgba(56,189,248,0.18); margin-top:14px;">
            <strong style="color:#38bdf8;">{chosen_sensor}:</strong> {SENSOR_DESCRIPTIONS.get(chosen_sensor, 'Turbofan sensor')}
        </div>
        """, unsafe_allow_html=True)

    engine_data = df_traj[df_traj["unit_id"] == chosen_unit].sort_values("cycle")

    # Time series line chart
    trend_fig = px.line(
        engine_data,
        x="cycle",
        y=chosen_sensor,
        markers=True,
        title=f"{chosen_sensor} Telemetry Trend — Engine {chosen_unit}",
        labels={"cycle": "Operating Cycle", chosen_sensor: f"{chosen_sensor} Reading"}
    )
    trend_fig.update_traces(line_color="#38bdf8", marker=dict(size=4, color="#0284c7"))
    apply_dark_theme(trend_fig, height=360)
    st.plotly_chart(trend_fig, width="stretch")

    # Multi-sensor normalized view
    st.markdown("### Multi-Sensor Normalized Correlation View")
    multi_sensors = st.multiselect(
        "Compare Key Degradation Sensors (Normalized 0–1 Scale)",
        options=sensor_list,
        default=["sensor_2", "sensor_3", "sensor_4", "sensor_7", "sensor_11"]
    )
    if multi_sensors:
        norm_data = engine_data[["cycle"] + multi_sensors].copy()
        for s in multi_sensors:
            min_v, max_v = norm_data[s].min(), norm_data[s].max()
            if max_v > min_v:
                norm_data[s] = (norm_data[s] - min_v) / (max_v - min_v)
            else:
                norm_data[s] = 0.5
        
        multi_fig = px.line(
            norm_data,
            x="cycle",
            y=multi_sensors,
            title=f"Normalized Sensor Trajectories — Engine {chosen_unit}",
            labels={"cycle": "Operating Cycle", "value": "Normalized Value (0 to 1)", "variable": "Sensor"}
        )
        apply_dark_theme(multi_fig, height=360)
        st.plotly_chart(multi_fig, width="stretch")

    with st.expander("📄 Cycle-Wise Sensor Readings Table", expanded=False):
        st.dataframe(engine_data[["cycle"] + [f"setting_{i}" for i in range(1, 4)] + sensor_list], width="stretch")


# =========================================================
# PAGE 4: MODEL PERFORMANCE
# =========================================================
elif page == "Model Performance":
    st.markdown("""
    <div style="margin-bottom: 1.25rem;">
        <h2 style="color:#f8fafc; margin-bottom:0.25rem;">Model Performance & Scientific Evaluation</h2>
        <p style="color:#94a3b8; margin-bottom:0;">
            Benchmark metrics, cross-algorithm comparison, and official NASA C-MAPSS test set validation.
        </p>
    </div>
    """, unsafe_allow_html=True)

    m = metadata.get("official_test_metrics", {})
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Test MAE", f"{m.get('MAE', 13.02):.3f} cycles")
    with c2:
        st.metric("Test RMSE", f"{m.get('RMSE', 17.52):.3f} cycles")
    with c3:
        st.metric("Test R²", f"{m.get('R2', 0.809):.4f}")
    with c4:
        st.metric("Validation Protocol", "GroupSplit by Engine ID")

    st.markdown("---")

    col_val, col_scat = st.columns([1, 1])

    with col_val:
        st.markdown("### Model Comparison Table")
        val_path = ROOT / "outputs" / "reports" / "validation_model_comparison.csv"
        if val_path.exists():
            try:
                val_df = get_cached_csv(str(val_path))
                st.dataframe(val_df, width="stretch")

                bar_fig = px.bar(
                    val_df,
                    x="Model",
                    y="RMSE",
                    color="Model",
                    color_discrete_sequence=["#38bdf8", "#818cf8", "#94a3b8"],
                    title="Validation RMSE Comparison (Lower is Better)",
                    labels={"RMSE": "Validation RMSE (cycles)"}
                )
                apply_dark_theme(bar_fig, height=320)
                bar_fig.update_layout(showlegend=False)
                st.plotly_chart(bar_fig, width="stretch")
            except Exception as exc:
                st.error(f"Could not read validation comparison report: `{exc}`")
        else:
            st.info("Validation comparison report not found. Run `python -m src.train` to generate it.")

    pred_df = None
    pred_path = ROOT / "outputs" / "reports" / "official_test_predictions.csv"
    with col_scat:
        st.markdown("### Actual vs Predicted RUL (100 Test Engines)")
        if pred_path.exists():
            try:
                pred_df = get_cached_csv(str(pred_path)).copy()
                scat_fig = px.scatter(
                    pred_df,
                    x="actual_RUL",
                    y="predicted_RUL",
                    hover_data=["unit_id", "absolute_error"],
                    title="Actual RUL vs Predicted RUL (100 Test Engines)",
                    labels={"actual_RUL": "Benchmark Actual RUL (cycles)", "predicted_RUL": "Predicted RUL (cycles)"}
                )
                scat_fig.add_shape(
                    type="line",
                    x0=0, y0=0, x1=RUL_CAP, y1=RUL_CAP,
                    line=dict(color="#38bdf8", width=2, dash="dash")
                )
                scat_fig.update_traces(marker=dict(size=8, color="#f59e0b", opacity=0.85))
                apply_dark_theme(scat_fig, height=320)
                st.plotly_chart(scat_fig, width="stretch")
                st.caption("Dashed cyan diagonal represents ideal 1:1 prediction fidelity.")
            except Exception as exc:
                st.error(f"Could not read test predictions report: `{exc}`")
                pred_df = None
        else:
            st.info("Official test predictions report not found. Run `python -m src.train` to generate it.")

    if pred_df is not None:
        st.markdown("### Residual Error Distribution")
        pred_df["residual"] = pred_df["actual_RUL"] - pred_df["predicted_RUL"]
        err_fig = px.histogram(
            pred_df,
            x="residual",
            nbins=25,
            title="Residual Error Distribution (Actual RUL - Predicted RUL)",
            labels={"residual": "Residual Error (cycles)"},
            color_discrete_sequence=["#38bdf8"]
        )
        apply_dark_theme(err_fig, height=280)
        st.plotly_chart(err_fig, width="stretch")

        with st.expander("📋 Prediction Results Table (All 100 Official Test Engines)", expanded=False):
            st.dataframe(pred_df, width="stretch")


# =========================================================
# PAGE 5: ABOUT
# =========================================================
else:
    st.markdown("""
    <div style="margin-bottom: 1.25rem;">
        <h2 style="color:#f8fafc; margin-bottom:0.25rem;">About EngineGuard AI</h2>
        <p style="color:#94a3b8; margin-bottom:0;">
            Project objectives, dataset details, machine learning algorithms, technology stack, and academic limitations.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="metric-card">
        <h4 style="color:#38bdf8; margin-top:0;">Project Objective</h4>
        <p style="color:#cbd5e1; font-size:0.925rem; line-height:1.6;">
            The objective of <strong>EngineGuard AI</strong> is to build an end-to-end Machine Learning system for 
            predicting the <strong>Remaining Useful Life (RUL)</strong> of commercial aircraft turbofan engines from continuous 
            operational telemetry. Unplanned aircraft maintenance events cause severe operational disruptions, schedule delays, 
            and safety risks. By accurately anticipating equipment failure before functional breakdown, maintenance teams can transition 
            from costly scheduled or reactive maintenance to proactive condition-based maintenance.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col_a1, col_a2 = st.columns(2)
    with col_a1:
        st.markdown("""
        <div class="metric-card">
            <h4 style="color:#38bdf8; margin-top:0;">Dataset Details (NASA C-MAPSS)</h4>
            <ul style="color:#cbd5e1; font-size:0.875rem; line-height:1.6;">
                <li><strong>Origin:</strong> NASA Ames Prognostics Center of Excellence (PCoE), Commercial Modular Aero-Propulsion System Simulation.</li>
                <li><strong>Subset:</strong> FD001 (Sea Level, single operating condition, High-Pressure Compressor degradation).</li>
                <li><strong>Engines:</strong> 100 training engines (run to failure) and 100 test engines (truncated prior to failure).</li>
                <li><strong>Columns:</strong> 26 columns total (Engine ID, Cycle, 3 Operating Settings, 21 Sensors).</li>
                <li><strong>Benchmark Target:</strong> Piecewise linear degradation capped at <code>125 cycles</code>.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with col_a2:
        st.markdown("""
        <div class="metric-card">
            <h4 style="color:#38bdf8; margin-top:0;">Machine Learning Algorithms</h4>
            <ul style="color:#cbd5e1; font-size:0.875rem; line-height:1.6;">
                <li><strong>HistGradientBoostingRegressor:</strong> Selected best-performing model (validation RMSE 2.90, test R² 0.809). Utilizes histogram-binned gradient boosted decision trees.</li>
                <li><strong>Random Forest Regressor:</strong> Ensemble of 350 randomized trees evaluating non-linear feature splits.</li>
                <li><strong>Linear Regression:</strong> Baseline benchmark with StandardScaler and SimpleImputer.</li>
                <li><strong>Pipeline Integration:</strong> Scikit-learn Pipeline with median imputation for clean inference.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    col_b1, col_b2 = st.columns(2)
    with col_b1:
        st.markdown("""
        <div class="metric-card">
            <h4 style="color:#38bdf8; margin-top:0;">Technology Stack</h4>
            <ul style="color:#cbd5e1; font-size:0.875rem; line-height:1.6;">
                <li><strong>Python 3.13:</strong> Core computational language.</li>
                <li><strong>Pandas & NumPy:</strong> High-performance tabular telemetry processing.</li>
                <li><strong>Scikit-learn:</strong> Pipeline construction, ensemble modeling, GroupShuffleSplit.</li>
                <li><strong>Streamlit:</strong> Interactive web dashboard architecture.</li>
                <li><strong>Plotly:</strong> Interactive hardware-accelerated gauges, line charts, and scatter plots.</li>
                <li><strong>Joblib:</strong> Model serialization and persistent artifact loading.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with col_b2:
        st.markdown("""
        <div class="metric-card">
            <h4 style="color:#f59e0b; margin-top:0;">Project Limitations & Academic Integrity</h4>
            <ul style="color:#cbd5e1; font-size:0.875rem; line-height:1.6;">
                <li><strong>Synthetic Simulation Data:</strong> C-MAPSS is simulated thermodynamic data. Real engines operate under complex atmospheric, environmental, and mechanical stresses.</li>
                <li><strong>Single Regime Constraint:</strong> FD001 evaluates one flight condition; real operations involve multi-condition flight envelopes (FD002/FD004).</li>
                <li><strong>Non-Certified Status:</strong> Academic research demonstration prototype; strictly not certified for FAA/EASA flight clearance.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
