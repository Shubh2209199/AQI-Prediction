"""
streamlit_app.py
=================
Air Quality Index (AQI) Prediction System — Streamlit Web Application

Run locally with:
    streamlit run streamlit_app.py

Expects these artifacts in the SAME folder as this script
(produced by the companion notebook, AQI_Prediction_System.ipynb):
    - model.pkl              (trained Random Forest Regressor)
    - scaler.pkl              (StandardScaler fitted on training features)
    - encoder.pkl             (LabelEncoder fitted on City)
    - feature_columns.json    (ordered feature list used at training time)
"""

import json
from datetime import datetime, date

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

# --------------------------------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="AQI Prediction System",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# CONSTANTS
# --------------------------------------------------------------------------
AQI_CATEGORIES = [
    (0, 50, "Good", "#00C853", "Air quality is satisfactory; little to no risk."),
    (50, 100, "Satisfactory", "#9CCC65", "Minor breathing discomfort to sensitive people."),
    (100, 200, "Moderate", "#FFEB3B", "Breathing discomfort to people with lung disease, children, and older adults."),
    (200, 300, "Poor", "#FF9800", "Breathing discomfort to most people on prolonged exposure."),
    (300, 400, "Very Poor", "#F44336", "Respiratory illness on prolonged exposure."),
    (400, 501, "Severe", "#7B1FA2", "Affects healthy people; seriously impacts those with existing diseases."),
]

RECOMMENDATIONS = {
    "Severe": [
        "Issue a public health advisory; avoid outdoor activity",
        "Activate emergency traffic restrictions (e.g., odd-even vehicle scheme)",
        "Pause construction/demolition activity temporarily",
        "Deploy smog towers / anti-smog water sprinkling in pollution hotspots",
    ],
    "Very Poor": [
        "Restrict heavy diesel vehicle entry into the city core",
        "Increase public transport frequency to reduce private vehicle use",
        "Issue advisories for sensitive groups (children, elderly, asthmatics)",
    ],
    "Poor": [
        "Promote car-pooling and EV adoption incentives",
        "Strengthen industrial emission monitoring and enforcement",
        "Increase urban green cover and roadside plantation",
    ],
    "Moderate": [
        "Continue routine air quality monitoring",
        "Encourage public transport and cycling as default commute options",
    ],
    "Satisfactory": [
        "Maintain current air quality management practices",
        "Use current conditions as a baseline for long-term sustainability planning",
    ],
    "Good": [
        "Maintain current air quality management practices",
        "Use current conditions as a baseline for long-term sustainability planning",
    ],
}

RISK_LEVEL = {
    "Good": "Low", "Satisfactory": "Low", "Moderate": "Moderate",
    "Poor": "High", "Very Poor": "Very High", "Severe": "Severe",
}


# --------------------------------------------------------------------------
# CACHED LOADERS
# --------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    """Load model, scaler, encoder, and feature metadata once per session."""
    try:
        model = joblib.load("model.pkl")
        scaler = joblib.load("scaler.pkl")
        encoder = joblib.load("encoder.pkl")
        with open("feature_columns.json") as f:
            meta = json.load(f)
        return model, scaler, encoder, meta, None
    except FileNotFoundError as e:
        return None, None, None, None, str(e)


def aqi_category(aqi_value: float):
    for low, high, label, color, desc in AQI_CATEGORIES:
        if low <= aqi_value < high:
            return label, color, desc
    return "Severe", "#7B1FA2", AQI_CATEGORIES[-1][4]


def build_features(city, pm25, pm10, target_date, city_encoder, feature_cols):
    """Build a single-row feature DataFrame matching training-time schema."""
    city_code = city_encoder.transform([city])[0]
    dt = pd.Timestamp(target_date)
    row = {
        "PM2.5": pm25,
        "PM10": pm10,
        "City_encoded": city_code,
        "Year": dt.year,
        "Month": dt.month,
        "Day": dt.day,
        "DayOfWeek": dt.dayofweek,
        "Quarter": dt.quarter,
        "IsWeekend": int(dt.dayofweek >= 5),
        "DayOfYear": dt.dayofyear,
        "Month_sin": np.sin(2 * np.pi * dt.month / 12),
        "Month_cos": np.cos(2 * np.pi * dt.month / 12),
        "PM_ratio": pm25 / (pm10 + 1e-5),
        "PM_sum": pm25 + pm10,
    }
    return pd.DataFrame([row])[feature_cols]


# --------------------------------------------------------------------------
# LOAD ARTIFACTS
# --------------------------------------------------------------------------
model, scaler, city_encoder, meta, load_error = load_artifacts()

if load_error:
    st.error(
        "⚠️ Could not load model artifacts. Make sure `model.pkl`, `scaler.pkl`, "
        "`encoder.pkl`, and `feature_columns.json` are in the same folder as "
        "this script (run the companion notebook first to generate them)."
    )
    st.code(load_error)
    st.stop()

FEATURE_COLS = meta["feature_cols"]
BEST_MODEL_NAME = meta.get("best_model", "Random Forest")
CITIES = sorted(city_encoder.classes_.tolist())

# --------------------------------------------------------------------------
# SIDEBAR — USER INPUTS
# --------------------------------------------------------------------------
with st.sidebar:
    st.title("🌫️ AQI Predictor")
    st.divider()

    st.subheader("Input Parameters")
    city = st.selectbox("City", CITIES, index=0)
    pm25 = st.slider("PM2.5 (µg/m³)", min_value=0.0, max_value=500.0, value=150.0, step=1.0)
    pm10 = st.slider("PM10 (µg/m³)", min_value=0.0, max_value=600.0, value=200.0, step=1.0)
    target_date = st.date_input("Date", value=date.today())

    st.divider()
    predict_clicked = st.button("🔍 Predict AQI", use_container_width=True, type="primary")

    st.divider()
    st.caption(
        "Dataset: daily PM2.5/PM10/AQI records (2015–2024) across "
        f"{len(CITIES)} Indian cities."
    )

# --------------------------------------------------------------------------
# MAIN PAGE — TABS
# --------------------------------------------------------------------------
st.title("Air Quality Prediction System")
st.caption("Predict AQI, assess pollution risk, and get sustainability recommendations.")

tab_predict, tab_trends, tab_forecast, tab_about = st.tabs(
    ["🔮 Prediction", "📊 Trend Dashboard", "📅 Future Forecast", "ℹ️ About"]
)

# ================= TAB 1: PREDICTION =================
with tab_predict:
    if predict_clicked or "last_prediction" in st.session_state:
        if predict_clicked:
            feat = build_features(city, pm25, pm10, target_date, city_encoder, FEATURE_COLS)
            pred_aqi = float(model.predict(feat)[0])
            pred_aqi = float(np.clip(pred_aqi, 0, 500))
            category, color, desc = aqi_category(pred_aqi)
            st.session_state["last_prediction"] = {
                "city": city, "pm25": pm25, "pm10": pm10,
                "date": str(target_date), "aqi": round(pred_aqi, 2),
                "category": category, "color": color, "desc": desc,
            }

        result = st.session_state["last_prediction"]

        col1, col2, col3 = st.columns([1, 1, 1])
        with col1:
            st.metric("Predicted AQI", f"{result['aqi']:.1f}")
        with col2:
            st.markdown(
                f"<div style='padding:10px;border-radius:8px;background-color:{result['color']}33;"
                f"border-left:5px solid {result['color']};'>"
                f"<b>Category:</b> {result['category']}</div>",
                unsafe_allow_html=True,
            )
        with col3:
            risk = RISK_LEVEL.get(result["category"], "Moderate")
            st.markdown(
                f"<div style='padding:10px;border-radius:8px;background-color:{result['color']}33;"
                f"border-left:5px solid {result['color']};'>"
                f"<b>Pollution Risk:</b> {risk}</div>",
                unsafe_allow_html=True,
            )

        st.info(result["desc"])

        # Gauge chart
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=result["aqi"],
            title={"text": f"AQI — {result['city']} on {result['date']}"},
            gauge={
                "axis": {"range": [0, 500]},
                "bar": {"color": result["color"]},
                "steps": [
                    {"range": [0, 50], "color": "#C8E6C9"},
                    {"range": [50, 100], "color": "#DCEDC8"},
                    {"range": [100, 200], "color": "#FFF9C4"},
                    {"range": [200, 300], "color": "#FFE0B2"},
                    {"range": [300, 400], "color": "#FFCDD2"},
                    {"range": [400, 500], "color": "#E1BEE7"},
                ],
            },
        ))
        fig.update_layout(height=350, margin=dict(t=50, b=10))
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("🌱 Sustainability Recommendations")
        for tip in RECOMMENDATIONS.get(result["category"], []):
            st.markdown(f"- {tip}")

        # Download report
        report_text = (
            f"AQI PREDICTION REPORT\n"
            f"======================\n"
            f"City: {result['city']}\n"
            f"Date: {result['date']}\n"
            f"PM2.5: {result['pm25']} µg/m³\n"
            f"PM10: {result['pm10']} µg/m³\n"
            f"Predicted AQI: {result['aqi']}\n"
            f"Category: {result['category']}\n"
            f"Risk Level: {risk}\n\n"
            f"Recommendations:\n" + "\n".join(f"- {t}" for t in RECOMMENDATIONS.get(result["category"], []))
        )
        st.download_button(
            "⬇️ Download Prediction Report",
            data=report_text,
            file_name=f"AQI_Report_{result['city']}_{result['date']}.txt",
            mime="text/plain",
        )
    else:
        st.info("👈 Set your inputs in the sidebar and click **Predict AQI** to get started.")

# ================= TAB 2: TREND DASHBOARD =================
with tab_trends:
    st.subheader("AQI Sensitivity to Pollutant Levels")
    st.caption(f"How predicted AQI for **{city}** changes as PM2.5 / PM10 vary (date fixed at {target_date}).")

    pm25_range = np.linspace(0, 500, 40)
    sweep_rows = []
    for v in pm25_range:
        feat = build_features(city, v, pm10, target_date, city_encoder, FEATURE_COLS)
        sweep_rows.append({"PM2.5": v, "Predicted AQI": float(model.predict(feat)[0])})
    sweep_df = pd.DataFrame(sweep_rows)

    pm10_range = np.linspace(0, 600, 40)
    sweep_rows2 = []
    for v in pm10_range:
        feat = build_features(city, pm25, v, target_date, city_encoder, FEATURE_COLS)
        sweep_rows2.append({"PM10": v, "Predicted AQI": float(model.predict(feat)[0])})
    sweep_df2 = pd.DataFrame(sweep_rows2)

    c1, c2 = st.columns(2)
    with c1:
        fig1 = px.line(sweep_df, x="PM2.5", y="Predicted AQI", title="AQI vs PM2.5 (PM10 fixed)")
        fig1.add_vline(x=pm25, line_dash="dash", line_color="red")
        st.plotly_chart(fig1, use_container_width=True)
    with c2:
        fig2 = px.line(sweep_df2, x="PM10", y="Predicted AQI", title="AQI vs PM10 (PM2.5 fixed)", color_discrete_sequence=["darkorange"])
        fig2.add_vline(x=pm10, line_dash="dash", line_color="red")
        st.plotly_chart(fig2, use_container_width=True)


# ================= TAB 3: FUTURE FORECAST =================
with tab_forecast:
    st.subheader(f"Future AQI Forecast — {city}")
    st.caption(
        "Forecast assumes pollutant levels persist near your current input "
        "values"
    )

    horizons = {"Next Day": 1, "Next Week": 7, "Next Month": 30}
    forecast_rows = []
    base_date = pd.Timestamp(target_date)
    for label, days_ahead in horizons.items():
        future_date = base_date + pd.Timedelta(days=days_ahead)
        feat = build_features(city, pm25, pm10, future_date, city_encoder, FEATURE_COLS)
        pred = float(np.clip(model.predict(feat)[0], 0, 500))
        cat, color, _ = aqi_category(pred)
        forecast_rows.append({"Horizon": label, "Date": future_date.date(), "Predicted AQI": round(pred, 1), "Category": cat})

    forecast_df = pd.DataFrame(forecast_rows)
    st.dataframe(forecast_df, use_container_width=True, hide_index=True)

    # 30-day trend line
    days = list(range(1, 31))
    trend_preds = []
    for d in days:
        future_date = base_date + pd.Timedelta(days=d)
        feat = build_features(city, pm25, pm10, future_date, city_encoder, FEATURE_COLS)
        trend_preds.append(float(np.clip(model.predict(feat)[0], 0, 500)))

    trend_df = pd.DataFrame({"Day": days, "Predicted AQI": trend_preds})
    fig4 = px.line(trend_df, x="Day", y="Predicted AQI", title="30-Day Forward AQI Trend", markers=True)
    fig4.add_hline(y=100, line_dash="dot", line_color="green", annotation_text="Satisfactory threshold")
    fig4.add_hline(y=300, line_dash="dot", line_color="red", annotation_text="Poor threshold")
    st.plotly_chart(fig4, use_container_width=True)

    high_risk = forecast_df[forecast_df["Category"].isin(["Poor", "Very Poor", "Severe"])]
    if not high_risk.empty:
        st.warning(f"⚠️ {len(high_risk)} high-risk period(s) detected in this forecast window.")
        for _, r in high_risk.iterrows():
            st.markdown(f"- **{r['Horizon']}** ({r['Date']}): AQI {r['Predicted AQI']} — *{r['Category']}*")
    else:
        st.success("✅ No high-risk pollution periods detected in this forecast window.")

# ================= TAB 4: ABOUT =================
with tab_about:
    st.markdown(f"""
**How predictions work:**
1. You provide City, PM2.5, PM10, and a Date.
2. The app derives the same engineered features used during training
   (date decomposition, cyclical month encoding, PM interaction terms).
3. The trained Random Forest Regressor predicts AQI from these features.
4. The AQI is mapped to a standard category (Good → Severe) and matched
   with sustainability recommendations.
""")
