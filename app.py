"""
app.py — Indian House Price Prediction · Streamlit Dashboard
Run:  streamlit run app.py
"""

import os
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# ──────────────────────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Indian House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────────
# Custom CSS
# ──────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
/* ── header bar ── */
.main-header {
    background: linear-gradient(135deg, #1D9E75 0%, #0B6E4F 100%);
    padding: 2rem 2.5rem;
    border-radius: 14px;
    margin-bottom: 1.8rem;
    color: white;
    text-align: center;
}
.main-header h1 { font-size: 2.4rem; margin: 0; }
.main-header p  { font-size: 1.05rem; opacity: .88; margin: .4rem 0 0; }

/* ── segment badges ── */
.badge-budget   { background:#27ae60; color:#fff; padding:.35rem .9rem;
                    border-radius:8px; font-weight:700; font-size:1rem; }
.badge-mid      { background:#2980b9; color:#fff; padding:.35rem .9rem;
                    border-radius:8px; font-weight:700; font-size:1rem; }
.badge-luxury   { background:#8e44ad; color:#fff; padding:.35rem .9rem;
                    border-radius:8px; font-weight:700; font-size:1rem; }

/* ── metric card tweaks ── */
div[data-testid="stMetric"] {
    background: #f8f9fa;
    border: 1px solid #dee2e6;
    border-radius: 10px;
    padding: 1rem 1.4rem;
}

/* ── sidebar section headers ── */
.sidebar-section {
    font-weight: 700;
    font-size: 1.05rem;
    margin-top: 1rem;
    margin-bottom: .4rem;
    color: #0B6E4F;
}
</style>
    """,
    unsafe_allow_html=True,
)

# ──────────────────────────────────────────────────────────────────────────────
# Load artifacts
# ──────────────────────────────────────────────────────────────────────────────
ARTIFACT_DIR = "model_artifacts"


@st.cache_resource
def load_artifacts():
    """Load all saved training artifacts; returns a dict."""
    required = [
        "best_model.pkl",
        "label_encoders.pkl",
        "feature_cols.pkl",
        "category_options.pkl",
        "numeric_ranges.pkl",
        "metrics.pkl",
        "feature_importances.pkl",
    ]
    for fname in required:
        if not os.path.exists(os.path.join(ARTIFACT_DIR, fname)):
            return None  # signal caller to show error

    return {
        "model": joblib.load(os.path.join(ARTIFACT_DIR, "best_model.pkl")),
        "encoders": joblib.load(os.path.join(ARTIFACT_DIR, "label_encoders.pkl")),
        "feature_cols": joblib.load(os.path.join(ARTIFACT_DIR, "feature_cols.pkl")),
        "cat_options": joblib.load(os.path.join(ARTIFACT_DIR, "category_options.pkl")),
        "num_ranges": joblib.load(os.path.join(ARTIFACT_DIR, "numeric_ranges.pkl")),
        "metrics": joblib.load(os.path.join(ARTIFACT_DIR, "metrics.pkl")),
        "feat_imp": joblib.load(os.path.join(ARTIFACT_DIR, "feature_importances.pkl")),
    }


artifacts = load_artifacts()

if artifacts is None:
    st.error(
        "⚠️ Model artifacts not found!  \n"
        "Run **`python train_model.py`** first to train the model and generate artifacts."
    )
    st.stop()

model = artifacts["model"]
label_encoders = artifacts["encoders"]
feature_cols = artifacts["feature_cols"]
cat_options = artifacts["cat_options"]
num_ranges = artifacts["num_ranges"]
metrics = artifacts["metrics"]
feat_imp = artifacts["feat_imp"]

# ──────────────────────────────────────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="main-header">
        <h1>🏠 Indian House Price Predictor</h1>
        <p>Enter property details on the left and get an instant AI-powered price estimate</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ──────────────────────────────────────────────────────────────────────────────
# Sidebar — inputs
# ──────────────────────────────────────────────────────────────────────────────
st.sidebar.markdown("## 🔧 Property Details")

user_input: dict = {}

# ── Location ──
st.sidebar.markdown('<p class="sidebar-section">📍 Location</p>', unsafe_allow_html=True)
if "State" in cat_options:
    user_input["State"] = st.sidebar.selectbox("State", cat_options["State"])
if "City" in cat_options:
    user_input["City"] = st.sidebar.selectbox("City", cat_options["City"])
if "Locality" in cat_options:
    user_input["Locality"] = st.sidebar.selectbox("Locality", cat_options["Locality"])

# ── Property ──
st.sidebar.markdown('<p class="sidebar-section">🏗️ Property</p>', unsafe_allow_html=True)
if "Property_Type" in cat_options:
    user_input["Property_Type"] = st.sidebar.selectbox(
        "Property Type", cat_options["Property_Type"]
    )
if "BHK" in num_ranges:
    r = num_ranges["BHK"]
    user_input["BHK"] = st.sidebar.slider("BHK", r["min"], r["max"], r["median"])
if "Size_in_SqFt" in num_ranges:
    r = num_ranges["Size_in_SqFt"]
    user_input["Size_in_SqFt"] = st.sidebar.slider(
        "Size (sq ft)", r["min"], r["max"], r["median"]
    )
if "Facing" in cat_options:
    user_input["Facing"] = st.sidebar.selectbox("Facing", cat_options["Facing"])

# ── Building ──
st.sidebar.markdown('<p class="sidebar-section">🏢 Building</p>', unsafe_allow_html=True)
if "Year_Built" in num_ranges:
    r = num_ranges["Year_Built"]
    user_input["Year_Built"] = st.sidebar.slider(
        "Year Built", r["min"], r["max"], r["median"]
    )
if "Floor_No" in num_ranges:
    r = num_ranges["Floor_No"]
    user_input["Floor_No"] = st.sidebar.slider("Floor No", r["min"], r["max"], r["median"])
if "Total_Floors" in num_ranges:
    r = num_ranges["Total_Floors"]
    user_input["Total_Floors"] = st.sidebar.slider(
        "Total Floors", r["min"], r["max"], r["median"]
    )
if "Age_of_Property" in num_ranges:
    r = num_ranges["Age_of_Property"]
    user_input["Age_of_Property"] = st.sidebar.slider(
        "Age of Property (yrs)", r["min"], r["max"], r["median"]
    )
if "Furnished_Status" in cat_options:
    user_input["Furnished_Status"] = st.sidebar.selectbox(
        "Furnished Status", cat_options["Furnished_Status"]
    )

# ── Amenities ──
st.sidebar.markdown(
    '<p class="sidebar-section">🌟 Amenities & Access</p>', unsafe_allow_html=True
)
if "Nearby_Schools" in num_ranges:
    r = num_ranges["Nearby_Schools"]
    user_input["Nearby_Schools"] = st.sidebar.slider(
        "Nearby Schools", r["min"], r["max"], r["median"]
    )
if "Nearby_Hospitals" in num_ranges:
    r = num_ranges["Nearby_Hospitals"]
    user_input["Nearby_Hospitals"] = st.sidebar.slider(
        "Nearby Hospitals", r["min"], r["max"], r["median"]
    )
if "Public_Transport_Accessibility" in cat_options:
    user_input["Public_Transport_Accessibility"] = st.sidebar.selectbox(
        "Public Transport", cat_options["Public_Transport_Accessibility"]
    )
if "Parking_Space" in cat_options:
    user_input["Parking_Space"] = st.sidebar.selectbox(
        "Parking Space", cat_options["Parking_Space"]
    )
if "Security" in cat_options:
    user_input["Security"] = st.sidebar.selectbox("Security", cat_options["Security"])
if "Amenities" in cat_options:
    user_input["Amenities"] = st.sidebar.selectbox("Amenities", cat_options["Amenities"])

# ── Ownership ──
st.sidebar.markdown('<p class="sidebar-section">👤 Ownership</p>', unsafe_allow_html=True)
if "Owner_Type" in cat_options:
    user_input["Owner_Type"] = st.sidebar.selectbox("Owner Type", cat_options["Owner_Type"])
if "Availability_Status" in cat_options:
    user_input["Availability_Status"] = st.sidebar.selectbox(
        "Availability", cat_options["Availability_Status"]
    )

# ──────────────────────────────────────────────────────────────────────────────
# Prediction logic
# ──────────────────────────────────────────────────────────────────────────────


def predict(features_dict: dict) -> float:
    """Run the model and return predicted price in Lakhs."""
    input_df = pd.DataFrame([features_dict])
    for col in input_df.select_dtypes(include="object").columns:
        if col in label_encoders:
            try:
                input_df[col] = label_encoders[col].transform(input_df[col].astype(str))
            except ValueError:
                input_df[col] = 0  # unseen category fallback
    input_df = input_df.reindex(columns=feature_cols, fill_value=0)
    log_pred = model.predict(input_df)[0]
    return float(np.expm1(log_pred))


# ──────────────────────────────────────────────────────────────────────────────
# Main area
# ──────────────────────────────────────────────────────────────────────────────
predict_btn = st.sidebar.button("🔮 Predict Price", use_container_width=True, type="primary")

col_result, col_chart = st.columns([1, 1], gap="large")

if predict_btn:
    price = predict(user_input)

    # ── left column: result ──
    with col_result:
        st.markdown("### 💰 Prediction Result")
        st.metric(label="Estimated Price", value=f"₹ {price:,.2f} Lakhs")

        if price < 100:
            segment, badge_cls = "Budget", "badge-budget"
        elif price < 300:
            segment, badge_cls = "Mid-Range", "badge-mid"
        else:
            segment, badge_cls = "Luxury", "badge-luxury"

        st.markdown(
            f'**Segment:** <span class="{badge_cls}">{segment}</span>',
            unsafe_allow_html=True,
        )

        st.divider()

        st.markdown("#### 📋 Your Inputs")
        display_df = pd.DataFrame(
            {"Feature": list(user_input.keys()), "Value": list(user_input.values())}
        )
        st.dataframe(display_df, use_container_width=True, hide_index=True)

    # ── right column: chart ──
    with col_chart:
        st.markdown("### 📊 Top Feature Importances")
        fig, ax = plt.subplots(figsize=(7, 5))
        top10 = feat_imp.head(10)
        bars = ax.barh(
            top10.index[::-1],
            top10.values[::-1],
            color="#1D9E75",
            edgecolor="white",
            linewidth=0.8,
        )
        ax.set_xlabel("Importance Score", fontsize=11)
        ax.set_title("What drives house prices?", fontsize=13, fontweight="bold")
        ax.tick_params(axis="y", labelsize=10)
        fig.tight_layout()
        st.pyplot(fig)

        st.divider()

        st.markdown("#### 🏆 Model Performance")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("MAE", f"{metrics['MAE']} L")
        m2.metric("RMSE", f"{metrics['RMSE']} L")
        m3.metric("R²", f"{metrics['R2']}")
        m4.metric("CV R²", f"{metrics['CV_R2']}")

else:
    st.info("👈 Configure property details in the sidebar and click **Predict Price**.")

# ──────────────────────────────────────────────────────────────────────────────
# Footer
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center; opacity:.6;'>Indian House Price Prediction · ML Course Project · "
    "By Shivam Indore</p>",
    unsafe_allow_html=True,
)
