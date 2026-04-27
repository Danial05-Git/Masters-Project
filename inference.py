import streamlit as st
import pandas as pd
import numpy as np
import joblib
import warnings
import os

# 🔕 Suppress warnings
warnings.filterwarnings("ignore")

# 🎨 Page Config
st.set_page_config(
    page_title="XGBoost Inference",
    layout="wide",
)

st.title("🔍Intrusion Detection System of Web Applications")

# 📦 Load Models (cached)
@st.cache_resource
def load_models():
    model = joblib.load("XGBoost_BEST.pkl")
    scaler = joblib.load("XGBoost_scaler.pkl")
    encoder = joblib.load("XGBoost_encoder.pkl")
    return model, scaler, encoder

model, scaler, le = load_models()

st.success("✅ Models Loaded Successfully")

# 📂 File Selection
st.sidebar.header("📂 Input Data")

file_option = st.sidebar.radio(
    "Choose input source:",
    ["Use default file (ids_test.csv)", "Upload CSV"]
)

if file_option == "Upload CSV":
    uploaded_file = st.sidebar.file_uploader("Upload CSV file", type=["csv"])
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
    else:
        st.warning("⚠️ Please upload a CSV file")
        st.stop()
else:
    if os.path.exists("ids_test.csv"):
        df = pd.read_csv("ids_test.csv")
    else:
        st.error("❌ ids_test.csv not found in project folder")
        st.stop()

# ✅ Clean column names
df.columns = df.columns.str.strip()

st.write(f"📊 **Dataset Shape:** {df.shape}")

# 🎯 Feature Separation
if "Label" in df.columns:
    X = df.drop(columns=["Label"])
else:
    X = df.copy()

# 🔍 Ensure numeric
X = X.apply(pd.to_numeric, errors='coerce').fillna(0)

# 🔘 Run Prediction Button
if st.button("🚀 Run Prediction"):

    # 🔄 Scale
    X_scaled = scaler.transform(X)

    # 🔮 Predict
    preds = model.predict(X_scaled)
    pred_labels = le.inverse_transform(preds)

    # 📊 Add predictions
    df["Prediction"] = pred_labels

    st.success("✅ Prediction Completed")

    # 🔍 Show Data
    st.subheader("🔍 Prediction Results")
    st.dataframe(df.head(20), use_container_width=True)

    # 📊 Distribution
    st.subheader("📊 Prediction Distribution")
    dist = df["Prediction"].value_counts().reset_index()
    dist.columns = ["Class", "Count"]

    st.dataframe(dist, use_container_width=True)

    # 📈 Optional Chart
    st.bar_chart(dist.set_index("Class"))

    # 💾 Download
    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Download Predictions",
        data=csv,
        file_name="ids_predictions.csv",
        mime="text/csv"
    )