import streamlit as st
import pandas as pd
import numpy as np
import pickle

# --------------------------------------------------
# Page Config
# --------------------------------------------------
st.set_page_config(
    page_title="Stress Level Prediction App",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Stress Level Prediction System")
st.markdown("Predict stress levels using a trained Machine Learning model")

# --------------------------------------------------
# Load Model
# --------------------------------------------------
@st.cache_resource
def load_model():
    with open("stress__.pkl", "rb") as f:
        model = pickle.load(f)
    return model

model = load_model()

# --------------------------------------------------
# Sidebar
# --------------------------------------------------
st.sidebar.header("📌 Navigation")
option = st.sidebar.radio(
    "Select Option",
    ["Single Prediction", "Batch Prediction", "EDA (Optional)", "Model Info"]
)

# --------------------------------------------------
# Feature Names (IMPORTANT)
# Must match training dataset
# --------------------------------------------------
FEATURES = [
    "anxiety_level",
    "self_esteem",
    "mental_health_history",
    "depression",
    "headache",
    "blood_pressure",
    "sleep_quality",
    "breathing_problem",
    "noise_level",
    "living_conditions",
    "safety",
    "basic_needs",
    "academic_performance",
    "study_load",
    "teacher_student_relationship",
    "future_career_concerns",
    "social_support",
    "peer_pressure",
    "extracurricular_activities",
    "bullying"
]

# --------------------------------------------------
# Single Prediction
# --------------------------------------------------
if option == "Single Prediction":
    st.subheader("🎯 Single Stress Prediction")

    col1, col2, col3 = st.columns(3)
    inputs = {}

    for i, feature in enumerate(FEATURES):
        if i % 3 == 0:
            inputs[feature] = col1.number_input(feature, 0.0, 10.0, 5.0)
        elif i % 3 == 1:
            inputs[feature] = col2.number_input(feature, 0.0, 10.0, 5.0)
        else:
            inputs[feature] = col3.number_input(feature, 0.0, 10.0, 5.0)

    if st.button("🔮 Predict Stress Level"):
        input_df = pd.DataFrame([inputs])
        prediction = model.predict(input_df)[0]

        st.success(f"✅ Predicted Stress Level: **{prediction}**")

        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(input_df)
            st.write("📊 Prediction Probability:")
            st.dataframe(pd.DataFrame(proba, columns=model.classes_))

# --------------------------------------------------
# Batch Prediction
# --------------------------------------------------
elif option == "Batch Prediction":
    st.subheader("📂 Batch Prediction (CSV Upload)")

    file = st.file_uploader("Upload CSV file", type=["csv"])

    if file:
        df = pd.read_csv(file)
        st.write("📄 Uploaded Data Preview")
        st.dataframe(df.head())

        if all(col in df.columns for col in FEATURES):
            preds = model.predict(df[FEATURES])
            df["Predicted_Stress_Level"] = preds

            st.success("✅ Prediction Completed")
            st.dataframe(df.head())

            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇ Download Predictions",
                csv,
                "stress_predictions.csv",
                "text/csv"
            )
        else:
            st.error("❌ Uploaded CSV does not match required features")

# --------------------------------------------------
# EDA Section
# --------------------------------------------------
elif option == "EDA (Optional)":
    st.subheader("📊 Exploratory Data Analysis")

    try:
        df = pd.read_csv("StressLevelDataset.csv")

        st.write("Dataset Shape:", df.shape)
        st.dataframe(df.head())

        st.write("📈 Stress Level Distribution")
        st.bar_chart(df["stress_level"].value_counts())

        st.write("📉 Correlation Heatmap")
        st.dataframe(df.corr())

    except:
        st.warning("Dataset file not found for EDA")

# --------------------------------------------------
# Model Info
# --------------------------------------------------
else:
    st.subheader("ℹ Model Information")

    st.write("**Model Type:**", type(model).__name__)
    st.write("**Number of Features:**", len(FEATURES))
    st.write("**Target Variable:** stress_level")

    if hasattr(model, "feature_importances_"):
        st.write("📌 Feature Importance")
        imp_df = pd.DataFrame({
            "Feature": FEATURES,
            "Importance": model.feature_importances_
        }).sort_values(by="Importance", ascending=False)

        st.dataframe(imp_df)