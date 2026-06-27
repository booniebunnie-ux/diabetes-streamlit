import streamlit as st
import pandas as pd
import joblib

# Page setup
st.set_page_config(page_title="Diabetes Progression Predictor", page_icon="🩺", layout="wide")

# Load the trained model + feature names
saved = joblib.load("diabetes_model.pkl")
model = saved["model"]
features = saved["features"]

# Friendly names for the cryptic feature codes
labels = {
    "age": "Age", "sex": "Sex", "bmi": "Body Mass Index (BMI)", "bp": "Blood Pressure",
    "s1": "Total Cholesterol", "s2": "LDL (bad cholesterol)", "s3": "HDL (good cholesterol)",
    "s4": "Cholesterol Ratio", "s5": "Triglycerides", "s6": "Blood Sugar",
}

# Header
st.title("🩺 Diabetes Progression Predictor")
st.markdown("Adjust a patient's measurements to predict how much their diabetes may **progress over the next year**.")

with st.expander("ℹ️ About this app"):
    st.write(
        "This model predicts a diabetes *progression score* (roughly 25–350) one year ahead. "
        "Higher means more progression. Note: inputs are pre-normalised research values, so this is "
        "a demonstration of ML deployment, not a clinical tool."
    )

st.divider()

# Sidebar inputs with friendly labels
st.sidebar.header("Patient Measurements")
inputs = {}
for f in features:
    inputs[f] = st.sidebar.slider(labels.get(f, f), -0.2, 0.2, 0.0, 0.001)

# Predict
if st.sidebar.button("🔮 Predict", use_container_width=True):
    pred_df = pd.DataFrame([inputs])
    score = float(model.predict(pred_df[features])[0])

    # Colour-coded interpretation
    if score < 100:
        level, colour, emoji = "Low", "green", "🟢"
    elif score < 200:
        level, colour, emoji = "Moderate", "orange", "🟡"
    else:
        level, colour, emoji = "High", "red", "🔴"

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Predicted Progression Score", f"{score:.0f}")
    with col2:
        st.markdown(f"### {emoji} :{colour}[{level} progression]")

    # Simple visual bar (scale 0–350)
    st.progress(min(score / 350, 1.0))
    st.caption("Scale: 0 (no progression) → 350 (high progression)")
else:
    st.info("👈 Adjust the sliders in the sidebar, then click **Predict**.")