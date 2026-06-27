import streamlit as st
import pandas as pd
import joblib

# Load the trained model + feature names
saved = joblib.load("diabetes_model.pkl")
model = saved["model"]
features = saved["features"]

st.title("🩺 Diabetes Progression Predictor")
st.write("Enter patient measurements to predict disease progression over the next year.")

st.sidebar.header("Patient Measurements")

# These are the 10 normalised features. Sliders range small (data is pre-scaled).
inputs = {}
for f in features:
    inputs[f] = st.sidebar.slider(f, -0.2, 0.2, 0.0, 0.001)

if st.sidebar.button("Predict"):
    pred_df = pd.DataFrame([inputs])
    prediction = model.predict(pred_df[features])[0]
    st.subheader("Predicted Progression Score")
    st.metric(label="Disease progression (1 year)", value=f"{prediction:.1f}")
    st.caption("Higher = more progression. Typical range ~25–350.")
else:
    st.info("👈 Adjust the sliders and click Predict.")