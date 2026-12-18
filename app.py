
import streamlit as st
import pandas as pd
import joblib

# 1. Page title
st.title("🚇 Metro Train Predictive Maintenance")
st.write("Predict possible metro train compressor failure using ANN.")

# 2. Load trained model
data = joblib.load("metro_ann_model.pkl")

model = data["model"]
features = data["features"]
defaults = data["defaults"]

# 3. Get sensor inputs
st.subheader("Enter Sensor Readings")

values = {}

for feature in features:
    values[feature] = st.number_input(
        feature,
        value=float(defaults[feature])
    )

# 4. Predict
if st.button("Predict"):

    input_data = pd.DataFrame(
        [values],
        columns=features
    )

    prediction = model.predict(input_data)

    # 5. Display output
    st.subheader("Prediction Result")

    if prediction[0] == 1:
        st.error("⚠️ Potential Failure - Maintenance Required")

    else:
        st.success("✅ Normal - No Failure Detected")

