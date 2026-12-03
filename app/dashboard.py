import streamlit as st
import pandas as pd
import joblib

# Load saved model
saved = joblib.load("models/final_model.pkl")

model = saved["model"]
threshold = saved["threshold"]
features = saved["features"]

# Page settings
st.set_page_config(
    page_title="Predictive Maintenance",
    page_icon="⚙️",
    layout="wide"
)

st.title("⚙️ AI-Based Predictive Maintenance System")

st.write(
    "Predict possible machine failures using machine operating conditions."
)

st.info(f"Prediction threshold: {threshold:.2f}")

st.subheader("Enter Machine Details")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        air_temp = st.number_input(
            "Air Temperature (K)",  min_value=250.0,
            max_value=350.0, value=300.0
        )

        process_temp = st.number_input(
            "Process Temperature (K)",
            min_value=250.0, max_value=400.0, value=310.0
        )

        rotational_speed = st.number_input(
            "Rotational Speed (rpm)",
            min_value=0, max_value=5000, value=1500
        )

        torque = st.number_input(
            "Torque (Nm)", min_value=0.0,
            max_value=200.0, value=40.0
        )

    with col2:
        tool_wear = st.number_input(
            "Tool Wear (min)",
            min_value=0, max_value=300, value=100
        )

        machine_type = st.selectbox(
            "Machine Type", ["H", "L", "M"]
        )

    submitted = st.form_submit_button("Predict Machine Status")

if submitted:

    input_data = pd.DataFrame([{
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": rotational_speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear,
        "Type_L": int(machine_type == "L"),
        "Type_M": int(machine_type == "M")
    }])

    input_data = input_data[features]

    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result")

    st.metric(
        "Failure Probability",
        f"{probability * 100:.2f}%"
    )

    if probability >= threshold:
        st.error("⚠️ Possible Machine Failure Detected!")
        st.warning("Machine inspection is recommended.")
    else:
        st.success("✅ Machine is Predicted to be Normal.")

    st.progress(float(probability))
