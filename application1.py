import streamlit as st
import numpy as np
import onnxruntime as ort

@st.cache_resource
def load_model(model_path):
    return ort.InferenceSession(model_path)

# استخدم raw string مع مسار كامل في ويندوز
knn_model = load_model(r"C:\Users\User\knn_fr\knn.onnx")
rf_model = load_model(r"C:\Users\User\knn_fr\rf_classifier.onnx")

st.title("🚀 Machine Failure Prediction API ")
st.subheader("Enter the machine data to predict the likelihood of failure")

temperature = st.number_input("🌡️ Temperature (°C)", value=25.0)
vibration = st.number_input("⚙️ Vibration Level", value=0.5)
power_usage = st.number_input("🔌 Power Usage (Watts)", value=100.0)
humidity = st.number_input("💧 Humidity (%)", value=40.0)
machine_type = st.selectbox("🏭 Machine Type", [0, 1, 2])
failure_risk = st.selectbox("⚠️ Failure Risk Level", [0, 1, 2])


input_features = np.array([[temperature, vibration, power_usage, humidity, machine_type, failure_risk]]).astype(np.float32)

if st.button("Predict"):
 
    knn_pred = knn_model.run(None, {knn_model.get_inputs()[0].name: input_features})[0][0]
    rf_pred = rf_model.run(None, {rf_model.get_inputs()[0].name: input_features})[0][0]

    st.header("Prediction Results:")
    st.write(f"🔹 **KNN Model Prediction:** {knn_pred}")
    st.write(f"🔹 **Random Forest Prediction:** {rf_pred}")
