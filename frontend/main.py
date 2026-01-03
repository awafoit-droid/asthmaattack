import streamlit as st
import joblib
import numpy as np

# Load trained model
model = joblib.load("asthma_model.pkl")

st.title("🫁 Asthma Risk Prediction App")
st.write("Educational use only")

# User inputs
age = st.slider("Age", 1, 100)
gender = st.selectbox("Gender", ["Male", "Female"])
smoking = st.selectbox("Smoking Status", ["No", "Yes"])
family = st.selectbox("Family History of Asthma", ["No", "Yes"])
wheezing = st.selectbox("Wheezing", ["No", "Yes"])
breath = st.selectbox("Shortness of Breath", ["No", "Yes"])
chest = st.selectbox("Chest Tightness", ["No", "Yes"])
night = st.selectbox("Night-time Coughing", ["No", "Yes"])
fev1 = st.slider("FEV1 (%)", 30, 120)
allergy = st.selectbox("Allergy History", ["No", "Yes"])
pollution = st.slider("Air Pollution Exposure", 1, 10)

# Convert inputs to numbers
def yesno(x): return 1 if x == "Yes" else 0
def gender_enc(x): return 1 if x == "Male" else 0

input_data = np.array([[
    age,
    gender_enc(gender),
    yesno(smoking),
    yesno(family),
    yesno(wheezing),
    yesno(breath),
    yesno(chest),
    yesno(night),
    fev1,
    yesno(allergy),
    pollution
]])

# Prediction
if st.button("Predict Asthma Risk"):
    result = model.predict(input_data)[0]
    if result == 1:
        st.error("⚠ High Risk of Asthma")
    else:
        st.success("✅ Low Risk of Asthma")
