import streamlit as st
import torch
import numpy as np
import joblib
from model import WineANN

st.set_page_config(page_title="Wine Quality Prediction", layout="centered")

st.title("🍷 Wine Quality Prediction using ANN")
st.write("Enter wine chemical properties to predict quality.")

# Load scaler and model
scaler = joblib.load("scaler.pkl")

model = WineANN()
model.load_state_dict(torch.load("model.pth"))
model.eval()

# Input fields
fixed_acidity = st.number_input("Fixed Acidity", value=7.4)
volatile_acidity = st.number_input("Volatile Acidity", value=0.7)
citric_acid = st.number_input("Citric Acid", value=0.0)
residual_sugar = st.number_input("Residual Sugar", value=1.9)
chlorides = st.number_input("Chlorides", value=0.076)
free_sulfur = st.number_input("Free Sulfur Dioxide", value=11.0)
total_sulfur = st.number_input("Total Sulfur Dioxide", value=34.0)
density = st.number_input("Density", value=0.9978)
pH = st.number_input("pH", value=3.51)
sulphates = st.number_input("Sulphates", value=0.56)
alcohol = st.number_input("Alcohol", value=9.4)

if st.button("Predict Quality"):
    input_data = np.array([[fixed_acidity, volatile_acidity, citric_acid,
                            residual_sugar, chlorides, free_sulfur,
                            total_sulfur, density, pH, sulphates, alcohol]])
    
    input_scaled = scaler.transform(input_data)
    input_tensor = torch.tensor(input_scaled, dtype=torch.float32)
    
    with torch.no_grad():
        prediction = model(input_tensor).item()
    
    st.success(f"🍷 Predicted Wine Quality: {round(prediction, 2)}")
