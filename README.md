# 🍷 Wine Quality Prediction using ANN (PyTorch + Streamlit)

## 📌 Project Overview
This project predicts wine quality using an Artificial Neural Network (ANN) built with PyTorch.  
A Streamlit web app is developed to allow users to input wine chemical properties and get predicted quality.

## 🚀 Technologies Used
- Python
- PyTorch (ANN model)
- Scikit-learn (Data preprocessing)
- Streamlit (Web app)
- Pandas & NumPy

## 📊 Dataset
Wine Quality Dataset (UCI Machine Learning Repository)

Features:
- Fixed acidity
- Volatile acidity
- Citric acid
- Residual sugar
- Chlorides
- Free sulfur dioxide
- Total sulfur dioxide
- Density
- pH
- Sulphates
- Alcohol

Target:
- Wine quality score (0–10)

## 🧠 Model Architecture
Artificial Neural Network (ANN):

Input Layer (11 features)  
→ Hidden Layer 1 (64 neurons, ReLU)  
→ Hidden Layer 2 (32 neurons, ReLU)  
→ Output Layer (1 neuron)

## 🏗️ Project Setup

### 1️⃣ Install dependencies
```bash
pip install torch pandas numpy scikit-learn streamlit joblib
