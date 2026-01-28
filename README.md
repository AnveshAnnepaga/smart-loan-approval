# 🎯 Smart Loan Approval System – Stacking Ensemble Model

## 📌 Project Overview
The **Smart Loan Approval System** is a Machine Learning–based web application built using **Streamlit** that predicts whether a loan application will be **approved or rejected**.  
The system uses a **Stacking Ensemble Learning approach**, which combines predictions from multiple machine learning models to improve decision accuracy and reliability.

This project is designed for **academic evaluation, portfolio demonstration, and interview discussions**, showcasing real-world ML deployment practices.

---

## 🧠 Why Stacking Ensemble Learning?
Instead of relying on a single algorithm, stacking:
- Trains multiple **base models** independently
- Uses their predictions as input features for a **meta-model**
- Produces a more robust and generalized final decision

This approach reduces model bias and improves predictive performance.

---

## 🏗️ Model Architecture

### 🔹 Base Models
- XGBoost Classifier  
- K-Nearest Neighbors (KNN)  
- Decision Tree Classifier  
- Random Forest Classifier  
- Support Vector Machine (SVM)

### 🔹 Meta Model
- Logistic Regression  

The meta-model learns how to best combine the outputs of base models to make the final loan approval decision.

---

## 📊 Features Used for Prediction
The model is trained using the following applicant features:
- Applicant Income  
- Co-Applicant Income  
- Loan Amount  
- Loan Amount Term  
- Credit History  
- Employment Status (Self-Employed / Salaried)

⚠️ **Important:**  
The same features, order, and transformations are strictly maintained during prediction to ensure consistency between training and inference.

---

## 🧪 Input Parameters (User Interface)
Users can enter the following details via the Streamlit sidebar:
- Applicant Income  
- Co-Applicant Income  
- Loan Amount  
- Loan Amount Term (Months)  
- Credit History (Yes / No)  
- Employment Status  
- Property Area (used for explanation only)

---

## 📌 Output Details
The application displays:
- ✅ Final Loan Approval or ❌ Rejection
- 📊 Individual Base Model Predictions
- 🧠 Final Stacking Decision
- 📈 Confidence Score (%)
- 💼 Business-Friendly Explanation of the decision

---

## 💼 Business Explanation Logic
The system explains decisions in simple business terms, considering:
- Income stability
- Loan burden
- Credit history
- Combined risk assessment from multiple models

This makes the prediction **interpretable and suitable for non-technical stakeholders**.

---

## 📁 Project Folder Structure
smart-loan-approval/
│
├── app.py # Streamlit application
├── train_model.py # Model training script
├── artifacts/
│ └── loan_model.pkl # Trained stacking model
├── data/
│ └── train_u6lujuX_CVtuZ9i.csv
├── utils/
│ └── preprocessing.py # Data preprocessing logic
├── requirements.txt
└── README.md


---

## ▶️ How to Run the Project

### 1️⃣ Install Dependencies
```bash
pip install -r requirements.txt


python train_model.py

streamlit run app.py
