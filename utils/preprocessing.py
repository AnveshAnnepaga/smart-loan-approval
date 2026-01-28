import numpy as np
import pandas as pd

def preprocess_training_data(df):
    df = df.copy()

    df['Gender'] = df['Gender'].fillna(df['Gender'].mode()[0])
    df['Married'] = df['Married'].fillna(df['Married'].mode()[0])
    df['Dependents'] = df['Dependents'].fillna(df['Dependents'].mode()[0])
    df['Self_Employed'] = df['Self_Employed'].fillna(df['Self_Employed'].mode()[0])

    df['LoanAmount'] = df['LoanAmount'].fillna(df['LoanAmount'].mean())
    df['Loan_Amount_Term'] = df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].mean())
    df['Credit_History'] = df['Credit_History'].fillna(df['Credit_History'].mode()[0])

    df['ApplicantIncome'] = np.log(df['ApplicantIncome'])
    df['LoanAmount'] = np.log(df['LoanAmount'])
    df['Loan_Amount_Term'] = np.log(df['Loan_Amount_Term'])

    df['Loan_Status'] = df['Loan_Status'].map({'Y': 1, 'N': 0})
    df['Self_Employed'] = df['Self_Employed'].map({'Yes': 1, 'No': 0})

    X = df.iloc[:, 5:11].values
    y = df['Loan_Status'].values

    return X, y


def preprocess_input_data(df):
    df = df.copy()

    df['ApplicantIncome'] = np.log(df['ApplicantIncome'])
    df['LoanAmount'] = np.log(df['LoanAmount'])
    df['Loan_Amount_Term'] = np.log(df['Loan_Amount_Term'])
    df['Self_Employed'] = df['Self_Employed'].map({'Yes': 1, 'No': 0})

    return df.values
