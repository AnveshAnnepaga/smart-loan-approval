import os
import pickle
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

from utils.preprocessing import preprocess_training_data

# Ensure artifacts directory exists
os.makedirs("artifacts", exist_ok=True)

# Load data
df = pd.read_csv("data/train_u6lujuX_CVtuZ9i.csv")

# Preprocess
X, y = preprocess_training_data(df)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Base models (from notebook)
base_models = [
    ('xgb', XGBClassifier(n_estimators=100, max_depth=3, eval_metric='logloss')),
    ('knn', KNeighborsClassifier(n_neighbors=5)),
    ('dt', DecisionTreeClassifier(max_depth=3)),
    ('rf', RandomForestClassifier(n_estimators=100, max_depth=3)),
    ('svm', SVC(kernel='rbf', probability=True))
]

meta_model = LogisticRegression()

model = StackingClassifier(
    estimators=base_models,
    final_estimator=meta_model,
    cv=10
)

# Train model
model.fit(X_train, y_train)

# Save model
with open("artifacts/loan_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model trained and saved successfully")
