import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import os


df = pd.read_csv("Chronic_Kidney_Dsease_data.csv")

df = df.drop(columns=["PatientID", "DoctorInCharge"]) #remove irrelevant columns, non-features

df = df.dropna()

X = pd.get_dummies(df.drop(columns=["Diagnosis"]), drop_first=True)
y = df["Diagnosis"]

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2, random_state=42)

clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

importances = clf.feature_importances_
indices = np.argsort(importances)[::-1]
features = X.columns



plt.figure(figsize=(12,8))
plt.title("Feature Importances for CKD Dataset (Random Forest)")
plt.bar(range(len(importances)), importances[indices])
plt.xticks(range(len(importances)), features[indices], rotation = 90)
plt.tight_layout()
plt.show()


print("\nTop 10 Important Features")
for i in range(10):
    print(f"{features[indices[i]]}: {importances[indices[i]]:.4f}")


#Make subset of csv file, only including the top 10 features
top_10_features = list(features[indices][:10])
top_10_features.extend(["Age", "Gender", "Diagnosis"])
df = pd.read_csv("Chronic_Kidney_Dsease_data.csv")
df = df[top_10_features]
df.to_csv("top_features_ckd.csv")
print("Saving to:", os.getcwd())
