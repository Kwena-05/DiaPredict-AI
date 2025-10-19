# -------------------------------------------------------
# AI-Based Readmission Prediction for Diabetic Patients
# -------------------------------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# 1. Load dataset
df = pd.read_csv("diabetic_data.csv")
print("Original shape:", df.shape)

# 2. Clean data
df.replace("?", np.nan, inplace=True)
df.drop(['encounter_id','patient_nbr','weight','payer_code','medical_specialty'], axis=1, inplace=True)
df.fillna(df.mode().iloc[0], inplace=True)

# 3. Encode categorical columns
le = LabelEncoder()
for col in df.select_dtypes(include='object'):
    df[col] = le.fit_transform(df[col])

# 4. Split features and target
X = df.drop('readmitted', axis=1)
y = df['readmitted']

# 5. Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6. Train Random Forest model
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# 7. Evaluate model
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 8. Confusion matrix
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix – Readmission Prediction")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# 9. Feature importance
importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
print("Top 10 Important Features:\n", importances.head(10))
importances.head(10).plot(kind='barh', title='Top 10 Features')
plt.show()

# 10. Save model
joblib.dump(model, "readmission_model.joblib")
