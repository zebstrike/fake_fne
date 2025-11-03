# ==============================================================
# 🚀 Ad Click Prediction — XGBoost Model Training Script
# ==============================================================

import os
import json
import pickle
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# ==============================================================
# 1️⃣ Load Dataset
# ==============================================================

print("\n📂 Loading dataset...")
data_path = r"C:\\Users\\anuna\\Ad_Click_Prediction_Project\\data\\ad_click_dataset.csv"
data = pd.read_csv(data_path)
print(f"✅ Dataset loaded successfully! Shape: {data.shape}")

# ==============================================================
# 2️⃣ Data Preprocessing
# ==============================================================

print("\n🧹 Cleaning and preprocessing data...")

# Drop unnecessary columns
data.drop(columns=['id', 'full_name'], inplace=True, errors='ignore')

# Separate features and target
X = data.drop('click', axis=1)
y = data['click']

# Label Encoding for categorical columns
encoders = {}
for col in X.select_dtypes(include=['object', 'category']).columns:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    encoders[col] = le

# Save label encoders
with open('label_encoders.pkl', 'wb') as f:
    pickle.dump(encoders, f)
print("✅ Label encoders saved as 'label_encoders.pkl'")

# Handle missing values
imputer = SimpleImputer(strategy='mean')
X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

# ==============================================================
# 3️⃣ Train-Test Split
# ==============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)

print(f"✅ Data split complete: Train={X_train.shape}, Test={X_test.shape}")

# ==============================================================
# 4️⃣ Build Pipeline and Define Hyperparameter Grid
# ==============================================================

xgb_pipeline = ImbPipeline([
    ('smote', SMOTE(random_state=42)),
    ('scaler', StandardScaler()),
    ('xgb', XGBClassifier(
        eval_metric='logloss',
        use_label_encoder=False,
        random_state=42
    ))
])

xgb_param_grid = {
    'xgb__n_estimators': [200, 400, 600],
    'xgb__learning_rate': [0.05, 0.1, 0.2],
    'xgb__max_depth': [6, 8, 10],
    'xgb__subsample': [0.8, 1.0],
    'xgb__colsample_bytree': [0.8, 1.0],
    'xgb__min_child_weight': [1, 3, 5],
    'xgb__gamma': [0, 0.1, 0.3]
}

# ==============================================================
# 5️⃣ Model Training with GridSearchCV
# ==============================================================

print("\n⚙️ Starting model training with GridSearchCV...")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

xgb_grid = GridSearchCV(
    estimator=xgb_pipeline,
    param_grid=xgb_param_grid,
    cv=cv,
    scoring='f1',
    n_jobs=-1,
    verbose=1
)

xgb_grid.fit(X_train, y_train)

print("\n🏆 Best Parameters Found:")
print(xgb_grid.best_params_)

# ==============================================================
# 6️⃣ Model Evaluation
# ==============================================================

best_model = xgb_grid.best_estimator_

y_pred = best_model.predict(X_test)
y_proba = best_model.predict_proba(X_test)[:, 1]

accuracy = np.round((y_pred == y_test).mean(), 4)
roc_auc = np.round(roc_auc_score(y_test, y_proba), 4)

print("\n✅ Model Evaluation Complete:")
print(f"Accuracy: {accuracy}")
print("Classification Report:")
print(classification_report(y_test, y_pred))
print(f"ROC-AUC: {roc_auc}")

# ==============================================================
# 7️⃣ Save Model and Metrics
# ==============================================================

print("\n💾 Saving model and metrics...")

model_dir = os.path.join(os.getcwd(), "model")
os.makedirs(model_dir, exist_ok=True)

model_path = os.path.join(model_dir, "xgb_best_model.joblib")
metrics_path = os.path.join(model_dir, "metrics.json")

joblib.dump(best_model, model_path)
print(f"✅ Model successfully saved at: {model_path}")

metrics = {
    "accuracy": float(accuracy),
    "roc_auc": float(roc_auc),
    "best_params": xgb_grid.best_params_
}

with open(metrics_path, "w") as f:
    json.dump(metrics, f, indent=4)

print(f"📊 Metrics saved at: {metrics_path}")
print("\n🎉 Model training and saving completed successfully!")

# ==============================================================
# 8️⃣ Optional — Confusion Matrix Visualization
# ==============================================================

plt.figure(figsize=(6, 4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.savefig(os.path.join(model_dir, "confusion_matrix.png"))
plt.close()

print("🖼️ Confusion matrix saved in model directory.")

#encoded values
"""{'gender': {'Female': 0, 'Male': 1, 'Non-Binary': 2, 'nan': 3}, 
'device_type': {'Desktop': 0, 'Mobile': 1, 'Tablet': 2, 'nan': 3}, 
'ad_position': {'Bottom': 0, 'Side': 1, 'Top': 2, 'nan': 3},
 'browsing_history': {'Education': 0, 'Entertainment': 1, 'News': 2, 'Shopping': 3, 'Social Media': 4, 'nan': 5},
   'time_of_day': {'Afternoon': 0, 'Evening': 1, 'Morning': 2, 'Night': 3, 'nan': 4}}"""