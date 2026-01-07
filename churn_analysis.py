
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
import warnings

warnings.filterwarnings('ignore')

# Load the dataset
df = pd.read_csv('churn_data.csv')

# --- 1. Data Cleaning and Preprocessing ---

# Drop customerID as it is not a useful feature
df = df.drop('customerID', axis=1)

# Convert TotalCharges to a numeric type, coercing errors to NaN
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# Fill missing values in TotalCharges with the column's median
df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

# Convert the target variable 'Churn' to binary (0 or 1)
df['Churn'] = df['Churn'].apply(lambda x: 1 if x == 'Yes' else 0)

# Identify categorical and numerical features
categorical_features = df.select_dtypes(include=['object']).columns
numerical_features = df.select_dtypes(include=['int64', 'float64']).drop('Churn', axis=1).columns

# Create preprocessing pipelines for numerical and categorical features
preprocessor = ColumnTransformer(
    transformers=[
        ('num', 'passthrough', numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

# Separate features (X) and target (y)
X = df.drop('Churn', axis=1)
y = df['Churn']

# --- 2. Train-Test Split ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Apply the preprocessing pipeline
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

import xgboost as xgb

# --- 3. Model Training ---
print("Training models for comparison...")

# Model 1: Best Logistic Regression model (from previous tuning)
log_reg_model = LogisticRegression(max_iter=2000, class_weight='balanced', C=100)
log_reg_model.fit(X_train_processed, y_train)

# Model 2: XGBoost Classifier
# To handle class imbalance, we calculate scale_pos_weight
scale_pos_weight = y_train.value_counts()[0] / y_train.value_counts()[1]
xgb_model = xgb.XGBClassifier(
    objective='binary:logistic',
    eval_metric='logloss',
    scale_pos_weight=scale_pos_weight,
    use_label_encoder=False,
    random_state=42
)
xgb_model.fit(X_train_processed, y_train)

print("Model training complete.")

# --- 4. Model Evaluation ---
print("\n--- Model Evaluation ---")

# Evaluate Logistic Regression
print("\n--- (Best) Tuned Logistic Regression Results ---")
y_pred_lr = log_reg_model.predict(X_test_processed)
y_pred_proba_lr = log_reg_model.predict_proba(X_test_processed)[:, 1]
print(f"Accuracy: {accuracy_score(y_test, y_pred_lr):.4f}")
print(f"ROC AUC Score: {roc_auc_score(y_test, y_pred_proba_lr):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_lr))

# Evaluate XGBoost
print("\n--- XGBoost Classifier Results ---")
y_pred_xgb = xgb_model.predict(X_test_processed)
y_pred_proba_xgb = xgb_model.predict_proba(X_test_processed)[:, 1]
print(f"Accuracy: {accuracy_score(y_test, y_pred_xgb):.4f}")
print(f"ROC AUC Score: {roc_auc_score(y_test, y_pred_proba_xgb):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_xgb))
