import pandas as pd
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error
import os

print("🚀 Starting solar prediction script...")

folder = "C:/prediction"
if not os.path.exists(folder):
    os.makedirs(folder)
    print(f"Created folder: {folder}")
else:
    print(f"Folder exists: {folder}")

# Load data
try:
    train = pd.read_csv(f"{folder}/train.csv")
    test = pd.read_csv(f"{folder}/test.csv")
    print(f"Data loaded successfully. Train shape: {train.shape}, Test shape: {test.shape}")
except Exception as e:
    print(f"Error loading data: {e}")
    exit(1)

# Replace 'error' with NaN
train.replace('error', np.nan, inplace=True)
test.replace('error', np.nan, inplace=True)
print("Replaced 'error' strings with NaN.")

categorical_cols = ['string_id', 'error_code', 'installation_type']

# Fill categorical missing with 'missing'
for col in categorical_cols:
    train[col] = train[col].fillna('missing')
    test[col] = test[col].fillna('missing')
print("Filled categorical missing values with 'missing'.")

# Convert numeric columns with coercion
for col in train.columns:
    if col not in categorical_cols + ['id', 'efficiency']:
        train[col] = pd.to_numeric(train[col], errors='coerce')
for col in test.columns:
    if col not in categorical_cols + ['id']:
        test[col] = pd.to_numeric(test[col], errors='coerce')
print("Converted columns to numeric where applicable.")

# Feature engineering
train["temp_irradiance"] = train["temperature"] * train["irradiance"]
test["temp_irradiance"] = test["temperature"] * test["irradiance"]

train["log_soiling"] = np.log1p(train["soiling_ratio"])
test["log_soiling"] = np.log1p(test["soiling_ratio"])

train["age_bin"] = pd.cut(train["panel_age"], bins=[0, 3, 7, 20], labels=[0, 1, 2])
test["age_bin"] = pd.cut(test["panel_age"], bins=[0, 3, 7, 20], labels=[0, 1, 2])

print("Feature engineering done.")

# Drop rows with missing in train
before_drop = train.shape[0]
train.dropna(inplace=True)
after_drop = train.shape[0]
print(f"Dropped rows with missing values in train: {before_drop - after_drop} rows removed.")

# Fill numeric missing in test with mean of test columns
numeric_cols_test = test.select_dtypes(include=np.number).columns
test[numeric_cols_test] = test[numeric_cols_test].fillna(test[numeric_cols_test].mean())
print("Filled missing numeric values in test data with mean.")

# Label encode categorical columns + age_bin
for col in categorical_cols + ['age_bin']:
    le = LabelEncoder()
    train[col] = le.fit_transform(train[col].astype(str))
    test[col] = le.transform(test[col].astype(str))
print("Label encoding completed.")

# Prepare features and target
X = train.drop(['id', 'efficiency'], axis=1)
y = train['efficiency']
X_test = test.drop(['id'], axis=1)

print(f"Training data prepared. Features shape: {X.shape}")

# Train model
model = LGBMRegressor(n_estimators=1000, learning_rate=0.05, max_depth=7, random_state=42)
model.fit(X, y)
print("Model training completed.")

# Predict
predictions = model.predict(X_test)
train_preds = model.predict(X)

# Training score
score = 100 * (1 - np.sqrt(mean_squared_error(y, train_preds)))
print(f"Training Score: {score:.4f}")

# Save prediction file
submission = pd.DataFrame({
    'id': test['id'],
    'efficiency': predictions
})

save_path = f"{folder}/prediction_2.csv"
submission.to_csv(save_path, index=False)
print(f"✅ Prediction file saved as {save_path}")
