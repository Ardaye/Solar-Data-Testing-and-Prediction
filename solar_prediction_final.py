
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error

# Load the data
train = pd.read_csv("C:/prediction/train.csv")
test = pd.read_csv("C:/prediction/test.csv")

# Replace 'error' strings with NaN
train.replace('error', np.nan, inplace=True)
test.replace('error', np.nan, inplace=True)

# Fill missing values in categorical columns with 'missing'
categorical_cols = ['string_id', 'error_code', 'installation_type']
for col in categorical_cols:
    train[col] = train[col].fillna('missing')
    test[col] = test[col].fillna('missing')

# Convert numeric columns to numeric type (ignore non-numeric safely)
for col in train.columns:
    if col not in categorical_cols + ['id', 'efficiency']:
        train[col] = pd.to_numeric(train[col], errors='coerce')
for col in test.columns:
    if col not in categorical_cols + ['id']:
        test[col] = pd.to_numeric(test[col], errors='coerce')

# Drop rows with missing values in training set
train.dropna(inplace=True)

# Fill missing values in test set with column means (numeric only)
test.fillna(test.mean(numeric_only=True), inplace=True)

# Encode categorical columns using LabelEncoder
for col in categorical_cols:
    le = LabelEncoder()
    train[col] = le.fit_transform(train[col])
    test[col] = le.transform(test[col])  # assuming test categories are subset of train

# Prepare features and target
X = train.drop(['id', 'efficiency'], axis=1)
y = train['efficiency']
X_test = test.drop(['id'], axis=1)

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X, y)

# Predict on test set
predictions = model.predict(X_test)

# Evaluate on training data (optional)
train_preds = model.predict(X)
score = 100 * (1 - np.sqrt(mean_squared_error(y, train_preds)))
print(f"Training Score: {score:.2f}")

# Create submission DataFrame
submission = pd.DataFrame({
    'id': test['id'],
    'efficiency': predictions
})

# Save prediction
submission.to_csv("C:/prediction/prediction.csv", index=False)
print("✅ Prediction file saved as C:/prediction/prediction.csv")
