
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error

# Load the data using absolute paths
train = pd.read_csv("C:/prediction/train.csv")
test = pd.read_csv("C:/prediction/test.csv")

# Clean 'error' strings and handle missing values
train.replace('error', np.nan, inplace=True)
test.replace('error', np.nan, inplace=True)

train = train.apply(pd.to_numeric, errors='ignore')
test = test.apply(pd.to_numeric, errors='ignore')

train.dropna(inplace=True)  # drop rows with NaNs from train set
test.fillna(test.mean(numeric_only=True), inplace=True)  # fill NaNs in test with mean

# Encode categorical columns
categorical_cols = ['string_id', 'error_code', 'installation_type']
for col in categorical_cols:
    le = LabelEncoder()
    train[col] = le.fit_transform(train[col].astype(str))
    test[col] = le.transform(test[col].astype(str))

# Prepare training and test data
X = train.drop(['id', 'efficiency'], axis=1)
y = train['efficiency']
X_test = test.drop(['id'], axis=1)

# Train the model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X, y)

# Predict on test set
predictions = model.predict(X_test)

# Evaluate on training set (optional)
train_preds = model.predict(X)
score = 100 * (1 - np.sqrt(mean_squared_error(y, train_preds)))
print(f"Training Score: {score:.2f}")

# Generate submission DataFrame
submission = pd.DataFrame({
    'id': test['id'],
    'efficiency': predictions
})

# Save to CSV
submission.to_csv("C:/prediction/prediction.csv", index=False)
print("✅ Prediction file saved as C:/prediction/prediction.csv")
