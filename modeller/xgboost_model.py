import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

from xgboost import XGBRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

# Read the cleaned parquet file
df = pd.read_parquet("data/data_20261019.parquet")

# Check dataframe
df.info()
df.describe()

# Chronologically sort the dataset
df["dato"] = pd.to_datetime(df["dato"])
df = df.sort_values("dato").reset_index(drop=True)

# Separate the target variable from the predictor variables. Also remove columns that may cause data leakage.
y = df["tilskud"]
X = df.drop(columns=["tilskud", "tilskud_per_indb", "omsætning", "egenbetaling", "dato", "tilskudsprocent",
                     "mængdesalg", "mængdesalgsenhed_per_indb", "pris_per_enhed"])

# Convert string columns to categorical
categorical_cols = X.select_dtypes(include=["object", "str"]).columns

for col in categorical_cols:
    X[col] = X[col].astype("category")

# Split at a chronological boundary
split_idx = int(len(df) * 0.8)
split_date = df["dato"].sort_values().iloc[split_idx]

train_mask = df["dato"] < split_date
test_mask = df["dato"] >= split_date

X_train = X.loc[train_mask]
X_test = X.loc[test_mask]
y_train = y.loc[train_mask]
y_test = y.loc[test_mask]

print("Training period:",
      df.loc[train_mask, "dato"].min(),
      "to",
      df.loc[train_mask, "dato"].max())

print("Testing period:",
      df.loc[test_mask, "dato"].min(),
      "to",
      df.loc[test_mask, "dato"].max())

# Create the model
model = XGBRegressor(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    random_state=42,
    objective="reg:squarederror",
    enable_categorical=True,
    tree_method="hist"
)

# Train the model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate performance
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
bias = np.mean(y_pred - y_test.to_numpy())

print(f"Bias: {bias:.4f}") # Bias = -2719. The model slightly underestimates the actual values
print(f"MAE:  {mae:.4f}") # MAE = 27470.  On average, predictions differ from actual values by 27470 kr.
print(f"RMSE: {rmse:.4f}") # RMSE = 161849. Some predictions have very large errors considering the lower MAE.
print(f"R²:   {r2:.4f}") # R-squared = 0.82. The model explains 82% of the variance in the actual values.