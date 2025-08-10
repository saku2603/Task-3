import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Load dataset
df = pd.read_csv("Housing.csv")

# Preview data
print("First 5 rows:\n", df.head())
print("\nDataset info:\n")
print(df.info())

# Convert categorical columns to numeric (One-Hot Encoding)
df_encoded = pd.get_dummies(df, drop_first=True)

# Features (X) and Target (y)
X = df_encoded.drop("price", axis=1)
y = df_encoded["price"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print(f"MAE: {mae:.2f}")
print(f"MSE: {mse:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R² Score: {r2:.4f}")

# Model coefficients interpretation
coeff_df = pd.DataFrame(model.coef_, X.columns, columns=["Coefficient"])
print("\nModel Coefficients:\n", coeff_df)

# Simple Regression Plot (Example: area vs price)
if "area" in df_encoded.columns:
    plt.scatter(X_test["area"], y_test, color="blue", label="Actual")
    plt.scatter(X_test["area"], y_pred, color="red", label="Predicted")
    plt.xlabel("Area")
    plt.ylabel("Price")
    plt.title("Linear Regression: Area vs Price")
    plt.legend()
    plt.show()
