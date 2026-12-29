import pandas as pd
# The standard way to import NumPy:
import numpy as np

import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression

from data_processing import split_features_and_target

DATA_PATH = "../data/cars_cleaned_with_features.csv"
MODEL_PATH = "../models/linear_regression_model.joblib"

print("Loading the dataset...")
df = pd.read_csv(DATA_PATH)

print("Splitting features and target variable...")
X, y = split_features_and_target(df)

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")

print("Creating the same train/test split as in the preprocessing step...")
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Loading saved model...")

loaded_model = joblib.load(MODEL_PATH)


print("Making predictions ...  ")

y_pred = loaded_model.predict(X_test)


#print(y.head() )
print(y_pred[:10])


# metrics
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

print(f"Mean Absolute Error: {mae}")
print(f"Mean Squared Error: {mse}")
print(f"Root Mean Squared Error: {rmse}")
print(f"R-squared: {r2}")

metrics = pd.DataFrame({
    "Metric": ["Mean Absolute Error", "Mean Squared Error", "Root Mean Squared Error", "R-squared"],
    "Value": [mae, mse, rmse, r2]
})


# 
print("\n Regression Metrics Summary:")
print(metrics)

print("\n Creating prediction analysis DataFrame...")

prediction_analysis = pd.DataFrame({
    "actual_price": y_test.values,
    "predicted_price": np.round(y_pred).astype(int)  #y_pred
})

prediction_analysis["error"] = (
    prediction_analysis["actual_price"] 
    - prediction_analysis["predicted_price"]
)

prediction_analysis["absolute_error"] = (
    prediction_analysis["error"].abs()
) 

print("\nPrediction example:")
print(prediction_analysis.sample(10, random_state=42))


# najvise nas interesuje najvece greske 
print("\nLargest Errors:")
print(prediction_analysis
      .sort_values(by="absolute_error", ascending=False)
      .head(10))
