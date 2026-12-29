import pandas as pd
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

print("Selecting random test samples for prediction...")

sample_X = X_test.sample(10, random_state=42)
sample_y = y_test.loc[sample_X.index]

print("Making predictions ... ")
sample_predictions = loaded_model.predict(sample_X)

prediction_preview = pd.DataFrame({
    "actual_price": sample_y.values,
    "predicted_price": sample_predictions
})

print(prediction_preview)