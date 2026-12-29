import pandas as pd
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from data_processing import (
     build_preprocessor,
     split_features_and_target,
)

DATA_PATH = "../data/cars_cleaned_with_features.csv"
MODEL_PATH = "../models/linear_regression_model.joblib"



df = pd.read_csv(DATA_PATH)


X, y = split_features_and_target(df)

#print(X.shape, y.shape) 
print("Splitting the dataset into training and testing sets...")

# Split the dataset into training and testing sets. 
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2, # 20% data go to testing set
    random_state=42 # model reproducibility
)

print("Creating and training the model...")

model = Pipeline(
    steps=[
        ("preprocessor", build_preprocessor()),
        ("regressor", LinearRegression()),
    ]
)
# Use training data to fit the model
model.fit(X_train, y_train)

# Save the trained model to a file for later use.
joblib.dump(model, MODEL_PATH)

print(f"Model trained and saved to {MODEL_PATH}.")

