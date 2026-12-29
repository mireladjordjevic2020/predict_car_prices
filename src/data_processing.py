import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COLUMN = "priceusd"


NUMERIC_FEATURES = [
    'car_age',
    'mileage_kilometers',
    'engine_volume_liters',
    'mileage_per_year'
]

CATEGORICAL_FEATURES = [
    'make',
    'model',
    'condition',
    'fuel_type',
    'color',
    'transmission',
    'drive_unit',
    'segment',
    'vehicle_age_category'
]
"""
NUMERIC_FEATURES = [
    'priceusd', 
    'year', 
    'mileage_kilometers', 
   # 'volume_cm3',
    'car_age',
    'mileage_per_year',
    'engine_volume_liters',
    'is_newer_car',
    'is_high_mileage'
]


CATEGORICAL_FEATURES = [
    
            'make', 
            'model', 
            'condition', 
            'fuel_type', 
            'color', 
            'transmission', 
            'drive_unit', 
            'segment' # ???
        ]
    
"""




# Return all feature columns used for model training.


def get_all_feature_columns() -> list[str]:
    return NUMERIC_FEATURES + CATEGORICAL_FEATURES 


# Split the DataFrame into input features and target variable.
def split_features_and_target(
    df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.Series]:

    X = df[get_all_feature_columns()].copy()
    y = df[TARGET_COLUMN].copy()

    return X, y


# Build preprocessing pipeline for numeric features.
def _build_numeric_transformer() -> Pipeline:

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(missing_values=pd.NA, strategy="median")),
            ("scaler", StandardScaler())
        ]
    )

    return numeric_transformer


# Build preprocessing pipeline for nominal categorical features.
def _build_categorical_transformer() -> Pipeline:

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(missing_values=pd.NA, strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return categorical_transformer




# Build complete preprocessing pipeline for model features.
def build_preprocessor() -> ColumnTransformer:

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", _build_numeric_transformer(), NUMERIC_FEATURES),
            ("cat", _build_categorical_transformer(), CATEGORICAL_FEATURES),

        ],
        remainder="drop"
    )

    return preprocessor
